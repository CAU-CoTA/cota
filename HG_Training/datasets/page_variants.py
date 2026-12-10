"""Local, model-independent cache of the benchmark page distortions."""
from contextlib import contextmanager
from pathlib import Path
import random
import shutil
import tempfile
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hgtraining.data import DocumentSource, digest
from hgtraining.file_lock import locked
from hgtraining.snapshots import load_source
from .augmented import AugmentedDataset


@contextmanager
def _locked(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder / ".lock"):
        yield


def _local_pages(clean, root):
    source = clean.source
    if source.zipped:
        # Train and validation often come from the same ZIP.
        key = digest(source.identities)
    else:
        key = clean.identity
    folder = root / "sources" / key
    local = folder / "pages.zip"
    with _locked(folder):
        if not local.is_file():
            print(f"Staging pages on local disk: {source.path}", flush=True)
            partial = local.with_suffix(".part")
            try:
                if source.zipped:
                    shutil.copyfile(source.path, partial)
                    if DocumentSource(partial).identities != source.identities:
                        raise OSError(f"Source ZIP changed while copying: {source.path}")
                else:
                    with ZipFile(partial, "w", ZIP_STORED) as archive:
                        for member in dict.fromkeys(clean.images):
                            archive.writestr(member, source.read(member))
                partial.replace(local)
            finally:
                partial.unlink(missing_ok=True)
    clean.source = DocumentSource(local)


def _page_path(folder, index):
    return folder / str(index // 512) / f"{index}.zip"


class _WritePages(Dataset):
    def __init__(self, dataset, folder, resources):
        self.dataset = dataset
        self.folder = folder
        self.resources = resources

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        path = _page_path(self.folder, index)
        if path.is_file():
            return index
        definition = self.dataset.definition
        module = load_source(definition["source"])
        config = module.AugmentConfig(**definition["config"], **self.resources)
        image = self.dataset.clean.original(index)
        chosen = None
        if self.dataset.validation:
            val_rng = np.random.default_rng([definition["val_seed"], index])
            chosen = module.choose_method(val_rng, config)
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(".part")
        try:
            with ZipFile(partial, "w", ZIP_STORED) as archive:
                for number, method in enumerate(config.methods):
                    # Preserve the online validation draw, including its corruption seed.
                    rng = val_rng if method == chosen else np.random.default_rng([index, number])
                    archive.writestr(method, module.encode_variant(image, method, rng, config))
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        return index


class _CachedPages(AugmentedDataset):
    def __init__(self, dataset, folder):
        super().__init__(dataset.clean, dataset.definition, dataset.seed, dataset.validation,
                         dataset.resources, dataset.include_clean_image)
        self.folder = folder

    def augment(self, image, index):
        module = load_source(self.definition["source"])
        config = module.AugmentConfig(**self.definition["config"], **self.resources)
        seed = [self.definition["val_seed"], index] if self.validation else [self.seed, self.epoch, index]
        method = module.choose_method(np.random.default_rng(seed), config)
        if method is None:
            return image
        with ZipFile(_page_path(self.folder, index)) as archive:
            return module.decode_variant(archive.read(method))


def _build(dataset, folder, root, resource_ids, workers):
    resources = dict(dataset.resources)
    # The augmentation stages backgrounds by path. A content-keyed alias also
    # invalidates its local staging directory when the resource is replaced.
    if "background" in dataset.definition["config"]["methods"]:
        resource = root / "resources" / resource_ids["background_dir"]
        alias = resource / "background"
        with _locked(resource):
            if not alias.exists():
                alias.unlink(missing_ok=True)
                source = Path(resources["background_dir"]).resolve()
                try:
                    alias.symlink_to(source, target_is_directory=source.is_dir())
                except OSError:
                    # Symbolic links can be unavailable (Windows without the privilege).
                    alias = source
        resources["background_dir"] = str(alias)
        module = load_source(dataset.definition["source"])
        module.prepare(module.AugmentConfig(**dataset.definition["config"], **resources))
    pages = _WritePages(dataset, folder, resources)
    loader = DataLoader(pages, batch_size=None, num_workers=workers,
                        generator=torch.Generator().manual_seed(0))
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        for count, _ in enumerate(loader, 1):
            if count % 500 == 0 or count == len(pages):
                print(f"Cached pages: {count}/{len(pages)}", flush=True)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def prepare(datasets, resource_ids, workers):
    root = Path(tempfile.gettempdir()) / "hg_page_variants"
    result = {}
    for split, dataset in datasets.items():
        _local_pages(dataset.clean, root)
        definition = dataset.definition
        config = dict(definition["config"])
        probability = config.pop("prob")
        identity = {"format": 1, "data": dataset.identity, "source": definition["source"]["sha256"],
                    "parameters": config, "resources": resource_ids, "split": split}
        if dataset.validation:
            identity.update(val_seed=definition["val_seed"], prob=probability)
        folder = root / "variants" / digest(identity)
        with _locked(folder):
            ready = folder / ".complete"
            if ready.is_file():
                print(f"Reusing {split} augmentation cache: {folder}", flush=True)
            else:
                print(f"Preparing {split} augmentation cache ({len(dataset)} pages): {folder}", flush=True)
                _build(dataset, folder, root, resource_ids, workers)
                ready.touch()
        result[split] = _CachedPages(dataset, folder)
    return result
