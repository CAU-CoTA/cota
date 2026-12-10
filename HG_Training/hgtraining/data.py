"""COCO ZIP/directory input; algorithms and channel mappings belong to GT configs."""
from collections import defaultdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import random
import zipfile
import zlib

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from .snapshots import load_source


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def size_pair(size):
    return (size, size) if isinstance(size, int) else tuple(size)


def prepare_image(image, io):
    image = image.convert(io["image_mode"])
    width, height = image.size
    ch, cw = size_pair(io["canvas_size"])
    scale = min(cw / width, ch / height)
    rw, rh = max(1, min(cw, round(width * scale))), max(1, min(ch, round(height * scale)))
    anchor_x, anchor_y = io["padding_anchor"]
    if not (0 <= anchor_x <= 1 and 0 <= anchor_y <= 1):
        raise ValueError("Padding anchors must be in [0,1]")
    left, top = int((cw - rw) * anchor_x), int((ch - rh) * anchor_y)
    resample = getattr(Image.Resampling, io["image_resample"].upper())
    fill = io["padding_value"]
    fill = fill[0] if io["image_mode"] == "L" else tuple(fill)
    canvas = Image.new(io["image_mode"], (cw, ch), fill)
    canvas.paste(image.resize((rw, rh), resample), (left, top))
    ih, iw = size_pair(io["input_size"])
    rgb = np.array(canvas.resize((iw, ih), resample), dtype=np.float32, copy=True)
    if rgb.ndim == 2:
        rgb = rgb[:, :, None]
    if rgb.shape[2] != io["input_channels"] or io["pixel_scale"] <= 0:
        raise ValueError("Image mode/channels/scale specification differs")
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)) / io["pixel_scale"]
    mean = tensor.new_tensor(io["mean"])[:, None, None]
    std = tensor.new_tensor(io["std"])[:, None, None]
    if len(mean) != tensor.shape[0] or (std <= 0).any():
        raise ValueError("Invalid normalization specification")
    geometry = {"original_width": width, "original_height": height, "resized_width": rw,
                "resized_height": rh, "left": left, "top": top, "canvas_size": [ch, cw],
                "scale_x": rw / width, "scale_y": rh / height}
    return (tensor - mean) / std, canvas, geometry


def targets_to_canvas(maps, geometry, io):
    ch, cw = geometry["canvas_size"]
    rw, rh = geometry["resized_width"], geometry["resized_height"]
    left, top = geometry["left"], geometry["top"]
    tensor = torch.from_numpy(np.ascontiguousarray(maps)).float().unsqueeze(0)
    kwargs = {"mode": io["target_resize"]}
    if kwargs["mode"] in ("bilinear", "bicubic"):
        kwargs.update(align_corners=False, antialias=io["target_antialias"])
    tensor = F.interpolate(tensor, size=(rh, rw), **kwargs)
    canvas = torch.zeros(1, maps.shape[0], ch, cw)
    valid = torch.zeros(1, 1, ch, cw)
    canvas[:, :, top:top + rh, left:left + rw] = tensor
    valid[:, :, top:top + rh, left:left + rw] = 1
    shape = size_pair(io["output_size"])
    target = F.interpolate(canvas, size=shape, mode=io["target_reduce"])
    coverage = F.interpolate(valid, size=shape, mode="area")
    normalizer = coverage if io["target_reduce"] == "area" else F.interpolate(valid, size=shape, mode=io["target_reduce"])
    target = torch.where(normalizer > 0, target / normalizer.clamp_min(1e-8), 0)
    return target[0], coverage[0]


def valid_mask(geometry, io):
    ch, cw = geometry["canvas_size"]
    mask = torch.zeros(1, 1, ch, cw)
    left, top = geometry["left"], geometry["top"]
    mask[:, :, top:top + geometry["resized_height"], left:left + geometry["resized_width"]] = 1
    return F.interpolate(mask, size=size_pair(io["output_size"]), mode="area")


class DocumentSource:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.zipped = self.path.is_file() and zipfile.is_zipfile(self.path)
        if self.zipped:
            with zipfile.ZipFile(self.path) as archive:
                self.members = [m.filename for m in archive.infolist() if not m.is_dir()]
                self.identities = {m.filename: [m.CRC, m.file_size] for m in archive.infolist() if not m.is_dir()}
        elif self.path.is_dir():
            self.members = [p.relative_to(self.path).as_posix() for p in sorted(self.path.rglob("*")) if p.is_file()]
        else:
            raise ValueError(f"Expected a ZIP or directory: {self.path}")
        if len(self.members) != len(set(self.members)):
            raise ValueError("Duplicate ZIP member names")
        self.names = set(self.members)
        self.by_basename = defaultdict(list)
        for name in self.members:
            self.by_basename[PurePosixPath(name).name].append(name)
        self._archive, self._archive_pid = None, None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_archive"], state["_archive_pid"] = None, None
        return state

    def __del__(self):
        archive = getattr(self, "_archive", None)
        if archive is not None:
            archive.close()

    def resolve(self, requested, directory=None):
        path = PurePosixPath(requested.replace("\\", "/"))
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid COCO member path: {requested!r}")
        requested = path.as_posix()
        candidates = self.by_basename.get(path.name, ())
        if directory is not None:
            relative = path.relative_to(directory.name) if path.parts[0] == directory.name else path
            scoped = (directory / relative).as_posix()
            if scoped in self.names:
                return scoped
        if requested in self.names:
            return requested
        matches = [name for name in candidates if name.endswith("/" + requested)]
        if len(matches) == 1:
            return matches[0]
        if directory is not None:
            suffix = "/" + (PurePosixPath(directory.name) / relative).as_posix()
            scoped_matches = [name for name in candidates if name.endswith(suffix)]
            if len(scoped_matches) == 1:
                return scoped_matches[0]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(f"Missing/ambiguous member: {requested} ({len(candidates)} basename matches)")

    def read(self, name):
        if name not in self.names:
            raise FileNotFoundError(name)
        if self.zipped:
            # Parse a large ZIP's central directory once per process, not once per image.
            # Spawned workers drop the handle; forked workers reopen it under their own PID.
            if self._archive is None or self._archive_pid != os.getpid():
                if self._archive is not None:
                    self._archive.close()
                self._archive = zipfile.ZipFile(self.path)
                self._archive_pid = os.getpid()
            return self._archive.read(name)
        path = (self.path / name).resolve()
        if not path.is_relative_to(self.path):
            raise ValueError("Dataset path escapes root")
        return path.read_bytes()

    def identity(self, name):
        # Paths can relocate without changing dataset identity.
        return hashlib.sha256(self.read(name)).hexdigest()


class CocoDataset(Dataset):
    def __init__(self, path, annotation, dataset_name, target, io, cache_dir=None, *, split=None):
        self.source = DocumentSource(path)
        self.annotation = self.source.resolve(annotation)
        document_bytes = self.source.read(self.annotation)
        document = json.loads(document_bytes)
        self.target_definition, self.io = target, io
        module = load_source(target["source"])
        config = module.HeatmapConfig(**target["config"])
        self.channel_names = list(config.channel_names)
        if len(self.channel_names) != io["heatmap_channels"]:
            raise ValueError("Model and GT channel counts differ")
        groups = config.groups[dataset_name]
        memberships = [{v.casefold() for v in groups[name]} for name in self.channel_names]
        self.category_channels = {}
        declared = {category["id"] for category in document["categories"]}
        for category in document["categories"]:
            matches = [i for i, group in enumerate(memberships) if category["name"].casefold() in group]
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f"Category must belong to exactly one channel: {category['name']}")
            self.category_channels[category["id"]] = matches[0]
        if not self.category_channels:
            raise ValueError(f"No COCO categories match heatmap groups for {dataset_name}")
        self.annotations = defaultdict(list)
        for item in document["annotations"]:
            if item["category_id"] not in declared:
                raise ValueError("Unknown annotation category")
            if item["category_id"] in self.category_channels:
                self.annotations[item["image_id"]].append(item)
        self.pages = [p for p in document["images"] if p.get("precedence", 0) == 0]
        if not self.pages:
            raise ValueError("Empty COCO split")
        annotation_path = PurePosixPath(self.annotation)
        parent = annotation_path.parent
        directory = (parent.parent if parent.name == "COCO" else parent) / (split or annotation_path.stem)
        self.images = [self.source.resolve(p["file_name"], directory) for p in self.pages]
        names = [PurePosixPath(p["file_name"].replace("\\", "/")).name for p in self.pages]
        # Keep the existing checkpoint identity; distinguish reused filenames for the split overlap check.
        images, self.page_names = [], set()
        for basename, member in zip(names, self.images):
            if self.source.zipped:
                identity = self.source.identities[member]
                crc, size = identity
            else:
                contents = self.source.read(member)
                identity = hashlib.sha256(contents).hexdigest()
                crc, size = zlib.crc32(contents), len(contents)
            images.append([member, identity])
            self.page_names.add((basename, crc, size))
        if len(self.page_names) != len(self.pages):
            raise ValueError("Duplicate pages within a split")
        self.identity = digest({"annotations": hashlib.sha256(document_bytes).hexdigest(), "images": images})
        self.cache = Path(cache_dir) / digest({"data": self.identity, "target": target, "io": io,
                                              "transform_source": file_hash(__file__)}) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.pages)

    def original(self, index):
        with Image.open(BytesIO(self.source.read(self.images[index]))) as source:
            if source.getexif().get(274, 1) != 1:
                raise ValueError("Normalize EXIF orientation with annotations first")
            image = source.convert("RGB")
        page = self.pages[index]
        if image.size != (page["width"], page["height"]):
            raise ValueError("COCO/image dimensions differ")
        return image

    def target_at(self, index, geometry):
        path = self.cache / f"{index:09d}.npz" if self.cache else None
        if path and path.is_file():
            with np.load(path, allow_pickle=False) as stored:
                return torch.from_numpy(stored["target"].copy()), torch.from_numpy(stored["valid"].copy())
        module = load_source(self.target_definition["source"])
        config = module.HeatmapConfig(**self.target_definition["config"])
        page = self.pages[index]
        maps = module.make_heatmaps(self.annotations[page["id"]], self.category_channels,
                                   page["height"], page["width"], config)
        expected = (len(self.channel_names), page["height"], page["width"])
        if maps.shape != expected or not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
            raise ValueError(f"GT must be finite [0,1] maps with shape {expected}")
        target, valid = targets_to_canvas(maps, geometry, self.io)
        if path:
            import os
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, target=target.numpy(), valid=valid.numpy())
            temporary.replace(path)
        return target, valid

    def __getitem__(self, index):
        tensor, _, geometry = prepare_image(self.original(index), self.io)
        target, valid = self.target_at(index, geometry)
        return {"image": tensor, "target": target, "valid_mask": valid}


class AugmentedDataset(Dataset):
    def __init__(self, clean, augment, seed, validation, resources, rng_policy):
        self.clean, self.augment = clean, augment
        self.seed, self.validation, self.resources = seed, validation, resources
        self.rng_policy, self.epoch = rng_policy, 0

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, index):
        image = self.clean.original(index)
        clean, _, geometry = prepare_image(image, self.clean.io)
        module = load_source(self.augment["source"])
        config = module.AugmentConfig(**dict(self.augment["config"], **self.resources))
        if self.validation:
            rng = np.random.default_rng([self.seed, index])
        elif self.rng_policy == "sample_epoch":
            rng = np.random.default_rng([self.seed, self.epoch, index])
        else:
            rng = np.random.default_rng([int(torch.randint(0, 2**31 - 1, ()).item()), index])
        # Some benchmark implementations mutate global random states; isolate their side effects.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            degraded = module.degrade(image.copy(), rng, config)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        if degraded.size != image.size:
            raise ValueError("Augmentation must preserve geometry")
        tensor, _, _ = prepare_image(degraded, self.clean.io)
        target, valid = self.clean.target_at(index, geometry)
        return {"image": tensor, "clean_image": clean, "target": target, "valid_mask": valid}
