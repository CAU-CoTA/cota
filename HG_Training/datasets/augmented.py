"""Original clean pages plus deterministic per-sample corruption."""
import random
import numpy as np
from torch.utils.data import Dataset
from hgtraining.snapshots import load_package, load_source


class AugmentedDataset(Dataset):
    def __init__(self, clean, definition, seed, validation, resources, include_clean_image=True):
        self.clean, self.definition = clean, definition
        self.seed, self.validation, self.resources = seed, validation, resources
        self.epoch = 0
        self.include_clean_image = include_clean_image
        self.identity, self.page_names = clean.identity, clean.page_names

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.clean)

    def augment(self, image, index):
        module = load_source(self.definition["source"])
        config = module.AugmentConfig(**dict(self.definition["config"], **self.resources))
        rng = np.random.default_rng([self.definition["val_seed"], index] if self.validation else [self.seed, self.epoch, index])
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            return module.degrade(image.copy(), rng, config)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)

    def __getitem__(self, index):
        image = self.clean.original(index)
        package = load_package(self.clean.model_package)
        clean_tensor, _, geometry = package.prepare_image(image, self.clean.io)
        augmented = self.augment(image, index)
        if augmented.size != image.size:
            raise ValueError("Augmentation must preserve page geometry")
        tensor, _, transformed = package.prepare_image(augmented, self.clean.io)
        if transformed != geometry:
            raise ValueError("Clean and augmented geometry differ")
        target, valid = self.clean.target_at(index, geometry)
        result = {"image": tensor, "target": target, "valid_mask": valid}
        if self.include_clean_image:
            result["clean_image"] = clean_tensor
        return result
