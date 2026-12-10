"""COCO dataset with model-package preprocessing, independent of model internals."""
from hgtraining.data import CocoDataset as _CocoDataset
from hgtraining.snapshots import load_package


class CocoDataset(_CocoDataset):
    def __init__(self, *args, model_package, **kwargs):
        self.model_package = model_package
        super().__init__(*args, **kwargs)

    def __getitem__(self, index):
        package = load_package(self.model_package)
        tensor, _, geometry = package.prepare_image(self.original(index), self.io)
        target, valid = self.target_at(index, geometry)
        return {"image": tensor, "target": target, "valid_mask": valid}
