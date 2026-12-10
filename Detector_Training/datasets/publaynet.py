"""Read COCO pages, remap class IDs once and track input-to-page geometry."""
import json
from functools import partial
from pathlib import Path

from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from datasets.transforms import PageCorruption
from training.experiment import entry_point, resolve_path


def coco_index(data, classes):
    categories = {category["name"].casefold(): category["id"] for category in data["categories"]}
    ids = {categories[name.casefold()]: i for i, name in enumerate(classes, 1) if name.casefold() in categories}
    if not ids:
        raise ValueError(f"No COCO categories match the detector classes: {classes}")
    data["categories"] = [dict(id=i, name=name) for i, name in enumerate(classes, 1)]
    data["annotations"] = [ann for ann in data["annotations"] if ann["category_id"] in ids]
    # HG only needs image_id; pycocotools also needs a unique integer annotation id.
    next_id = max((ann["id"] for ann in data["annotations"] if isinstance(ann.get("id"), int)), default=0) + 1
    for ann in data["annotations"]:
        if "id" not in ann:
            ann["id"] = next_id
            next_id += 1
        ann["category_id"] = ids[ann["category_id"]]
        ann.setdefault("iscrowd", 0)
        ann.setdefault("area", ann["bbox"][2] * ann["bbox"][3])
        ann.pop("segmentation", None)
    data.setdefault("info", {})
    coco = COCO()
    coco.dataset = data
    coco.createIndex()
    if len(coco.imgs) != len(data["images"]) or len(coco.anns) != len(data["annotations"]):
        raise ValueError("Duplicate COCO image or annotation IDs")
    return coco


class PageDataset(Dataset):
    def __init__(self, data, images, experiment, training):
        self.coco = coco_index(data, experiment["data"]["classes"])
        self.ids = list(self.coco.imgs)
        self.images = images
        preprocessing = experiment["input"]
        self.prepare = partial(entry_point(preprocessing["builder"]), **preprocessing["parameters"])
        target = experiment["target"]
        self.target = partial(entry_point(target["builder"]), **target.get("parameters", {}))
        self.keep_page = bool(experiment.get("data", {}).get("keep_source_page"))
        self.canvas_transform = None
        augment = experiment.get("augmentation") if training else None
        self.corrupt = (PageCorruption(resolve_path(experiment, augment["source"]), augment.get("parameters", {}))
                        if augment else None)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]
        with self.images.open(info["file_name"]) as stream, Image.open(stream) as image:
            if image.size != (info["width"], info["height"]) or image.getexif().get(274, 1) != 1:
                raise ValueError(f"Page geometry does not match annotations: {info['file_name']}")
            page = image.convert("RGB")
        if self.corrupt:
            page = self.corrupt(page)
        resized, geometry = self.prepare(page)
        sample = self.target(self.coco.imgToAnns[image_id], geometry)
        sample.update(image=pil_to_tensor(resized), image_id=image_id, page_geometry=geometry)
        if self.canvas_transform is not None:
            sample.update(self.canvas_transform(resized, geometry))
        elif self.keep_page:
            sample["source_page"] = page
        return sample


class DirectoryImages:
    def __init__(self, directory):
        self.directory = Path(directory)

    def open(self, name):
        return (self.directory / name).open("rb")


def configure_data(experiment, split):
    spec = experiment["data"][split]
    with open(resolve_path(experiment, spec["annotations"]), encoding="utf-8") as stream:
        data = json.load(stream)
    images = DirectoryImages(resolve_path(experiment, spec["images"]))
    return PageDataset(data, images, experiment, training=split == "train")
