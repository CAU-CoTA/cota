"""Initialize the Swin body and compatible Faster R-CNN layers from COCO detectors."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlsplit

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

from detectors.swin import BACKBONE_BLOCKS


class _TrainingMetadata:
    """Inert stand-in for configuration objects serialized with the optimizer."""


def _cached_release(config):
    url = config["source"]
    digest = config["sha256"]
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / Path(urlsplit(url).path).name
    if path.is_file():
        checksum = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() == digest:
            return path
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.hub.download_url_to_file(url, str(temporary), hash_prefix=digest)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _backbone_key(name):
    parts = name.split(".")
    if parts[0] == "layers" and parts[2] == "blocks":
        parts[3] = str(BACKBONE_BLOCKS[int(parts[1])][int(parts[3])])
        name = ".".join(parts).replace(".mlp.0.", ".mlp.fc1.").replace(".mlp.3.", ".mlp.fc2.")
    return "backbone." + name


def load(model, config):
    body = model.network.backbone.body
    metadata = ("omegaconf.base.Metadata", "omegaconf.base.ContainerMetadata",
                "omegaconf.nodes.AnyNode", "omegaconf.listconfig.ListConfig")
    allowed = [defaultdict, Any, list, dict, int, *((_TrainingMetadata, name) for name in metadata)]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(_cached_release(config), map_location="cpu", weights_only=True, mmap=True)
    source = checkpoint["model"]
    tensors = {}
    for name in body.state_dict():
        tensor = source[_backbone_key(name)]
        tensors[name] = tensor.flatten() if name.endswith("relative_position_index") else tensor
    body.load_state_dict(tensors, strict=True)
    del source, checkpoint, tensors

    weights = FasterRCNN_ResNet50_FPN_Weights[config["rcnn_weights"]]
    reference = fasterrcnn_resnet50_fpn(weights=weights).state_dict()
    # The ResNet lateral projections take a different feature basis. Initialize them
    # with the new FPN, and leave the five-class predictor at its native initialization.
    for name, target in model.network.state_dict().items():
        if name.startswith("backbone.fpn.layer_blocks."):
            parts = name.split(".")
            parts[3] = str(int(parts[3]) + 1)  # Our first FPN output is P3, not P2.
            key = ".".join(parts)
        elif name.startswith(("rpn.head.", "roi_heads.box_head.")):
            key = name
        else:
            continue
        value = reference[key][tuple(slice(0, size) for size in target.shape)]
        if value.shape != target.shape:
            raise ValueError(f"Incompatible COCO tensor {key}: {value.shape}, expected {target.shape}")
        target.copy_(value)
