"""Stable deployment API for a normal import plus weights_only checkpoint."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from . import create_model, predict
from .preprocessing import prepare_image, valid_mask


class HeatmapPredictor:
    def __init__(self, model, io, channel_names, device="cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.io, self.channel_names = io, channel_names

    @classmethod
    def from_pretrained(cls, directory, device="cpu"):
        root = Path(directory)
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        model = create_model(config["model"])
        model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True), strict=True)
        return cls(model, config["preprocessing"], config["channel_names"], device)

    def __call__(self, image):
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                return self(opened)
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Normalize EXIF orientation first")
        tensor, _, geometry = prepare_image(image, self.io)
        with torch.inference_mode():
            valid = valid_mask(geometry, self.io).to(self.device)
            maps = predict(self.model, tensor.unsqueeze(0).to(self.device), valid)["heatmaps"][0].cpu().numpy()
        lo, hi = self.io["prediction_range"]
        if not np.isfinite(maps).all() or maps.min() < lo or maps.max() > hi:
            raise ValueError("Prediction violates saved output contract")
        return {"heatmaps": maps, "geometry": geometry, "channel_names": self.channel_names}
