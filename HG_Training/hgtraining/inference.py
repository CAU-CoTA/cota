"""Inference uses only the checkpoint's definitions and preprocessing contract."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from .checkpoints import load_model
from .data import prepare_image, valid_mask


def save_preview(maps, path, channel_names, target=None):
    rows = [maps] + ([target] if target is not None else [])
    height, width = maps.shape[-2:]
    canvas = Image.new("RGB", (width * maps.shape[0], (height + 24) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, fields in enumerate(rows):
        for channel, field in enumerate(fields):
            rendered = Image.fromarray(np.rint(np.clip(field, 0, 1) * 255).astype(np.uint8)).convert("RGB")
            x, y = channel * width, row * (height + 24)
            canvas.paste(rendered, (x, y + 24))
            draw.text((x + 3, y + 3), ("PRED " if row == 0 else "GT ") + str(channel_names[channel]), fill="black")
    canvas.save(path)


def predict(checkpoint, image_path, output, device="cpu"):
    model, state, module = load_model(checkpoint, device)
    contract = state["contract"]
    with Image.open(image_path) as image:
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Normalize EXIF orientation first")
        prepare = module.prepare_image if contract.get("pipeline") in ("modular-clean-1", "modular-hg-1") else prepare_image
        tensor, _, geometry = prepare(image, contract["io"])
    mask = module.valid_mask if contract.get("pipeline") in ("modular-clean-1", "modular-hg-1") else valid_mask
    valid = mask(geometry, contract["io"]).to(device)
    with torch.inference_mode():
        result = module.predict(model, tensor.unsqueeze(0).to(device), valid)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    maps = result["heatmaps"][0].cpu().numpy()
    lo, hi = contract["io"]["prediction_range"]
    if not np.isfinite(maps).all() or maps.min() < lo or maps.max() > hi:
        raise ValueError("Prediction violates the saved output contract")
    np.save(output / "heatmaps.npy", maps)
    # Export arbitrary diagnostic tensors supplied by the model, without required VQ fields.
    arrays = {key: value[0].cpu().numpy() for key, value in result.items()
              if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == 1 and key != "heatmaps"}
    np.savez(output / "diagnostics.npz", **arrays)
    geometry["channel_names"] = contract["target"]["config"]["channel_names"]
    (output / "geometry.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    save_preview(maps, output / "preview.png", geometry["channel_names"])
    print(f"Saved {maps.shape} heatmaps to {output}", flush=True)
    return maps
