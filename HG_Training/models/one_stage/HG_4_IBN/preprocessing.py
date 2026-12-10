from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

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

def valid_mask(geometry, io):
    ch, cw = geometry["canvas_size"]
    mask = torch.zeros(1, 1, ch, cw)
    left, top = geometry["left"], geometry["top"]
    mask[:, :, top:top + geometry["resized_height"], left:left + geometry["resized_width"]] = 1
    return F.interpolate(mask, size=size_pair(io["output_size"]), mode="area")
