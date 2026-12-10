"""Restore a fixed HG and project its heatmaps into detector coordinates."""
from functools import partial

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor


def _size_pair(size):
    return (size, size) if isinstance(size, int) else tuple(size)


def _hg_from_canvas(canvas, geometry, *, input_size, resample):
    # Only this CPU transform and its two arguments are passed to dataset workers.
    h, w = geometry["source_shape"]
    sx, sy = geometry["scale"]
    left, top = geometry["offset"]
    hg_geometry = dict(original_width=w, original_height=h, resized_width=round(w * sx),
                       resized_height=round(h * sy), left=left, top=top,
                       canvas_size=[canvas.height, canvas.width], scale_x=sx, scale_y=sy)
    ih, iw = input_size
    return {"hg_pixels": pil_to_tensor(canvas.resize((iw, ih), resample)), "hg_geometry": hg_geometry}


class FrozenHeatmaps(nn.Module):
    def __init__(self, checkpoint, loader):
        super().__init__()
        self.generator, self.definition, preprocessing, contract, *definition = loader(checkpoint)
        self.checkpoint_definition = definition[0] if definition else None
        self.io = contract["io"]
        self.channels = len(contract["target"]["config"]["channel_names"])
        self.prepare_image = preprocessing.prepare_image
        self.valid_mask = preprocessing.valid_mask
        self.generator.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        return super().train(False)

    def canvas_transform(self, input_spec):
        io = self.io
        p = input_spec.get("parameters", {})
        fill = p.get("fill", 255)
        if (input_spec["builder"] != "datasets.transforms:resize_page" or io["image_mode"] != "RGB"
                or tuple(p.get("canvas") or ()) != _size_pair(io["canvas_size"])
                or tuple(p.get("anchor", (0.5, 0.5))) != tuple(io["padding_anchor"])
                or tuple(io["padding_value"]) != (fill, fill, fill)
                or p.get("resample", "bilinear").lower() != io["image_resample"].lower()):
            return None
        return partial(_hg_from_canvas, input_size=_size_pair(io["input_size"]),
                       resample=Image.Resampling[io["image_resample"].upper()])

    @torch.no_grad()
    def forward(self, samples, canvas_shape, device):
        if "hg_pixels" in samples[0]:
            inputs = torch.stack([s["hg_pixels"] for s in samples]).to(device, dtype=torch.float32)
            inputs.div_(self.io["pixel_scale"])
            inputs.sub_(inputs.new_tensor(self.io["mean"])[None, :, None, None])
            inputs.div_(inputs.new_tensor(self.io["std"])[None, :, None, None])
            geometries = [s["hg_geometry"] for s in samples]
        else:
            prepared = [self.prepare_image(sample["source_page"], self.io) for sample in samples]
            inputs = torch.stack([item[0] for item in prepared]).to(device)
            geometries = [item[2] for item in prepared]
        masks = torch.stack([self.valid_mask(g, self.io).squeeze(0) for g in geometries]).to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            maps = self.definition.predict(self.generator, inputs, masks)["heatmaps"].float()
        return torch.stack([
            align_to_detector(heatmap, geometry, sample["page_geometry"], canvas_shape)
            for heatmap, geometry, sample in zip(maps, geometries, samples)
        ])


def align_to_detector(heatmap, hg_geometry, detector_geometry, canvas_shape):
    height, width = canvas_shape
    source_h, source_w = detector_geometry["source_shape"]
    sx, sy = detector_geometry["scale"]
    left, top = detector_geometry["offset"]
    hg_size = hg_geometry["canvas_size"]
    hg_height, hg_width = (hg_size, hg_size) if isinstance(hg_size, int) else hg_size
    x = (torch.arange(width, device=heatmap.device, dtype=heatmap.dtype) + 0.5 - left) / sx
    y = (torch.arange(height, device=heatmap.device, dtype=heatmap.dtype) + 0.5 - top) / sy
    valid_x = (x >= 0) & (x < source_w)
    valid_y = (y >= 0) & (y < source_h)
    gx = 2 * (x * hg_geometry["resized_width"] / source_w + hg_geometry["left"]) / hg_width - 1
    gy = 2 * (y * hg_geometry["resized_height"] / source_h + hg_geometry["top"]) / hg_height - 1
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    aligned = F.grid_sample(heatmap.unsqueeze(0), grid, padding_mode="zeros", align_corners=False)[0]
    return aligned * (valid_y[:, None] & valid_x[None, :])
