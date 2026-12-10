"""Method 1: bbox boundary Gaussian. Edit method-specific settings here."""
import math
import numpy as np

# Method 1 hyperparameter: Gaussian width in ORIGINAL image pixels.
# The default value used by experiments is declared in HeatmapConfig below.
M1_SIGMA_ORIGINAL_PX = 8.0


def boundary_heatmaps(annotations, category_channels, height, width, sigma=None, channels=2):
    """Boundary Gaussian heatmap of each bbox.

    Rasterize clipped COCO xywh with floor/ceil. Compute Euclidean distance to
    each instance's one-pixel inner rectangle boundary, then max within channel.
    Channels overlap independently. Sigma is in ORIGINAL image pixels.
    The rectangular formula avoids full-page masks/distance transforms per box.
    """
    if sigma is None:
        sigma = M1_SIGMA_ORIGINAL_PX
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    maps = np.zeros((channels, height, width), dtype=np.float32)
    radius = math.ceil(16 * sigma)
    for annotation in annotations:
        channel = category_channels[annotation["category_id"]]
        bbox = annotation["bbox"]
        if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
            raise ValueError(f"Invalid bbox: {bbox}")
        x, y, bw, bh = bbox
        if bw < 0 or bh < 0:
            raise ValueError(f"Negative bbox extent: {bbox}")
        if bw == 0 or bh == 0:
            continue
        x0, y0 = min(width, max(0, math.floor(x))), min(height, max(0, math.floor(y)))
        x1, y1 = min(width, max(0, math.ceil(x + bw))), min(height, max(0, math.ceil(y + bh)))
        if x0 >= x1 or y0 >= y1:
            continue
        left, top = max(0, x0 - radius), max(0, y0 - radius)
        right, bottom = min(width, x1 + radius), min(height, y1 + radius)
        xx = np.arange(left, right, dtype=np.float32)[None, :]
        yy = np.arange(top, bottom, dtype=np.float32)[:, None]
        dx = np.maximum(np.maximum(x0 - xx, xx - (x1 - 1)), 0)
        dy = np.maximum(np.maximum(y0 - yy, yy - (y1 - 1)), 0)
        outside_squared = dx * dx + dy * dy
        inside_distance = np.minimum(np.minimum(xx - x0, x1 - 1 - xx),
                                     np.minimum(yy - y0, y1 - 1 - yy))
        distance_squared = np.where(inside_distance >= 0, inside_distance ** 2, outside_squared)
        values = np.exp(-0.5 * distance_squared / sigma ** 2).astype(np.float32)
        destination = maps[channel, top:bottom, left:right]
        np.maximum(destination, values, out=destination)
    return maps



CONFIG_API_VERSION = 1
METHOD_NAME = 'gaussian_boundary'
from dataclasses import dataclass, field

@dataclass
class HeatmapConfig:
    sigma_original_px: float = 8.0
    channel_names: tuple = ("text", "visual")
    groups: dict = field(default_factory=lambda: {
        "publaynet": {"text": ["text", "title", "list"], "visual": ["figure", "table"]},
        "doclaynet": {"text": ["text", "title", "section-header", "list-item", "caption",
                                  "footnote", "page-header", "page-footer", "formula"],
                      "visual": ["picture", "table"]}})

def make_heatmaps(annotations, category_channels, height, width, config):
    return boundary_heatmaps(annotations, category_channels, height, width, sigma=config.sigma_original_px, channels=len(config.channel_names))
