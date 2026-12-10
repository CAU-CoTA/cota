"""Transforms for RGB pages with annotations in source-page coordinates."""
import importlib.util
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image


class PageCorruption:
    def __init__(self, source, parameters):
        self.source = source
        self.parameters = parameters
        self._implementation = None

    def __call__(self, page):
        if self._implementation is None:
            name = f"detector_augmentation_{Path(self.source).stem}"
            spec = importlib.util.spec_from_file_location(name, self.source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            self._implementation = module.degrade, module.AugmentConfig(**self.parameters)
        degrade, config = self._implementation
        rng = np.random.default_rng(np.random.randint(0, 2**32, dtype=np.uint32))
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            result = degrade(page, rng, config)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        if result.size != page.size:
            raise ValueError("Page augmentation must preserve the box coordinate system")
        return result.convert("RGB")


def resize_page(page, *, scale=None, canvas=None, fill=255, anchor=(0.5, 0.5), resample="bilinear"):
    width, height = page.size
    if (scale is None) == (canvas is None):
        raise ValueError("Select one of scale or canvas")
    if canvas is not None:
        canvas_height, canvas_width = canvas
        ratio = min(canvas_width / width, canvas_height / height)
    else:
        long_side, short_side = sorted(scale, reverse=True)
        ratio = min(long_side / max(width, height), short_side / min(width, height))
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    result = page.resize((w, h), Image.Resampling[resample.upper()])
    left = top = 0
    if canvas is not None:
        left, top = int((canvas_width - w) * anchor[0]), int((canvas_height - h) * anchor[1])
        canvas = Image.new("RGB", (canvas_width, canvas_height), (fill,) * 3)
        canvas.paste(result, (left, top))
        result = canvas
    return result, dict(source_shape=(height, width), scale=(w / width, h / height), offset=(left, top))
