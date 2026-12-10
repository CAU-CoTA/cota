"""AugMix (Hendrycks et al., ICLR 2020), "AugMix: A Simple Data Processing Method to Improve Robustness
and Uncertainty". Follows the official implementation (github.com/google-research/augmix, augment_and_mix)
with its default hyperparameters: width 3 chains, random depth 1-3, severity 3, Dirichlet/Beta alpha 1.

Operations: the non-geometric ops of the official AugMix list (autocontrast, equalize, posterize, solarize).
The geometric ops (rotate, shear, translate) are omitted because they move the page content while the
GT heatmap is fixed to the clean page geometry. Like the paper, no op overlapping the test corruptions is added.
Mixing is done in [0,1] pixel space, which equals the official mixing of normalized tensors (normalization is affine).
"""
AUGMENT_CONFIG_API_VERSION = 1
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps


@dataclass
class AugmentConfig:
    prob: float = 1.0      # the paper augments every training image
    severity: int = 3
    width: int = 3
    depth: int = -1        # -1: random depth in [1, 3] per chain
    alpha: float = 1.0

    def __post_init__(self):
        if not 0 <= self.prob <= 1:
            raise ValueError("prob must be in [0,1]")
        if not 1 <= self.severity <= 10 or self.width < 1 or self.depth == 0 or self.depth < -1 or self.alpha <= 0:
            raise ValueError("Invalid AugMix parameters")


def _int_parameter(level, maxval):
    return int(level * maxval / 10)


def _sample_level(rng, severity):
    return rng.uniform(0.1, severity)


def autocontrast(image, rng, severity):
    return ImageOps.autocontrast(image)


def equalize(image, rng, severity):
    return ImageOps.equalize(image)


def posterize(image, rng, severity):
    level = _int_parameter(_sample_level(rng, severity), 4)
    return ImageOps.posterize(image, 4 - level)


def solarize(image, rng, severity):
    level = _int_parameter(_sample_level(rng, severity), 256)
    return ImageOps.solarize(image, 256 - level)


OPERATIONS = (autocontrast, equalize, posterize, solarize)


def degrade(image, rng, config):
    """PIL RGB page (original size) -> PIL RGB page of the same size."""
    if config.prob <= 0 or (config.prob < 1 and rng.random() >= config.prob):
        return image
    image = image.convert("RGB")
    original = np.asarray(image, dtype=np.float32) / 255.0
    weights = rng.dirichlet([config.alpha] * config.width).astype(np.float32)
    m = np.float32(rng.beta(config.alpha, config.alpha))
    mix = np.zeros_like(original)
    for i in range(config.width):
        chain = image.copy()
        depth = config.depth if config.depth > 0 else int(rng.integers(1, 4))
        for _ in range(depth):
            operation = OPERATIONS[int(rng.integers(0, len(OPERATIONS)))]
            chain = operation(chain, rng, config.severity)
        mix += weights[i] * (np.asarray(chain, dtype=np.float32) / 255.0)
    mixed = (1 - m) * original + m * mix
    return Image.fromarray(np.clip(np.round(mixed * 255.0), 0, 255).astype(np.uint8))
