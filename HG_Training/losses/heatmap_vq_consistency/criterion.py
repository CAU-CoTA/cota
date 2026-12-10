"""Heatmap + VQ loss plus an AugMix-style consistency term (Hendrycks et al., ICLR 2020).

The heatmap and VQ terms are those of the heatmap_vq criterion. During training the strategy also returns
the heatmaps of the clean page (`clean_heatmaps`); the consistency term is the Jensen-Shannon divergence
between the per-pixel Bernoulli predictions on the given page and on its clean page, averaged over valid
pixels and channels. AugMix uses the JSD over (clean, augmix1, augmix2); here the pair (clean, given page)
is used. consistency_weight defaults to the paper's lambda = 12. Without clean heatmaps (validation/test)
the term is zero, so the reported loss is the plain heatmap + VQ loss.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from losses.functional import heatmap_mse


@dataclass
class LossConfig:
    heatmap_weight: float = 1.0
    vq_weight: float = 1.0
    codebook_weight: float = 1.0
    commitment_beta: float = 0.25
    consistency_weight: float = 12.0

    def __post_init__(self):
        for key, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")


def bernoulli_jsd(p, q, valid, eps=1e-7):
    p, q = p.clamp(eps, 1 - eps), q.clamp(eps, 1 - eps)
    m = (p + q) / 2

    def kl(a):
        return a * (a / m).log() + (1 - a) * ((1 - a) / (1 - m)).log()

    divergence = (kl(p) + kl(q)) / 2 * valid
    return (divergence.sum((1, 2, 3)) / (valid.sum((1, 2, 3)) * p.shape[1]).clamp_min(1e-8)).mean()


class HeatmapVQConsistencyCriterion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, result, batch):
        c = self.config
        valid = batch["valid_mask"]
        mse = heatmap_mse(result["heatmaps"], batch["target"], valid)
        vq = c.codebook_weight * result["codebook_loss"] + c.commitment_beta * result["commitment_loss"]
        loss = c.heatmap_weight * mse + c.vq_weight * vq
        metrics = {"vq_loss": vq, "codebook_loss": result["codebook_loss"],
                   "commitment_loss": result["commitment_loss"]}
        if "clean_heatmaps" in result:
            consistency = bernoulli_jsd(result["heatmaps"], result["clean_heatmaps"], valid)
            loss = loss + c.consistency_weight * consistency
            metrics["consistency_jsd"] = consistency
        return loss, metrics
