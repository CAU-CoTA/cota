"""Loss composition belongs to the criterion, not the model or trainer."""
from dataclasses import dataclass
import math
from torch import nn
from losses.functional import heatmap_mse


@dataclass
class LossConfig:
    heatmap_weight: float = 1.0
    vq_weight: float = 1.0
    codebook_weight: float = 1.0
    commitment_beta: float = 0.25

    def __post_init__(self):
        for key, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")


class HeatmapVQCriterion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, result, batch):
        c = self.config
        mse = heatmap_mse(result["heatmaps"], batch["target"], batch["valid_mask"])
        vq = c.codebook_weight * result["codebook_loss"] + c.commitment_beta * result["commitment_loss"]
        loss = c.heatmap_weight * mse + c.vq_weight * vq
        return loss, {"vq_loss": vq, "codebook_loss": result["codebook_loss"],
                      "commitment_loss": result["commitment_loss"]}
