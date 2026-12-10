"""Recovery supervision: code CE plus heatmap MSE, preserving original arithmetic."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from losses.functional import heatmap_mse, code_loss, code_accuracy


@dataclass
class LossConfig:
    heatmap_weight: float = 50.0
    code_loss_weight: float = 1.0
    regular_code_weight: float = 1.0
    messenger_code_weight: float = 1.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


class DegradedCriterion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, result, batch):
        labels, valid = batch["teacher_codes"], batch["valid_mask"]
        c = self.config
        mse = heatmap_mse(result["heatmaps"], batch["target"], valid)
        regular = code_loss(result["regular_logits"], labels, valid)
        messenger = code_loss(result["messenger_logits"], labels, valid)
        loss = c.code_loss_weight * (c.regular_code_weight * regular + c.messenger_code_weight * messenger) + c.heatmap_weight * mse
        weights = F.interpolate(valid, size=result["alpha"].shape[-2:], mode="area")
        metrics = {"regular_ce": regular, "messenger_ce": messenger,
            "regular_code_accuracy": code_accuracy(result["regular_logits"], labels, valid),
            "messenger_code_accuracy": code_accuracy(result["messenger_logits"], labels, valid),
            "alpha_mean": (result["alpha"] * weights).sum() / weights.sum().clamp_min(1e-8)}
        if "teacher_baseline" in result:
            metrics["clean_generator_baseline_mse"] = heatmap_mse(result["teacher_baseline"], batch["target"], valid)
        return loss, metrics
