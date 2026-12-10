"""Recovery supervision for code-prediction models: heatmap MSE + teacher-code CE + latent distillation.

latent term: relative L2 between the student's pre-quantization latent (degraded page) and the teacher's latent
(clean page), weighted by valid tokens and normalized by the teacher latent energy, so it is scale-free.
It is always logged; latent_weight=0 removes it from the optimized loss.
"""
from dataclasses import dataclass
import math
from torch import nn
from torch.nn import functional as F
from losses.functional import heatmap_mse


@dataclass
class LossConfig:
    heatmap_weight: float = 50.0
    code_weight: float = 1.0
    latent_weight: float = 0.0
    label_smoothing: float = 0.1

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.label_smoothing >= 1:
            raise ValueError("label_smoothing must be < 1")


def token_weights(valid, size):
    weights = F.interpolate(valid.float(), size=size, mode="area")  # B,1,h,w
    if (weights.flatten(1).sum(1) <= 0).any():
        raise ValueError("Sample has no valid pixels")
    return weights


class CodeDistillCriterion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, result, batch):
        c = self.config
        valid, labels = batch["valid_mask"], batch["teacher_codes"]
        weights = token_weights(valid, labels.shape[-2:])
        flat = weights.flatten(1)
        logits = result["code_logits"]  # B,N,K
        ce = F.cross_entropy(logits.transpose(1, 2), labels.flatten(1), reduction="none",
                             label_smoothing=c.label_smoothing)
        code_ce = ((ce * flat).sum(1) / flat.sum(1)).mean()
        accuracy = (((logits.argmax(-1) == labels.flatten(1)).float() * flat).sum(1) / flat.sum(1)).mean()
        student, teacher = result["latent"], batch["teacher_latent"]
        error = ((student - teacher).square() * weights).sum((1, 2, 3))
        energy = (teacher.square() * weights).sum((1, 2, 3)).clamp_min(1e-8)
        latent = (error / energy).mean()
        mse = heatmap_mse(result["heatmaps"], batch["target"], valid)
        loss = c.heatmap_weight * mse + c.code_weight * code_ce + c.latent_weight * latent
        metrics = {"code_ce": code_ce, "code_accuracy": accuracy, "latent_relative_mse": latent}
        if "teacher_baseline" in result:
            metrics["clean_generator_baseline_mse"] = heatmap_mse(result["teacher_baseline"], batch["target"], valid)
        return loss, metrics
