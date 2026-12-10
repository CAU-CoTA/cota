"""Shared mathematical operations, independent of any model architecture."""
import torch
from torch.nn import functional as F


def heatmap_mse(prediction, target, valid):
    if prediction.shape != target.shape or valid.shape != (target.shape[0], 1, *target.shape[-2:]):
        raise ValueError("Prediction/GT/mask shapes differ")
    numerator = ((prediction - target).square() * valid).sum((1, 2, 3))
    denominator = valid.sum((1, 2, 3)) * target.shape[1]
    return (numerator / denominator.clamp_min(1e-8)).mean()


def code_loss(logits, labels, valid):
    weights = F.interpolate(valid.float(), size=labels.shape[-2:], mode="area").flatten(1)
    if (weights.sum(1) <= 0).any():
        raise ValueError("Sample has no valid pixels")
    loss = F.cross_entropy(logits.transpose(1, 2), labels.flatten(1), reduction="none")
    return ((loss * weights).sum(1) / weights.sum(1)).mean()


def code_accuracy(logits, labels, valid):
    weights = F.interpolate(valid.float(), size=labels.shape[-2:], mode="area").flatten(1)
    correct = (logits.argmax(-1) == labels.flatten(1)).float()
    return ((correct * weights).sum(1) / weights.sum(1).clamp_min(1e-8)).mean()
