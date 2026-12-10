from .criterion import HeatmapVQCriterion, LossConfig


def create_criterion(config):
    return HeatmapVQCriterion(LossConfig(**config))
