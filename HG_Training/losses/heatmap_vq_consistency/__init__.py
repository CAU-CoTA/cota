from .criterion import HeatmapVQConsistencyCriterion, LossConfig


def create_criterion(config):
    return HeatmapVQConsistencyCriterion(LossConfig(**config))
