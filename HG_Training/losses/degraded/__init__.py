from .criterion import DegradedCriterion, LossConfig


def create_criterion(config):
    return DegradedCriterion(LossConfig(**config))
