from .criterion import CodeDistillCriterion, LossConfig


def create_criterion(config):
    return CodeDistillCriterion(LossConfig(**config))
