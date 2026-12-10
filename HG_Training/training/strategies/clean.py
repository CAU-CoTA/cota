"""Default single-optimizer policy; replace this file for a custom strategy."""
from training.strategy import SingleOptimizerStrategy


def create_strategy(model, criterion, settings, context=None):
    return SingleOptimizerStrategy(model, criterion, settings)
