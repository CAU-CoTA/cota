"""End-to-end optimization with no clean checkpoint or teacher."""
from training.strategy import SingleOptimizerStrategy


def create_strategy(model, criterion, settings, context=None):
    return SingleOptimizerStrategy(model, criterion, settings)
