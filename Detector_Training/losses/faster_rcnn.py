"""Weight the native training terms returned by torchvision RPN and ROI heads."""
from torch import nn


class NativeTerms(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, groups, samples):
        names = {name for terms in groups.values() for name in terms}
        if names != self.weights.keys():
            raise ValueError(f"Expected weights for the detector loss terms {sorted(names)}")
        self.last_terms = {name: value.detach() for terms in groups.values() for name, value in terms.items()}
        return sum(sum(value * self.weights[name] for name, value in terms.items())
                   for terms in groups.values())
