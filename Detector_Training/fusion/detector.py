"""Condition post-neck features with a frozen HG training checkpoint."""
from torch import nn

from training.experiment import build, entry_point
from .heatmaps import FrozenHeatmaps


class FusedDetector(nn.Module):
    def __init__(self, detector, feature_channels, feature_fusion, heatmap_loader, checkpoint):
        super().__init__()
        if not checkpoint:
            raise ValueError("Set hg_checkpoint to the HG training .pt for fusion")
        self.detector = detector
        self.hg = FrozenHeatmaps(checkpoint, entry_point(heatmap_loader))
        self.levels = nn.ModuleList(build(feature_fusion, c, self.hg.channels) for c in feature_channels)

    def configure_dataset(self, dataset, input_spec):
        if getattr(dataset, "keep_page", False) and hasattr(dataset, "canvas_transform"):
            dataset.canvas_transform = self.hg.canvas_transform(input_spec)

    def checkpoint_inputs(self):
        if self.hg.checkpoint_definition is None:
            raise ValueError("The selected HG loader must supply a portable model definition")
        return {"checkpoint": self.hg.checkpoint_definition}

    def epoch_metrics(self):
        return {f"gamma_level_{i}": layer.gamma.detach().item()
                for i, layer in enumerate(self.levels) if hasattr(layer, "gamma") and layer.gamma.numel() == 1}

    def forward(self, samples):
        def condition(features, canvas_shape):
            maps = self.hg(samples, canvas_shape, features[0].device)
            return tuple(layer(feature, maps) for layer, feature in zip(self.levels, features, strict=True))
        return self.detector(samples, transform_features=condition)
