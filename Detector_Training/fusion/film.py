"""Per-level residual conditioning without detector-specific assumptions."""
import torch
from torch import nn
from torch.nn import functional as F


class HeatmapFiLM(nn.Module):
    def __init__(self, feature_channels, heatmap_channels, hidden_channels):
        super().__init__()
        self.heatmaps = nn.Sequential(
            nn.Conv2d(2 * heatmap_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=2, dilation=2),
            nn.ReLU(),
        )
        self.features = nn.Conv2d(feature_channels, hidden_channels, 1)
        self.modulation = nn.Sequential(
            nn.Conv2d(2 * hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 2 * feature_channels, 1),
        )
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, feature, heatmap):
        size = feature.shape[-2:]
        pooled = torch.cat((F.adaptive_avg_pool2d(heatmap, size), F.adaptive_max_pool2d(heatmap, size)), dim=1)
        context = torch.cat((self.features(feature), self.heatmaps(pooled.to(feature.dtype))), dim=1)
        scale, shift = self.modulation(context).chunk(2, dim=1)
        return feature + self.gamma * (feature * scale + shift)
