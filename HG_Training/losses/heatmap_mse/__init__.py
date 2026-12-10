from torch import nn

from losses.functional import heatmap_mse


class HeatmapMSECriterion(nn.Module):
    def forward(self, result, batch):
        return heatmap_mse(result["heatmaps"], batch["target"], batch["valid_mask"]), {}


def create_criterion(config):
    if config:
        raise ValueError("Heatmap MSE takes no loss parameters")
    return HeatmapMSECriterion()
