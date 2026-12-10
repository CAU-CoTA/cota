from stacked_hourglass import hg2
from torch import nn
from torch.nn import functional as F


class StackedHourglassHeatmaps(nn.Module):
    def __init__(self, settings):
        super().__init__()
        architecture = settings["architecture"]
        self.output_size = architecture["output_size"]
        self.network = hg2(pretrained=False, num_classes=architecture["heatmap_channels"])

    def forward(self, image):
        logits = self.network(image)[-1]
        logits = F.interpolate(logits, size=(self.output_size, self.output_size),
                               mode="bilinear", align_corners=False)
        return {"heatmaps": logits.sigmoid()}
