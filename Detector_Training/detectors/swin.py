"""Swin stages for the Faster R-CNN backbone."""
from torch import nn
from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock


# Retained block indices in the pretrained Swin-T backbone.
BACKBONE_BLOCKS = ((0, 1), (0, 1), (0, 5))


class SwinStage(nn.Module):
    def __init__(self, stage, first):
        super().__init__()
        width = 96 * 2**stage
        self.blocks = nn.Sequential(*[
            SwinTransformerBlock(width, 3 * 2**stage, [7, 7], [3 * (index % 2)] * 2,
                                 stochastic_depth_prob=0.1 * (first + index) / 11)
            for index in BACKBONE_BLOCKS[stage]
        ])
        self.downsample = PatchMerging(width)
