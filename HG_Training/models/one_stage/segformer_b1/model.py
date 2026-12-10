from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormerB1Heatmaps(nn.Module):
    def __init__(self, settings):
        super().__init__()
        architecture = settings["architecture"]
        self.output_size = architecture["output_size"]
        config = SegformerConfig(
            hidden_sizes=[64, 128, 320, 512], depths=[2, 2, 2, 2],
            num_attention_heads=[1, 2, 5, 8], sr_ratios=[8, 4, 2, 1],
            patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
            mlp_ratios=[4, 4, 4, 4], decoder_hidden_size=256,
            num_labels=architecture["heatmap_channels"],
        )
        self.network = SegformerForSemanticSegmentation(config)

    def forward(self, image):
        logits = self.network(pixel_values=image).logits
        logits = F.interpolate(logits, size=(self.output_size, self.output_size),
                               mode="bilinear", align_corners=False)
        return {"heatmaps": logits.sigmoid()}
