"""Three-stage Swin with a stride-8 FPN and a compact Faster R-CNN head."""
from collections import OrderedDict

from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

from .faster_rcnn import PageTransform
from .swin import SwinStage


class SwinBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict({
            "proj": nn.Conv2d(3, 96, 4, stride=4),
            "norm": nn.LayerNorm(96),
        })
        self.layers = nn.ModuleList(SwinStage(i, first) for i, first in enumerate((0, 2, 4)))
        self.layers[0].blocks = self.layers[0].blocks[:1]
        # Match the RCNN baseline's frozen stem and first stage. The merge is trainable.
        self.patch_embed.requires_grad_(False)
        self.layers[0].blocks.requires_grad_(False)
        self.norm1 = nn.LayerNorm(192)
        self.norm2 = nn.LayerNorm(384)
        self.norm3 = nn.LayerNorm(768)

    def forward(self, images):
        x = self.patch_embed["norm"](self.patch_embed["proj"](images).permute(0, 2, 3, 1))
        x = self.layers[0].downsample(self.layers[0].blocks(x))
        stride8 = self.layers[1].blocks(x)
        stride16 = self.layers[2].blocks(self.layers[1].downsample(stride8))
        stride32 = self.layers[2].downsample(stride16)
        return OrderedDict(
            p3=self.norm1(stride8).permute(0, 3, 1, 2),
            p4=self.norm2(stride16).permute(0, 3, 1, 2),
            p5=self.norm3(stride32).permute(0, 3, 1, 2),
        )


class SwinFPN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = SwinBody()
        self.out_channels = channels
        self.fpn = FeaturePyramidNetwork([192, 384, 768], channels, extra_blocks=LastLevelMaxPool())

    def forward(self, images):
        return self.fpn(self.body(images))


class Detector(nn.Module):
    def __init__(self, classes, *, fpn_channels, box_head_width, mean, std, pad_divisor,
                 max_detections, anchor_sizes, proposals, roi_samples):
        super().__init__()
        backbone = SwinFPN(fpn_channels)
        anchors = AnchorGenerator(tuple((size,) for size in anchor_sizes), ((0.5, 1.0, 2.0),) * 4)
        self.network = FasterRCNN(
            backbone, rpn_anchor_generator=anchors,
            rpn_pre_nms_top_n_train=proposals["pre_train"], rpn_post_nms_top_n_train=proposals["post_train"],
            rpn_pre_nms_top_n_test=proposals["pre_test"], rpn_post_nms_top_n_test=proposals["post_test"],
            box_roi_pool=MultiScaleRoIAlign(["p3", "p4", "p5"], output_size=7, sampling_ratio=2),
            box_head=TwoMLPHead(fpn_channels * 7 * 7, box_head_width),
            box_predictor=FastRCNNPredictor(box_head_width, classes + 1),
            box_batch_size_per_image=roi_samples, box_detections_per_img=max_detections,
        )
        transform = self.network.transform
        self.network.transform = PageTransform(transform.min_size, transform.max_size, mean, std,
                                               size_divisible=pad_divisor)

    def forward(self, samples, transform_features=None):
        images = [sample["image"] for sample in samples]
        targets = [dict(boxes=s["boxes"], labels=s["labels"]) for s in samples] if self.training else None
        images, targets = self.network.transform(images, targets)
        features = self.network.backbone(images.tensors)
        if transform_features is not None:
            conditioned = transform_features(tuple(features.values()), images.tensors.shape[-2:])
            features = OrderedDict(zip(features, conditioned, strict=True))
        proposals, rpn_losses = self.network.rpn(images, features, targets)
        detections, roi_losses = self.network.roi_heads(features, proposals, images.image_sizes, targets)
        if self.training:
            return {"rpn": rpn_losses, "roi": roi_losses}
        return detections
