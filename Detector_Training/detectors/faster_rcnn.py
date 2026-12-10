"""Faster R-CNN with a five-level ResNet FPN."""
from collections import OrderedDict

from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.models.resnet import Bottleneck, ResNet
from torchvision.ops.misc import FrozenBatchNorm2d


class PageTransform(GeneralizedRCNNTransform):
    def resize(self, image, target=None):
        # Dataset transforms already resized the image and its boxes together.
        return image, target


class Detector(nn.Module):
    def __init__(self, classes, *, max_detections, trainable_layers, mean, std, pad_divisor,
                 backbone_blocks, fpn_channels, box_head_width):
        super().__init__()
        body = ResNet(Bottleneck, backbone_blocks, norm_layer=FrozenBatchNorm2d)
        if not 0 <= trainable_layers <= 5:
            raise ValueError("trainable_layers must be between 0 and 5")
        stages = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_layers]
        for name, parameter in body.named_parameters():
            parameter.requires_grad_(name.startswith(tuple(stages)))
        for module in body.modules():
            if isinstance(module, FrozenBatchNorm2d):
                module.eps = 0.0  # Matches torchvision's COCO_V1 checkpoint.
        features = {f"layer{i+1}": str(i) for i in range(4)}
        backbone = BackboneWithFPN(body, features, [256, 512, 1024, 2048], fpn_channels)
        self.network = FasterRCNN(
            backbone,
            box_head=TwoMLPHead(fpn_channels * 7 * 7, box_head_width),
            box_predictor=FastRCNNPredictor(box_head_width, classes + 1),
            box_detections_per_img=max_detections,
        )
        transform = self.network.transform
        self.network.transform = PageTransform(transform.min_size, transform.max_size, mean, std,
                                               size_divisible=pad_divisor)

    def forward(self, samples, transform_features=None):
        images = [s["image"] for s in samples]
        targets = [dict(boxes=s["boxes"], labels=s["labels"]) for s in samples] if self.training else None
        images, targets = self.network.transform(images, targets)
        features = self.network.backbone(images.tensors)
        if transform_features:
            modified = transform_features(tuple(features.values()), images.tensors.shape[-2:])
            features = OrderedDict(zip(features.keys(), modified, strict=True))
        proposals, rpn_losses = self.network.rpn(images, features, targets)
        detections, roi_losses = self.network.roi_heads(features, proposals, images.image_sizes, targets)
        if self.training:
            return {"rpn": rpn_losses, "roi": roi_losses}
        return detections
