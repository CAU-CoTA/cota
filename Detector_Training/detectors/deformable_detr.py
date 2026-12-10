"""Three-scale Deformable DETR with a ResNet backbone."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models.resnet import Bottleneck, ResNet

from .deformable_layers import batch_pages, BoxHead, DecoderLayer, Encoder, Projection
from .set_prediction import predictions


def run_block(recompute, block, *args):
    if recompute:
        return checkpoint(block, *args, use_reentrant=False)
    return block(*args)


class ResNetFeatures(nn.Module):
    def __init__(self, backbone_blocks, frozen_stages, freeze_batch_norm):
        super().__init__()
        # Each output stage takes its weights from the matching COCO backbone stage.
        for index, (depth, available) in enumerate(zip(backbone_blocks, (3, 4, 6, 3), strict=True), 1):
            if not 1 <= depth <= available:
                raise ValueError(f"Invalid ResNet block count for layer{index}: {depth}")
        resnet = ResNet(Bottleneck, backbone_blocks)
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            setattr(self, name, getattr(resnet, name))
        if not -1 <= frozen_stages <= 4:
            raise ValueError("frozen_stages must be between -1 and 4")
        self.frozen_stages = frozen_stages
        self.freeze_batch_norm = freeze_batch_norm
        if frozen_stages >= 0:
            self.conv1.requires_grad_(False)
            self.bn1.requires_grad_(False)
        for i in range(1, frozen_stages + 1):
            getattr(self, f"layer{i}").requires_grad_(False)
        if freeze_batch_norm:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_stages >= 0:
            self.bn1.eval()
        for i in range(1, self.frozen_stages + 1):
            getattr(self, f"layer{i}").eval()
        if self.freeze_batch_norm:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def _stem(self, x):
        return self.maxpool(self.relu(self.bn1(self.conv1(x))))

    def forward(self, x):
        recompute = self.training and torch.is_grad_enabled()
        # A training BatchNorm would update its running statistics again during replay.
        stem_checkpoint = recompute and self.frozen_stages < 0 and not self.bn1.training
        x = run_block(stem_checkpoint, self._stem, x)
        features = []
        for index, stage in enumerate((self.layer1, self.layer2, self.layer3, self.layer4), 1):
            stage_checkpoint = recompute and index > self.frozen_stages and not any(
                isinstance(module, nn.BatchNorm2d) and module.training for module in stage.modules()
            )
            x = run_block(stage_checkpoint, stage, x)
            if index >= 2:
                features.append(x)
        return tuple(features)


class ThreeScaleNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(Projection(channels, 1) for channels in (512, 1024, 2048))

    def forward(self, features):
        return [conv(feature) for conv, feature in zip(self.convs, features, strict=True)]


class Detector(nn.Module):
    def __init__(self, classes, *, max_detections, num_queries, ffn_dim, dropout, frozen_stages,
                 freeze_batch_norm, mean, std, pad_divisor, backbone_blocks, encoder_layers, decoder_layers):
        super().__init__()
        self.max_detections = max_detections
        self.mean, self.std, self.pad_divisor = mean, std, pad_divisor
        self.backbone = ResNetFeatures(backbone_blocks, frozen_stages, freeze_batch_norm)
        self.neck = ThreeScaleNeck()
        self.level_embed = nn.Parameter(torch.zeros(3, 256))
        self.encoder = Encoder(3, ffn_dim, dropout, depth=encoder_layers)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(DecoderLayer(3, ffn_dim, dropout) for _ in range(decoder_layers))
        self.bbox_head = BoxHead(classes, decoder_layers, shared=True)
        self.query_embedding = nn.Embedding(num_queries, 512)
        self.reference_points_fc = nn.Linear(256, 2)

    def forward(self, samples, transform_features=None):
        recompute = self.training and torch.is_grad_enabled()
        images, padding = batch_pages(samples, self.mean, self.std, self.pad_divisor)
        features = run_block(recompute, self.neck, self.backbone(images))
        if transform_features:
            features = transform_features(features, images.shape[-2:])
        memory, mask, ratio, shapes, _ = self.encoder(features, padding, self.level_embed, 10000, -0.5)
        pos, query = self.query_embedding.weight.expand(len(samples), -1, -1).chunk(2, dim=-1)
        reference = self.reference_points_fc(pos).sigmoid()
        locations = reference[:, :, None] * ratio[:, None]
        outputs = []
        for index, layer in enumerate(self.decoder.layers):
            query = run_block(recompute, layer, query, pos, memory, mask, locations, shapes)
            outputs.append(self.bbox_head(index, query, reference))
        if self.training:
            return outputs
        return predictions(outputs[-1], samples, self.max_detections)
