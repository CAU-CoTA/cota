"""Multi-scale transformer layers for Deformable DETR."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def repeated(module, count, share=False):
    return nn.ModuleList(module if share else copy.deepcopy(module) for _ in range(count))


def position_encoding(coords, temperature=10000):
    dimensions = torch.arange(128, device=coords.device)
    frequencies = temperature ** (2 * (dimensions // 2) / 128)
    components = list(coords.unbind(-1))
    components[0], components[1] = components[1], components[0]
    encoded = []
    for component in components:
        angles = component[..., None] * (2 * math.pi) / frequencies
        encoded.append(torch.stack((angles[..., 0::2].sin(), angles[..., 1::2].cos()), -1).flatten(-2))
    return torch.cat(encoded, -1)


def batch_pages(samples, mean, std, pad_divisor):
    images = [sample["image"] for sample in samples]
    height = math.ceil(max(img.shape[1] for img in images) / pad_divisor) * pad_divisor
    width = math.ceil(max(img.shape[2] for img in images) / pad_divisor) * pad_divisor
    batch = images[0].new_zeros((len(images), 3, height, width))
    mask = torch.ones((len(images), height, width), dtype=torch.bool, device=batch.device)
    mean = batch.new_tensor(mean)[:, None, None]
    std = batch.new_tensor(std)[:, None, None]
    for i, img in enumerate(images):
        h, w = img.shape[-2:]
        batch[i, :, :h, :w] = (img - mean) / std
        mask[i, :h, :w] = False
    return batch, mask


class Projection(nn.Module):
    def __init__(self, channels, kernel, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(channels, 256, kernel, stride, kernel // 2, bias=False)
        self.gn = nn.GroupNorm(32, 256)

    def forward(self, x):
        return self.gn(self.conv(x))


def weighted_samples(feature, grid, weight):
    sampled = F.grid_sample(feature, 2 * grid - 1, align_corners=False, padding_mode="zeros")
    if not torch.is_grad_enabled() and torch.promote_types(sampled.dtype, weight.dtype) == sampled.dtype:
        return sampled.mul_(weight).sum(-1)
    return (sampled * weight).sum(-1)


class DeformableAttention(nn.Module):
    def __init__(self, levels, dropout, *, checkpoint_sampling=False):
        super().__init__()
        self.levels = levels
        self.checkpoint_sampling = checkpoint_sampling
        self.heads, self.points = 8, 4
        count = self.heads * levels * self.points
        self.sampling_offsets = nn.Linear(256, count * 2)
        self.attention_weights = nn.Linear(256, count)
        self.value_proj = nn.Linear(256, 256)
        self.output_proj = nn.Linear(256, 256)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, source, mask, reference, shapes):
        batch, queries = query.shape[:2]
        layout = (batch, queries, self.heads, self.levels, self.points)
        offsets = self.sampling_offsets(query).reshape(*layout, 2)
        weights = self.attention_weights(query).reshape(batch, queries, self.heads, -1).softmax(-1).reshape(layout)
        values = self.value_proj(source).masked_fill(mask[..., None], 0)
        values = values.reshape(batch, -1, self.heads, 256 // self.heads)
        sizes = reference.new_tensor([(w, h) for h, w in shapes])
        maps = values.split([h * w for h, w in shapes], dim=1)
        replay_sampling = self.checkpoint_sampling and self.training and torch.is_grad_enabled()
        result = None
        for level, ((h, w), feature) in enumerate(zip(shapes, maps)):
            feature = feature.permute(0, 2, 3, 1).reshape(batch * self.heads, -1, h, w)
            ref = reference[:, :, None, level, None, :]
            delta = offsets[:, :, :, level]
            points = ref + delta / sizes[level]
            grid = points.transpose(1, 2).reshape(batch * self.heads, queries, self.points, 2)
            weight = weights[:, :, :, level].transpose(1, 2).reshape(batch * self.heads, 1, queries, self.points)
            # Encoder queries cover every spatial position. During layer backward,
            # rebuild this level's large sampled tensor only when its gradient is needed.
            if replay_sampling:
                part = checkpoint(weighted_samples, feature, grid, weight,
                                  use_reentrant=False, preserve_rng_state=False)
            else:
                part = weighted_samples(feature, grid, weight)
            result = part if result is None else result + part
        result = result.reshape(batch, 256, queries).transpose(1, 2)
        return self.dropout(self.output_proj(result))


class FeedForward(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(256, hidden), nn.ReLU(), nn.Dropout(dropout)),
                                    nn.Linear(hidden, 256), nn.Dropout(dropout))

    def forward(self, x):
        return self.layers(x)


class EncoderLayer(nn.Module):
    def __init__(self, levels, hidden, dropout, *, checkpoint_sampling):
        super().__init__()
        self.self_attn = DeformableAttention(levels, dropout, checkpoint_sampling=checkpoint_sampling)
        self.ffn = FeedForward(hidden, dropout)
        self.norms = repeated(nn.LayerNorm(256), 2)

    def forward(self, x, position, mask, reference, shapes):
        x = self.norms[0](x + self.self_attn(x + position, x, mask, reference, shapes))
        return self.norms[1](x + self.ffn(x))


class Encoder(nn.Module):
    def __init__(self, levels, hidden, dropout, *, depth, checkpoint_sampling=True):
        super().__init__()
        self.checkpoint_layers = True
        self.layers = nn.ModuleList(
            EncoderLayer(levels, hidden, dropout, checkpoint_sampling=checkpoint_sampling)
            for _ in range(depth)
        )

    def forward(self, features, image_mask, level_embed, temperature, offset):
        sources, positions, masks, grids, ratios = [], [], [], [], []
        shapes = [tuple(feature.shape[-2:]) for feature in features]
        for level, (feat, (h, w)) in enumerate(zip(features, shapes)):
            mask = F.interpolate(image_mask[:, None].float(), size=(h, w), mode="nearest")[:, 0].bool()
            valid = ~mask
            y = valid.cumsum(1, dtype=torch.float32)
            x = valid.cumsum(2, dtype=torch.float32)
            xy = torch.stack(((x + offset) / (x[:, :, -1:] + 1e-6),
                              (y + offset) / (y[:, -1:, :] + 1e-6)), -1)
            positions.append(position_encoding(xy, temperature).flatten(1, 2) + level_embed[level])
            sources.append(feat.flatten(2).transpose(1, 2))
            masks.append(mask.flatten(1))
            valid_hw = torch.stack((valid[:, 0, :].sum(1), valid[:, :, 0].sum(1)), -1)
            ratios.append(valid_hw / valid_hw.new_tensor((w, h)))
            gy, gx = torch.meshgrid(torch.arange(h, device=feat.device), torch.arange(w, device=feat.device),
                                    indexing="ij")
            grids.append((torch.stack((gx, gy), -1).reshape(1, -1, 2) + 0.5) / valid_hw[:, None])
        memory, position = torch.cat(sources, 1), torch.cat(positions, 1)
        mask, ratio = torch.cat(masks, 1), torch.stack(ratios, 1)
        reference = torch.cat(grids, 1)[:, :, None] * ratio[:, None]
        for layer in self.layers:
            if self.training and self.checkpoint_layers:
                memory = checkpoint(layer, memory, position, mask, reference, shapes, use_reentrant=False)
            else:
                memory = layer(memory, position, mask, reference, shapes)
        return memory, mask, ratio, shapes, grids


class SelfAttention(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(256, 8, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, position):
        q = x + position
        return self.dropout(self.attn(q, q, x, need_weights=False)[0])


class DecoderLayer(nn.Module):
    def __init__(self, levels, hidden, dropout):
        super().__init__()
        self.self_attn = SelfAttention(dropout)
        self.cross_attn = DeformableAttention(levels, dropout)
        self.ffn = FeedForward(hidden, dropout)
        self.norms = repeated(nn.LayerNorm(256), 3)

    def forward(self, x, position, memory, mask, reference, shapes):
        x = self.norms[0](x + self.self_attn(x, position))
        x = self.norms[1](x + self.cross_attn(x + position, memory, mask, reference, shapes))
        return self.norms[2](x + self.ffn(x))


class BoxHead(nn.Module):
    def __init__(self, classes, count, shared):
        super().__init__()
        classifier = nn.Linear(256, classes)
        nn.init.xavier_uniform_(classifier.weight)
        nn.init.constant_(classifier.bias, math.log(0.01 / 0.99))
        regress = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))
        self.cls_branches = repeated(classifier, count, shared)
        self.reg_branches = repeated(regress, count, shared)

    def forward(self, index, features, reference):
        delta = self.reg_branches[index](features)
        logits = torch.logit(reference.float(), eps=1e-5)
        coords = torch.cat((delta[..., :2] + logits, delta[..., 2:]), -1)
        return self.cls_branches[index](features), coords.sigmoid()
