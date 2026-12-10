"""Set prediction loss for Deformable DETR decoder outputs."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_convert, generalized_box_iou, sigmoid_focal_loss

from detectors.set_prediction import targets_for


@torch.no_grad()
def match(logits, boxes, targets, costs, alpha, gamma):
    from scipy.optimize import linear_sum_assignment

    indices = []
    for scores, predicted, (labels, truth) in zip(logits, boxes, targets):
        probability = scores.sigmoid()
        negative = -(1 - alpha) * probability.pow(gamma) * (1 - probability + 1e-8).log()
        positive = -alpha * (1 - probability).pow(gamma) * (probability + 1e-8).log()
        cost = costs["classification"] * (positive - negative)[:, labels] + costs["l1"] * torch.cdist(predicted, truth, p=1)
        cost -= costs["giou"] * generalized_box_iou(box_convert(predicted, "cxcywh", "xyxy"), box_convert(truth, "cxcywh", "xyxy"))
        rows, columns = linear_sum_assignment(cost.cpu().numpy())
        indices.append((torch.as_tensor(rows, device=boxes.device), torch.as_tensor(columns, device=boxes.device)))
    return indices


class SetLoss(nn.Module):
    def __init__(self, weights, matching_costs, focal_alpha, focal_gamma):
        super().__init__()
        self.weights = weights
        self.matching_costs = matching_costs
        self.alpha = focal_alpha
        self.gamma = focal_gamma

    def layer_loss(self, output, targets):
        logits, boxes = (x.float() for x in output)
        indices = match(logits, boxes, targets, self.matching_costs, self.alpha, self.gamma)
        classes = torch.zeros_like(logits)
        predicted, truth = [], []
        for i, ((labels, target_boxes), (rows, columns)) in enumerate(zip(targets, indices, strict=True)):
            classes[i, rows, labels[columns]] = 1
            predicted.append(boxes[i, rows])
            truth.append(target_boxes[columns])
        predicted, truth = torch.cat(predicted), torch.cat(truth)
        denominator = max(len(truth), 1)
        focal = sigmoid_focal_loss(logits, classes, alpha=self.alpha, gamma=self.gamma, reduction="sum")
        l1 = F.l1_loss(predicted, truth, reduction="sum")
        # GIoU for corresponding pairs in linear memory.
        a, b = box_convert(predicted, "cxcywh", "xyxy"), box_convert(truth, "cxcywh", "xyxy")
        intersect = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(1)
        union = predicted[:, 2:].prod(1) + truth[:, 2:].prod(1) - intersect
        enclosing = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).prod(1)
        giou = intersect / union.clamp_min(1e-7) - (enclosing - union) / enclosing.clamp_min(1e-7)
        return (self.weights["classification"] * focal + self.weights["l1"] * l1
                + self.weights["giou"] * (1 - giou).sum()) / denominator


class DecoderLoss(SetLoss):
    def forward(self, outputs, samples):
        targets = targets_for(samples)
        return sum(self.layer_loss(output, targets) for output in outputs)
