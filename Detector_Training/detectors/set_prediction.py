"""Target and prediction coordinates for set detectors."""
from torchvision.ops import box_convert


def targets_for(samples):
    targets = []
    for sample in samples:
        h, w = sample["image"].shape[-2:]
        boxes = sample["boxes"]
        normalized = box_convert(boxes, "xyxy", "cxcywh") / boxes.new_tensor((w, h, w, h))
        targets.append((sample["labels"] - 1, normalized))
    return targets


def predictions(output, samples, limit):
    logits, boxes = output
    probabilities = logits.float().sigmoid().flatten(1)
    scores, indices = probabilities.topk(min(limit, probabilities.shape[1]))
    nclasses = logits.shape[-1]
    results = []
    for i, sample in enumerate(samples):
        h, w = sample["image"].shape[-2:]
        xyxy = box_convert(boxes[i, indices[i] // nclasses].float(), "cxcywh", "xyxy")
        results.append(dict(boxes=xyxy * xyxy.new_tensor((w, h, w, h)),
                            labels=indices[i] % nclasses + 1, scores=scores[i]))
    return results
