"""Build clipped xyxy detection targets in the selected input coordinates."""
import torch


def boxes_and_labels(annotations, geometry):
    height, width = geometry["source_shape"]
    boxes, labels = [], []
    for ann in annotations:
        if ann["iscrowd"] or ann.get("ignore") or ann["area"] <= 0:
            continue
        x, y, w, h = ann["bbox"]
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, width), min(y + h, height)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
            labels.append(ann["category_id"])
    boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    boxes = boxes * boxes.new_tensor(geometry["scale"] * 2) + boxes.new_tensor(geometry["offset"] * 2)
    return dict(boxes=boxes, labels=torch.tensor(labels, dtype=torch.long))
