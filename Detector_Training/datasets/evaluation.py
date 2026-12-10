"""COCO bounding-box evaluation in original page coordinates."""


def page_detections(sample, prediction):
    geometry = sample["page_geometry"]
    height, width = geometry["source_shape"]
    boxes = prediction["boxes"].detach().float().cpu()
    boxes = (boxes - boxes.new_tensor(geometry["offset"] * 2)) / boxes.new_tensor(geometry["scale"] * 2)
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    boxes[:, 2:] -= boxes[:, :2]
    return [dict(image_id=sample["image_id"], category_id=label, score=score, bbox=box)
            for box, label, score in zip(boxes.tolist(), prediction["labels"].tolist(),
                                          prediction["scores"].float().tolist())]


class CocoBoxes:
    metric_names = ("bbox_AP", "bbox_AP50", "bbox_AP75", "bbox_AP_small", "bbox_AP_medium",
                    "bbox_AP_large", "bbox_AR1", "bbox_AR10", "bbox_AR100", "bbox_AR_small",
                    "bbox_AR_medium", "bbox_AR_large")

    def __init__(self, dataset, metrics):
        self.coco = dataset.coco
        self.indices = {name: self.metric_names.index(name) for name in metrics}
        self.records = []
        self.unmapped_detections = 0

    def update(self, samples, predictions):
        for sample, prediction in zip(samples, predictions, strict=True):
            for record in page_detections(sample, prediction):
                if record["category_id"] in self.coco.cats:
                    self.records.append(record)
                else:
                    self.unmapped_detections += 1

    def compute(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        if self.records:
            detections = self.coco.loadRes(self.records)
        else:
            # loadRes indexes its first detection. Let COCOeval evaluate the empty set itself.
            detections = COCO()
            detections.dataset = dict(images=list(self.coco.imgs.values()), categories=list(self.coco.cats.values()),
                                      annotations=[])
            detections.createIndex()
        evaluator = COCOeval(self.coco, detections, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        self.details = dict(zip(self.metric_names, map(float, evaluator.stats), strict=True))
        self.details["detections"] = len(self.records)
        self.details["unmapped_detections"] = self.unmapped_detections
        for i, category_id in enumerate(evaluator.params.catIds):
            values = evaluator.eval["precision"][:, :, i, 0, -1]
            valid = values[values >= 0]
            name = self.coco.cats[category_id]['name']
            self.details[f"AP_{name}"] = float(valid.mean()) if valid.size else None
            if valid.size:
                print(f"{name} AP {valid.mean():.4f}")
        return {name: float(evaluator.stats[index]) for name, index in self.indices.items()}
