"""End-to-end optimization with no clean checkpoint or teacher, plus clean-page consistency.

Training: the given (possibly augmented) page and its clean page go through the model in one forward,
so normalization-free layers and the VQ policy see one step per batch. The criterion receives the given-page
result as usual plus `clean_heatmaps`. Validation/test: only the given page, exactly like one_stage.
"""
import torch
from training.strategy import SingleOptimizerStrategy


class ConsistencyStrategy(SingleOptimizerStrategy):
    def forward(self, batch):
        if not self.model.training:
            return self.model(batch["image"])
        count = batch["image"].shape[0]
        result = self.model(torch.cat((batch["image"], batch["clean_image"])))
        heatmaps = result["heatmaps"]
        result["heatmaps"], result["clean_heatmaps"] = heatmaps[:count], heatmaps[count:]
        return result


def create_strategy(model, criterion, settings, context=None):
    return ConsistencyStrategy(model, criterion, settings)
