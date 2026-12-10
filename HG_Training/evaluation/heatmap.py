"""Metric definitions and aggregation are independent of Trainer."""
import torch
from losses.functional import heatmap_mse


class HeatmapMetrics:
    def __init__(self, config):
        self.selected = set(config["metrics"])
        known = {"heatmap_mse", "heatmap_nonzero_mse", "zero_baseline_mse", "channel_mse", "codebook_usage"}
        if self.selected - known:
            raise ValueError(f"Unknown metrics: {self.selected-known}")
        self.sums, self.samples, self.channels, self.counts = {}, 0, None, None
        self.nonzero = None

    @torch.no_grad()
    def update(self, result, batch, loss, auxiliary):
        prediction, target, valid = result["heatmaps"], batch["target"], batch["valid_mask"]
        n = target.shape[0]
        metrics = dict(auxiliary, loss=loss)
        if "heatmap_mse" in self.selected:
            metrics["heatmap_mse"] = heatmap_mse(prediction, target, valid)
        if "zero_baseline_mse" in self.selected:
            metrics["zero_baseline_mse"] = heatmap_mse(torch.zeros_like(target), target, valid)
        for key, value in metrics.items():
            self.sums[key] = self.sums.get(key, 0.0) + float(value.detach() if torch.is_tensor(value) else value) * n
        if "heatmap_nonzero_mse" in self.selected:
            weights = valid * (target > 0)
            totals = torch.stack((((prediction-target).square()*weights).sum(dtype=torch.float64),
                                  weights.sum(dtype=torch.float64)))
            self.nonzero = totals if self.nonzero is None else self.nonzero + totals
        if "channel_mse" in self.selected:
            values = (((prediction-target).square()*valid).sum((2,3)) / valid.sum((2,3)).clamp_min(1e-8)).sum(0)
            self.channels = values if self.channels is None else self.channels + values
        if "codebook_usage" in self.selected and "code_counts" in result:
            counts = result["code_counts"].detach()
            self.counts = counts.clone() if self.counts is None else self.counts + counts
        self.samples += n

    def compute(self):
        if not self.samples:
            raise ValueError("Empty evaluation epoch")
        output = {k: v / self.samples for k,v in self.sums.items()}
        if self.nonzero is not None:
            output["heatmap_nonzero_mse"] = float(self.nonzero[0]/self.nonzero[1]) if self.nonzero[1] > 0 else None
        if self.channels is not None:
            output.update({f"mse_channel_{i}":float(v)/self.samples for i,v in enumerate(self.channels)})
        if self.counts is not None:
            probs = self.counts/self.counts.sum().clamp_min(1)
            output.update(perplexity=float((-(probs*probs.clamp_min(1e-10).log()).sum()).exp()),
                          code_usage=float((self.counts>0).float().mean()))
        return output


def create_metrics(config):
    return HeatmapMetrics(config)
