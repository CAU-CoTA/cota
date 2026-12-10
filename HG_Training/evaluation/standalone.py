"""Evaluate supplied test images without training augmentation or training state."""
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from datasets.coco import CocoDataset
from evaluation.evaluator import move_batch
from hgtraining.checkpoints import load_model
from hgtraining.snapshots import load_source
from losses.functional import heatmap_mse


def evaluate(settings):
    inputs = settings["inputs"]
    names = [Path(item["zip"]).stem for item in inputs]
    if not inputs:
        raise ValueError("At least one test ZIP is required")
    if len(names) != len(set(names)):
        raise ValueError("Test ZIP names must be unique")

    device = torch.device(settings["device"])
    model, state, package = load_model(settings["checkpoint"], device)
    contract = state["contract"]
    if contract.get("pipeline") not in ("modular-clean-1", "modular-hg-1"):
        raise ValueError("This evaluator requires a modular HG checkpoint")
    input_definition = contract["one_stage"] if contract["stage"] == "one_stage" else contract["clean"]
    metric_module = load_source(contract["evaluation"]["source"])
    del state

    output_root = Path(settings["output"])
    output_root.mkdir(parents=True, exist_ok=True)
    for item in inputs:
        zip_path = Path(item["zip"])
        print(f"Evaluating: {zip_path.name}", flush=True)
        dataset = CocoDataset(
            str(zip_path), item["annotations"], contract["dataset_name"],
            contract["target"], contract["io"], model_package=input_definition["package"],
        )
        loader = DataLoader(
            dataset, batch_size=settings["batch_size"],
            num_workers=settings["num_workers"], shuffle=False,
        )
        metrics = metric_module.create_metrics(contract["evaluation"]["config"])
        with torch.inference_mode():
            for raw_batch in loader:
                batch = move_batch(raw_batch, device)
                result = package.predict(model, batch["image"], batch["valid_mask"])
                error = heatmap_mse(result["heatmaps"], batch["target"], batch["valid_mask"])
                if not torch.isfinite(error):
                    raise FloatingPointError("Non-finite heatmap evaluation error")
                metrics.update(result, batch, error, {})

        values = metrics.compute()
        # The metric interface also aggregates a training-loss slot; test results
        # report the configured prediction metrics rather than that placeholder.
        values.pop("loss", None)
        output = output_root / f"{zip_path.stem}.json"
        output.write_text(json.dumps({
            "metrics": values,
            "samples": len(dataset),
            "dataset_identity": dataset.identity,
            "annotations": item["annotations"],
            "checkpoint": str(settings["checkpoint"]),
            "augmentation_applied": False,
        }, indent=2), encoding="utf-8")
        print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    evaluate(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
