"""Direct MSE test evaluation for self-contained HG checkpoints."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def evaluate(settings, context):
    inputs = settings["inputs"]
    names = [Path(item["zip"]).stem for item in inputs]
    if not inputs or len(names) != len(set(names)):
        raise ValueError("Provide test ZIPs with unique filenames")

    from post_training.checkpoint_formats.hg_runtime import evaluation_runtime
    from post_training.checkpoint_formats.evaluation_zips import local_settings
    runtime = evaluation_runtime(settings["checkpoint"])

    with tempfile.TemporaryDirectory(prefix="hg_mse_") as folder:
        root = Path(folder)
        package_root = root if any("/" in name for name in runtime) else root / "hgtraining"
        package_root.mkdir(parents=True, exist_ok=True)
        for name, source in runtime.items():
            destination = (package_root / name).resolve()
            if not destination.is_relative_to(package_root.resolve()) or not name.endswith(".py"):
                raise ValueError("Unsafe saved runtime filename")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(source, encoding="utf-8")
        script = root / "_mse_evaluation.py"
        script.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run([
            sys.executable, "-u", str(script), str(local_settings(settings, root)),
        ], env=dict(os.environ, PYTHONPATH=str(root), PYTHONUNBUFFERED="1"), check=True)


def _evaluate_mse(settings):
    import torch
    from torch.utils.data import DataLoader
    from datasets.coco import CocoDataset
    from hgtraining.checkpoints import load_model

    device = torch.device(settings["device"])
    model, state, package = load_model(settings["checkpoint"], device)
    contract = state["contract"]
    model_package = contract[contract["stage"]]["package"]
    del state

    output_root = Path(settings["output"])
    output_root.mkdir(parents=True, exist_ok=True)
    for item in settings["inputs"]:
        zip_path = Path(item["zip"])
        print(f"Evaluating: {zip_path.name}", flush=True)
        dataset = CocoDataset(
            str(zip_path), item["annotations"], contract["dataset_name"],
            contract["target"], contract["io"], model_package=model_package,
        )
        loader = DataLoader(
            dataset, batch_size=settings["batch_size"],
            num_workers=settings["num_workers"], shuffle=False,
        )
        total_mse, samples = 0.0, 0
        with torch.inference_mode():
            for batch in loader:
                image = batch["image"].to(device)
                target = batch["target"].to(device)
                valid = batch["valid_mask"].to(device)
                prediction = package.predict(model, image, valid)["heatmaps"]
                if prediction.shape != target.shape or valid.shape != (target.shape[0], 1, *target.shape[-2:]):
                    raise ValueError("Prediction/GT/mask shapes differ")

                numerator = ((prediction - target).square() * valid).sum((1, 2, 3))
                denominator = valid.sum((1, 2, 3)) * target.shape[1]
                sample_mse = numerator / denominator.clamp_min(1e-8)
                if not torch.isfinite(sample_mse).all():
                    raise FloatingPointError("Non-finite MSE")
                total_mse += sample_mse.double().sum().item()
                samples += target.shape[0]

        if not samples:
            raise ValueError(f"Empty test dataset: {zip_path}")
        output = output_root / f"{zip_path.stem}.json"
        output.write_text(json.dumps({
            "metrics": {"heatmap_mse": total_mse / samples},
            "samples": samples,
            "dataset_identity": dataset.identity,
            "annotations": item["annotations"],
            "checkpoint": str(settings["checkpoint"]),
            "augmentation_applied": False,
        }, indent=2), encoding="utf-8")
        print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    _evaluate_mse(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
