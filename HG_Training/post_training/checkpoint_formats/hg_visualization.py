"""Heatmap visualization of a few test pages per ZIP for self-contained HG checkpoints.

Restoration matches hg_mse.py: the checkpoint's saved runtime, model package, preprocessing and GT definition.
Test images are used as supplied, without augmentation. For each ZIP the first `num_images` pages are saved to
`output/ZIP이름_visualization/` as one PNG per page: input | GT and PRED for each channel, with the page MSE
(valid area, channel mean; same formula as hg_mse.py) in the input header.
"""
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile

PANEL = 256
HEADER = 20


def evaluate(settings, context):
    inputs = settings["inputs"]
    names = [Path(item["zip"]).stem for item in inputs]
    if not inputs or len(names) != len(set(names)):
        raise ValueError("Provide test ZIPs with unique filenames")
    if int(settings.get("num_images", 10)) < 1:
        raise ValueError("num_images must be at least 1")

    from post_training.checkpoint_formats.hg_runtime import evaluation_runtime
    from post_training.checkpoint_formats.evaluation_zips import local_settings
    runtime = evaluation_runtime(settings["checkpoint"])

    with tempfile.TemporaryDirectory(prefix="hg_visualization_") as folder:
        root = Path(folder)
        package_root = root if any("/" in name for name in runtime) else root / "hgtraining"
        package_root.mkdir(parents=True, exist_ok=True)
        for name, source in runtime.items():
            destination = (package_root / name).resolve()
            if not destination.is_relative_to(package_root.resolve()) or not name.endswith(".py"):
                raise ValueError("Unsafe saved runtime filename")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(source, encoding="utf-8")
        script = root / "_visualization.py"
        script.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run([
            sys.executable, "-u", str(script), str(local_settings(settings, root)),
        ], env=dict(os.environ, PYTHONPATH=str(root), PYTHONUNBUFFERED="1"), check=True)


def _panel(image, title, resample):
    from PIL import Image, ImageDraw
    panel = Image.new("RGB", (PANEL, PANEL + HEADER), "white")
    panel.paste(image.convert("RGB").resize((PANEL, PANEL), resample), (0, HEADER))
    ImageDraw.Draw(panel).text((3, 3), title, fill="black")
    return panel


def _heatmap(field):
    import numpy as np
    from PIL import Image
    return Image.fromarray(np.rint(np.clip(field.numpy(), 0, 1) * 255).astype(np.uint8))


def _visualize(settings):
    import torch
    from PIL import Image
    from datasets.coco import CocoDataset
    from hgtraining.checkpoints import load_model
    from hgtraining.snapshots import load_package

    count = int(settings.get("num_images", 10))
    device = torch.device(settings["device"])
    model, state, package = load_model(settings["checkpoint"], device)
    contract = state["contract"]
    model_package = contract[contract["stage"]]["package"]
    del state
    prepare = load_package(model_package).prepare_image

    output_root = Path(settings["output"])
    for item in settings["inputs"]:
        zip_path = Path(item["zip"])
        print(f"Visualizing: {zip_path.name}", flush=True)
        dataset = CocoDataset(
            str(zip_path), item["annotations"], contract["dataset_name"],
            contract["target"], contract["io"], model_package=model_package,
        )
        folder = output_root / f"{zip_path.stem}_visualization"
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(min(count, len(dataset))):
            tensor, canvas, geometry = prepare(dataset.original(index), contract["io"])
            target, valid = dataset.target_at(index, geometry)
            target, valid = torch.as_tensor(target).float(), torch.as_tensor(valid).float()
            with torch.inference_mode():
                prediction = package.predict(model, tensor.unsqueeze(0).to(device),
                                             valid.unsqueeze(0).to(device))["heatmaps"][0].float().cpu()
            if prediction.shape != target.shape or valid.shape != (1, *target.shape[-2:]):
                raise ValueError("Prediction/GT/mask shapes differ")
            mse = (((prediction - target).square() * valid).sum()
                   / (valid.sum() * target.shape[0]).clamp_min(1e-8)).item()

            panels = [_panel(canvas, f"INPUT  MSE {mse:.5f}", Image.Resampling.BILINEAR)]
            for channel, name in enumerate(dataset.channel_names):
                panels.append(_panel(_heatmap(target[channel]), f"GT {name}", Image.Resampling.NEAREST))
                panels.append(_panel(_heatmap(prediction[channel]), f"PRED {name}", Image.Resampling.NEAREST))
            sheet = Image.new("RGB", (PANEL * len(panels), PANEL + HEADER), "white")
            for position, panel in enumerate(panels):
                sheet.paste(panel, (position * PANEL, 0))
            page = PurePosixPath(str(dataset.images[index]).replace("\\", "/")).stem
            sheet.save(folder / f"{index:02d}_{page}.png")
        print(f"Saved: {folder}", flush=True)


if __name__ == "__main__":
    _visualize(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
