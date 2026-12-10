"""Evaluate a trained detector on each supplied COCO test ZIP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from stage_zip import stage_zip
from training import checkpoints
from training.experiment import build
from training.results import write_json
from training.runner import batches, validate


def local_archive(path, cache):
    source = path.resolve(strict=True)
    if not cache:
        return source
    stat = source.stat()
    version = json.dumps([str(source), stat.st_size, stat.st_mtime_ns]).encode()
    directory = Path(cache).expanduser() / sha256(version).hexdigest()
    return stage_zip(source, directory / source.name)


def restore_model(state, paths):
    contract = state["contract"]
    identity = contract["identity"]
    model = build(identity["model"], len(identity["classes"]))
    extension = contract.get("extension")
    if extension:
        arguments = dict(state.get("extension_inputs", {}))
        for argument, name in extension.get("paths", {}).items():
            if argument not in arguments:
                if not paths.get(name):
                    raise ValueError(f"This checkpoint lacks the embedded {name}. Run pack_results.py on its result folder.")
                arguments[argument] = paths[name]
        model = build(extension, model, **arguments)
    model.load_state_dict(state["state_dict"], strict=True)
    return model


def evaluate(settings):
    inputs = settings["inputs"]
    names = [Path(item["zip"]).stem.casefold() for item in inputs]
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide at least one test ZIP and use distinct ZIP stems for the result filenames.")
    checkpoint = Path(settings["checkpoint"]).expanduser().resolve(strict=True)
    state = checkpoints.read(checkpoint)
    contract = state["contract"]
    device = torch.device(settings.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = restore_model(state, settings.get("paths", {})).to(device).eval()
    options = dict(state["training"])
    if settings.get("batch_size") is not None:
        options["val_batch_size"] = settings["batch_size"]
    epoch = state["epoch"]
    del state

    output = Path(settings.get("output", checkpoint.parent / "evaluation"))
    output.mkdir(parents=True, exist_ok=True)
    for item in inputs:
        source = Path(item["zip"]).expanduser()
        annotations = item.get("annotations", "COCO/test.json")
        print(f"Evaluating {source.name}", flush=True)
        test = {"path": str(local_archive(source, settings.get("local_cache"))), "annotations": annotations}
        data = dict(contract["data"], builder="datasets.publaynet_zip:configure_data",
                    classes=contract["identity"]["classes"], test=test)
        experiment = dict(_file=str(checkpoint), data=data, input=contract["input"], target=contract["target"])
        loader = batches(experiment, options, "test", settings["num_workers"], model)
        report = {}
        validate(model, loader, device, options["amp"], contract["evaluation"], report=report)
        destination = output / f"{source.stem}.json"
        write_json(destination, {"metrics": report, "samples": len(loader.dataset), "zip": str(source),
                                 "annotations": annotations, "checkpoint": str(checkpoint), "epoch": epoch,
                                 "augmentation_applied": False})
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, type=Path)
    evaluate(json.loads(parser.parse_args().settings.read_text(encoding="utf-8")))
