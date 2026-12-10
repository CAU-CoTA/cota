"""Embed the HG definition into fusion checkpoints that still point to a separate HG file.

The originals are kept in original_checkpoints/ inside the result folder.
"""
import argparse
import filecmp
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from fusion.hg_checkpoint import inference_definition
from training import checkpoints


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_generator(state, weights):
    prefix = "hg.generator."
    tensors = {key[len(prefix):]: value for key, value in state["state_dict"].items() if key.startswith(prefix)}
    if not tensors or tensors.keys() != weights.keys():
        raise ValueError("HG parameter names differ from the frozen generator in this detector")
    for name, tensor in tensors.items():
        if tensor.dtype != weights[name].dtype or not torch.equal(tensor, weights[name]):
            raise ValueError(f"HG checkpoint differs from the frozen generator at {name}")


def locate_hg(directory, config, state, settings, override):
    if override is not None:
        return override.resolve(strict=True)
    key = config["extension"]["paths"]["checkpoint"]
    recorded = state["contract"].get("extension_parameters", {}).get("checkpoint")
    candidates = [recorded, state.get("run_settings", {}).get("paths", {}).get(key)]
    candidates.extend(item.get("paths", {}).get(key) for item in settings)
    for value in candidates:
        if isinstance(value, str) and value:
            candidate = directory / value
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError("Pass --hg-checkpoint with the current location of the original HG file.")


def replace_checkpoint(path, state, stamp):
    backup = path.parent / "original_checkpoints" / path.name
    backup.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=backup.parent) as temp:
        staged = Path(temp) / "packed.pt"
        checkpoints.save(staged, state)
        current = path.stat()
        if (current.st_ino, current.st_size, current.st_mtime_ns) != stamp:
            raise RuntimeError(f"Checkpoint changed during conversion: {path}")
        if backup.exists():
            if not filecmp.cmp(path, backup, shallow=False):
                raise FileExistsError(f"An earlier, different original already exists at {backup}")
        else:
            try:
                os.link(path, backup)
            except OSError:
                copy = Path(temp) / "original.pt"
                shutil.copy2(path, copy)
                os.replace(copy, backup)
        os.replace(staged, path)


def pack(directory, hg_checkpoint=None):
    directory = directory.resolve(strict=True)
    config = read_json(directory / "config.json")
    config["model"] = checkpoints.canonical_model(config["model"])
    extension = config.get("extension") or {}
    if extension.get("parameters", {}).get("heatmap_loader") != "fusion.hg_checkpoint:load":
        raise ValueError("Expected a fusion result folder using the HG training checkpoint loader")
    settings = [read_json(directory / name) for name in ("resume_settings.json", "settings.json")
                if (directory / name).is_file()]
    paths = sorted(directory.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No .pt checkpoints in {directory}")
    cached_path = definition = weights = None
    for path in paths:
        stat = path.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        state = checkpoints.read(path)
        contract = state["contract"]
        saved_model = contract["identity"]["model"]
        if (contract["stage"] != config["stage"]
                or any(saved_model[key] != config["model"][key] for key in ("id", "builder"))
                or contract["identity"]["classes"] != config["data"]["classes"]
                or (contract.get("extension") or {}).get("builder") != extension.get("builder")):
            raise ValueError(f"{path.name} does not match this result folder's config.json")
        embedded = state.get("extension_inputs", {}).get("checkpoint", {})
        if embedded.get("format") == "fusion-hg-1":
            print(f"Already packed: {path.name}", flush=True)
            del state
            continue
        source = locate_hg(directory, config, state, settings, hg_checkpoint)
        if source != cached_path:
            original = torch.load(source, map_location="cpu", weights_only=False)
            definition, weights = inference_definition(original), original["model"]
            del original
            cached_path = source
        verify_generator(state, weights)
        state["format"] = checkpoints.FORMAT
        state["extension_inputs"] = {"checkpoint": definition}
        replace_checkpoint(path, state, stamp)
        del state
        print(f"Packed: {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Fusion result folder holding the .pt files")
    parser.add_argument("--hg-checkpoint", type=Path, help="HG training checkpoint, if it moved since training")
    args = parser.parse_args()
    pack(args.results, args.hg_checkpoint)
