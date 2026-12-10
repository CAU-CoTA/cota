"""Convert completed legacy result folders without modifying their contents.

Legacy checkpoints are trusted Python/pickle inputs. Converted models are inference/
initialization artifacts; original training state and every original file stay in legacy/.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import shutil
import tempfile

import torch
from hgtraining import checkpoints
from hgtraining.data import canonical, prepare_image
from hgtraining.snapshots import load_source, runtime_bundle, snapshot


def archive_source(state, key, result, filename, override):
    if override:
        return snapshot(override)
    saved = state.get(key)
    if saved and saved.get("source"):
        # Also verifies the saved digest before executing.
        load_source(saved)
        return deepcopy(saved)
    path = result / filename
    if path.is_file():
        return snapshot(path)
    raise ValueError(f"Missing archived {key} source; supply --{key.replace('_', '-')}-source")


def append_source(saved, extra):
    import hashlib
    source = saved["source"] + "\n\n" + extra
    return {"filename": saved["filename"], "source": source,
            "sha256": hashlib.sha256(source.encode()).hexdigest()}


CLEAN_ADAPTER = '''
def build_model(config, training):
    return HeatmapGenerator(ModelConfig(**config))

def predict(model, image, valid):
    return model(image)
'''

RECOVERY_ADAPTER = '''
def build_model(generator, config, training):
    import inspect
    parameters = list(inspect.signature(OcclusionHeatmapGenerator.__init__).parameters)
    if parameters[1] == "generator":
        return OcclusionHeatmapGenerator(generator, DegradedConfig(**config))
    return OcclusionHeatmapGenerator(ModelConfig(**generator.config_dict()), DegradedConfig(**config))

def predict(model, image, valid):
    return model(image, valid)
'''


def io_spec(state):
    p, c = state["preprocessing"], state["model_config"]
    if p.get("normalization") != "imagenet" or p.get("padding") != "center_white":
        raise ValueError("Unknown legacy preprocessing; an explicit converter is needed")
    return {"canvas_size": p["canvas_size"], "input_size": c["input_size"],
            "output_size": c["output_size"], "input_channels": 3,
            "heatmap_channels": c["heatmap_channels"], "padding_value": [255, 255, 255],
            "image_mode": "RGB", "pixel_scale": 255.0, "padding_anchor": [0.5, 0.5],
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
            "image_resample": "bilinear", "target_resize": "bilinear", "target_antialias": True,
            "target_reduce": "area", "prediction_range": [0.0, 1.0]}


def convert_checkpoint(raw, result, options):
    if raw.get("format") == checkpoints.FORMAT:
        raise ValueError("Input is already in the new format")
    # Keep the original tensors/metadata untouched; accept the old naming migration.
    state = dict(raw)
    for old, new in (("orformer_config", "degraded_config"), ("messenger_config", "degraded_config"),
                     ("messenger_architecture", "degraded_architecture")):
        if old in state and new not in state:
            state[new] = state[old]
    stage = state.get("stage", "clean")
    if stage not in ("clean", "degraded"):
        raise ValueError(f"Unknown stage {stage}")
    clean_source = archive_source(state, "architecture", result, "architecture.py", options.architecture_source)
    old_clean = load_source(clean_source)
    old_config = old_clean.ModelConfig(**state["model_config"])
    original_clean = old_clean.HeatmapGenerator(old_config)
    if stage == "clean":
        original = original_clean
        recovery_source = None
    else:
        if "degraded_architecture" in state or (result / "degraded_architecture.py").is_file() or options.degraded_architecture_source:
            recovery_source = archive_source(state, "degraded_architecture", result,
                                              "degraded_architecture.py", options.degraded_architecture_source)
        elif hasattr(old_clean, "OcclusionHeatmapGenerator"):
            recovery_source = clean_source
        else:
            raise ValueError("Missing recovery implementation; supply --degraded-architecture-source")
        recovery = load_source(recovery_source)
        parameters = list(inspect.signature(recovery.OcclusionHeatmapGenerator.__init__).parameters)
        first = original_clean if parameters[1] == "generator" else old_config
        original = recovery.OcclusionHeatmapGenerator(first, recovery.DegradedConfig(**state["degraded_config"]))
    original.load_state_dict(state["model"], strict=True)
    original.eval()
    target_old = state["target_config"]
    target_source = archive_source({"heatmap_config": target_old.get("heatmap_config")}, "heatmap_config", result,
                                   "heatmap_config.py", options.heatmap_config_source)
    target_module = load_source(target_source)
    target_config = asdict(target_module.HeatmapConfig())
    if hasattr(target_module, "METHOD_NAME"):
        expected_name = target_module.METHOD_NAME
        if target_old.get("method") not in (None, expected_name):
            raise ValueError("Target source does not match recorded legacy GT method")
    target_config["sigma_original_px"] = target_old["sigma_original_px"]
    if "blur_truncate" in target_old and "m2_blur_truncate" in target_config:
        target_config["m2_blur_truncate"] = target_old["blur_truncate"]
    target_config.setdefault("channel_names", target_old.get("channel_names", ["text", "visual"]))
    dataset_name = state.get("args", {}).get("dataset", "publaynet")
    target_config.setdefault("groups", {dataset_name: target_old["groups"]} if target_old.get("groups") else {})
    # Legacy GT configs may not accept channel_names/groups: adapt without changing their generator.
    original_target_config = deepcopy(target_config)
    original_fields = set(inspect.signature(target_module.HeatmapConfig).parameters)
    extras = {k: target_config[k] for k in target_config if k not in original_fields}
    if extras:
        target_source = append_source(target_source, '''
_LegacyHeatmapConfig = HeatmapConfig
def HeatmapConfig(**values):
    from types import SimpleNamespace
    return SimpleNamespace(**values)
''')
    contract = {"stage": stage, "training": {}, "dataset_name": state.get("args", {}).get("dataset", "publaynet"),
                "clean": {"source": append_source(clean_source, CLEAN_ADAPTER), "config": state["model_config"]},
                "target": {"source": target_source, "config": original_target_config}, "io": io_spec(state)}
    if stage == "degraded":
        contract["degraded"] = {"source": append_source(recovery_source, RECOVERY_ADAPTER),
                                "config": state["degraded_config"]}
    converted = {"format": checkpoints.FORMAT, "contract": contract, "runtime": runtime_bundle(),
                 "model": state["model"], "epoch": state.get("epoch"), "best_val_mse": state.get("best_val_mse"),
                 "resumable": False, "conversion": {"completed_legacy_run": True, "original_stage": stage},
                 "legacy_training_state": {key: value for key, value in raw.items() if key != "model"}}
    rebuilt, module = checkpoints.build_model(contract)
    rebuilt.load_state_dict(converted["model"], strict=True)
    rebuilt.eval()
    # Deterministic nonzero input exercises the recovery branches without touching RNG.
    c = state["model_config"]
    image = torch.linspace(-1, 1, 3 * c["input_size"] ** 2).reshape(1, 3, c["input_size"], c["input_size"])
    valid = torch.ones(1, 1, c["output_size"], c["output_size"])
    with torch.inference_mode():
        before = original(image) if stage == "clean" else original(image, valid)
        after = module.predict(rebuilt, image, valid)
    checked = []
    for key, value in before.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, after[key], rtol=0, atol=0)
            checked.append(key)
    converted["conversion"]["verified_tensor_outputs"] = checked
    converted["conversion"]["max_absolute_error"] = 0.0
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Completed legacy result directory")
    parser.add_argument("--output", required=True, help="New, nonexistent result directory")
    parser.add_argument("--architecture-source", help="Required if clean source was not archived")
    parser.add_argument("--degraded-architecture-source")
    parser.add_argument("--heatmap-config-source")
    args = parser.parse_args()
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Output must be a new directory outside the source result directory")
    paths = sorted(source.rglob("*.pt"))
    if not paths:
        raise ValueError("No .pt checkpoints in source results")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hg_convert_", dir=output.parent) as folder:
        staged = Path(folder) / "result"
        shutil.copytree(source, staged / "legacy")
        report = {"source": str(source), "checkpoints": []}
        for path in paths:
            raw = torch.load(path, map_location="cpu", weights_only=False)
            converted = convert_checkpoint(raw, source, args)
            relative = path.relative_to(source)
            destination = staged / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            checkpoints.atomic_save(converted, destination)
            report["checkpoints"].append({"file": relative.as_posix(), **converted["conversion"]})
            print(f"Converted and verified {relative}", flush=True)
        for path in source.iterdir():
            if path.is_file() and path.suffix != ".pt" and path.name not in ("config.json", "execution.json"):
                shutil.copy2(path, staged / path.name)
        sample = checkpoints.read(staged / paths[0].relative_to(source))
        (staged / "config.json").write_text(json.dumps(sample["contract"], indent=2, ensure_ascii=False), encoding="utf-8")
        (staged / "conversion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        staged.replace(output)
    print(f"Converted completed results: {output}")


if __name__ == "__main__":
    main()
