"""Resolve a selected experiment folder into immutable, portable definitions."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from hgtraining.snapshots import snapshot, package_snapshot, load_source, load_package, compose_package


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_experiment(directory, parent=None):
    root = Path(directory).resolve()
    manifest = read_json(root/"experiment.json")
    def path(name):
        return (root/name).resolve()
    model = manifest["model"]
    package = package_snapshot(path(model["package"]))
    values = read_json(path(model["config"]))
    stage = manifest.get("stage", "clean")
    clean_definition = None
    if stage == "degraded":
        from hgtraining.checkpoints import portable_clean_definition
        if parent is None or parent["contract"]["stage"] != "clean":
            raise ValueError("New degraded training requires a completed clean checkpoint")
        clean_definition = portable_clean_definition(parent)
        package = compose_package(package, clean_definition["package"])
        module = load_package(package)
        model_settings = {"clean": clean_definition["settings"], "recovery": module.resolve_configuration(values)}
        io = deepcopy(parent["contract"]["io"])
        target_definition = deepcopy(parent["contract"]["target"])
    elif stage in ("clean", "one_stage"):
        if stage == "one_stage" and parent is not None:
            raise ValueError("one_stage starts without a clean checkpoint or teacher; use resume for an existing one_stage run")
        module = load_package(package)
        model_settings = module.resolve_configuration(values)
        io = module.resolve_io(model_settings, read_json(path(manifest["preprocessing"])))
        target = manifest["target"]
        target_source = snapshot(path(target["source"]))
        target_module = load_source(target_source)
        target_config = asdict(target_module.HeatmapConfig(**read_json(path(target["config"]))))
        target_definition = {"source": target_source, "config": target_config}
    else:
        raise ValueError("Experiment stage must be clean, degraded or one_stage")
    if len(io["mean"]) != io["input_channels"] or len(io["std"]) != io["input_channels"]:
        raise ValueError("Normalization channel count differs")
    for key in ("target_resize", "target_reduce"):
        if io[key] not in ("area", "bilinear", "nearest", "nearest-exact"):
            raise ValueError(f"Unsupported heatmap interpolation: {key}={io[key]}")
    if len(target_definition["config"]["channel_names"]) != io["heatmap_channels"]:
        raise ValueError("Model and GT channel counts differ")
    loss = manifest["loss"]
    loss_package = package_snapshot(path(loss["package"]))
    loss_config = read_json(path(loss["config"]))
    # Resolve and validate criterion parameters before any model/optimizer allocation.
    criterion = load_package(loss_package).create_criterion(loss_config)
    del criterion
    evaluation = read_json(path(manifest["evaluation"]["config"]))
    if evaluation["mode"] not in ("min", "max"):
        raise ValueError("Evaluation mode must be min or max")
    contract = {"name": root.name, "stage": stage, "pipeline": "modular-hg-1",
            "io": io, "target": target_definition,
            "criterion": {"package": loss_package, "config": loss_config},
            "evaluation": {"source": snapshot(path(manifest["evaluation"]["source"])), "config": evaluation},
            "strategy": snapshot(path(manifest["strategy"]))}
    if stage in ("clean", "one_stage"):
        contract[stage] = {"package": package, "settings": model_settings}
    else:
        contract["clean"] = clean_definition
        contract["degraded"] = {"package": package, "settings": model_settings}
    if stage in ("degraded", "one_stage"):
        augmentation = read_json(path(manifest["augmentation"]))
        source = snapshot(path(augmentation["source"]))
        config = asdict(load_source(source).AugmentConfig(**augmentation.get("parameters", {})))
        for name in augmentation.get("resources", []):
            if name not in config:
                raise ValueError(f"Unknown augmentation resource {name}")
            del config[name]
        val_seed = augmentation.get("val_seed", 0)
        if type(val_seed) is not int or val_seed < 0:
            raise ValueError("val_seed must be a nonnegative integer")
        contract["augmentation"] = {"source": source, "config": config,
            "resources": augmentation.get("resources", []), "val_seed": val_seed}
        if "dataset_cache" in augmentation:
            contract["augmentation"]["dataset_cache"] = augmentation["dataset_cache"]
    return contract
