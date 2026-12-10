"""Resolve an experiment and only the implementation it selects."""
import importlib
import json
from pathlib import Path


def component_config(experiment_dir, reference):
    config_path = (experiment_dir / reference).resolve()
    if config_path.parent != experiment_dir:
        raise ValueError(f"Keep the component JSON in its own experiment directory: {reference}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def check_augmentation(experiment_dir, config):
    source = (experiment_dir / config["source"]).resolve()
    implementations = Path(__file__).resolve().parents[1] / "augment_config"
    if not source.is_relative_to(implementations) or source.suffix != ".py":
        raise ValueError("augmentation.source must select a Python file inside Detector_Training/augment_config")
    if not source.is_file():
        raise FileNotFoundError(source)


def read_experiment(path):
    path = Path(path).resolve()
    experiment = json.loads(path.read_text(encoding="utf-8"))
    for key, reference in experiment.items():
        if key != "stage" and isinstance(reference, str) and reference.endswith(".json"):
            experiment[key] = component_config(path.parent, reference)
    experiment["_file"] = str(path)
    classes = experiment["data"]["classes"]
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("data.classes must contain distinct class names")
    if experiment.get("augmentation"):
        check_augmentation(path.parent, experiment["augmentation"])
    evaluation = experiment["evaluation"]
    if evaluation["mode"] not in ("min", "max") or not evaluation["monitor"]:
        raise ValueError("evaluation must select a monitor and min or max mode")
    return experiment


def read_run(path):
    path = Path(path).resolve()
    settings = json.loads(path.read_text(encoding="utf-8"))
    experiment = read_experiment(path.parent / settings["experiment_config"])
    return experiment, settings


def resolve_path(experiment, path):
    return str((Path(experiment["_file"]).parent / path).resolve())


def entry_point(reference):
    module, name = reference.split(":")
    return getattr(importlib.import_module(module), name)


def build(spec, *args, **kwargs):
    return entry_point(spec["builder"])(*args, **spec.get("parameters", {}), **kwargs)
