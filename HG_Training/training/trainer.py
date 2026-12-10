"""Common clean/degraded trainer; model-specific computations belong to components."""
from copy import deepcopy
from importlib import import_module
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.build import build_dataset, resource_identity
from evaluation.evaluator import run_epoch
from hgtraining import checkpoints
from hgtraining.data import canonical, size_pair
from .runtime import environment_info, protect_new
from hgtraining.metrics_csv import write_epoch_metrics, reconcile_epoch_metrics
from hgtraining.run_lock import training_run_lock
from hgtraining.snapshots import load_package, load_source, runtime_bundle
from .experiment import resolve_experiment


def validate_training(settings):
    required = {"batch_size", "seed", "optimizer", "scheduler", "scheduler_interval", "grad_clip_norm"}
    if set(settings) != required:
        raise ValueError(f"Common training settings require exactly {sorted(required)}; model/loss settings belong to the experiment")
    if type(settings["batch_size"]) is not int or settings["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("seed must be in [0,2**32)")
    if not math.isfinite(settings["grad_clip_norm"]) or settings["grad_clip_norm"] < 0:
        raise ValueError("Invalid grad_clip_norm")
    if settings["scheduler_interval"] not in ("epoch", "batch"):
        raise ValueError("scheduler_interval must be epoch or batch")


def validate_model_io(model, package, io, device):
    rng, previous = checkpoints.capture_rng(device), model.training
    model.eval()
    try:
        h, w = size_pair(io["input_size"])
        oh, ow = size_pair(io["output_size"])
        image = torch.zeros(1, io["input_channels"], h, w, device=device)
        valid = torch.ones(1, 1, oh, ow, device=device)
        with torch.inference_mode():
            maps = package.predict(model, image, valid)["heatmaps"]
        expected = (1, io["heatmap_channels"], oh, ow)
        low, high = io["prediction_range"]
        if tuple(maps.shape) != expected or not torch.isfinite(maps).all() or (maps<low).any() or (maps>high).any():
            raise ValueError(f"Model output violates preprocessing/output contract {expected}")
    finally:
        model.train(previous)
        checkpoints.restore_rng(rng, device)


def prepare_data(settings, contract):
    datasets = {}
    for split in ("train", "val"):
        item = settings["data"][split]
        datasets[split] = build_dataset(contract, item["path"], item["annotations"], training=split=="train", split=split,
            resources=settings.get("resources", {}), cache_dir=settings["execution"].get("cache_dir"))
    if datasets["train"].page_names & datasets["val"].page_names:
        raise ValueError("Train/validation page identities overlap")
    identity = {key: value.identity for key,value in datasets.items()}
    identity["resources"] = resource_identity(contract, settings.get("resources", {}))
    return datasets, identity


def train(settings):
    resume = settings.get("resume")
    execution = settings["execution"]
    allowed = {"output", "epochs", "num_workers", "device", "cache_dir", "log_every", "keep_recent"}
    if set(execution) != allowed:
        raise ValueError(f"Execution settings require {sorted(allowed)}")
    if execution["epochs"] < 1 or execution["num_workers"] < 0 or execution["keep_recent"] < 1:
        raise ValueError("Invalid epochs/workers/checkpoint retention")
    with training_run_lock(execution["output"], resume, prepare_new=protect_new) as output:
        state = checkpoints.read(resume) if resume else None
        if state:
            if state["contract"].get("pipeline") not in ("modular-clean-1", "modular-hg-1") or not state.get("resumable"):
                raise ValueError("This is not a resumable modular run")
            if set(settings) - {"resume", "execution", "data", "training", "dataset_name", "resources"}:
                raise ValueError("Resume cannot select/override experiment definitions")
            contract = state["contract"]
            if "training" in settings and canonical(settings["training"]) != canonical(contract["training"]):
                raise ValueError("Resume training settings differ")
            if settings.get("dataset_name", contract["dataset_name"]) != contract["dataset_name"]:
                raise ValueError("Resume dataset mapping differs")
        else:
            required = {"experiment_dir", "training", "dataset_name", "execution", "data"}
            if required - set(settings) or set(settings) - (required | {"clean_checkpoint", "resources"}):
                raise ValueError("New run expects experiment_dir, training, dataset_name, execution, data; degraded also needs clean_checkpoint")
            parent = checkpoints.read(settings["clean_checkpoint"]) if settings.get("clean_checkpoint") else None
            contract = resolve_experiment(settings["experiment_dir"], parent)
            contract.update(training=deepcopy(settings["training"]), dataset_name=settings["dataset_name"])
        training = contract["training"]
        validate_training(training)
        datasets, identity = prepare_data(settings, contract)
        if state and canonical(identity) != canonical(state["data_identity"]):
            raise ValueError("Resume dataset content differs")
        device = torch.device(execution["device"])
        environment = environment_info(device)
        if state and canonical(environment) != canonical(state["environment"]):
            raise ValueError("Resume library/device/numeric environment differs")
        random.seed(training["seed"])
        np.random.seed(training["seed"])
        torch.manual_seed(training["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(training["seed"])
        teacher = None
        if contract["stage"] == "degraded":
            teacher, _ = checkpoints.build_clean(contract["clean"], contract.get("clean_training", training))
            teacher.load_state_dict(state["teacher"] if state else parent["model"], strict=True)
            teacher.to(device).requires_grad_(False).eval()
        model, package = checkpoints.build_model(contract)
        model.to(device)
        if teacher is not None and not state:
            package.initialize(model, teacher)
        criterion = load_package(contract["criterion"]["package"]).create_criterion(contract["criterion"]["config"]).to(device)
        strategy_module = load_source(contract["strategy"])
        context = {"teacher": teacher, "package": package}
        strategy = strategy_module.create_strategy(model, criterion, training, context)
        metrics_module = load_source(contract["evaluation"]["source"])
        evaluation = contract["evaluation"]["config"]
        start = 0
        best = math.inf if evaluation["mode"] == "min" else -math.inf
        if state:
            model.load_state_dict(state["model"], strict=True)
            criterion.load_state_dict(state["criterion"], strict=True)
            strategy.load_state_dict(state["strategy"])
            start, best = state["epoch"] + 1, state["best_score"]
            checkpoints.restore_rng(state["rng"], device)
            reconcile_epoch_metrics(output, start)
        validate_model_io(model, package, contract["io"], device)
        if start >= execution["epochs"]:
            print(f"Already completed {start} epochs", flush=True)
            return output
        cache_module = contract.get("augmentation", {}).get("dataset_cache")
        if cache_module:
            datasets = import_module(cache_module).prepare(datasets, identity["resources"], execution["num_workers"])
        loaders = {split: DataLoader(dataset, batch_size=training["batch_size"], shuffle=split=="train",
            num_workers=execution["num_workers"], pin_memory=device.type=="cuda") for split,dataset in datasets.items()}
        runtime = state["runtime"] if state else runtime_bundle()
        (output/"config.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
        (output/"execution.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
        for epoch in range(start, execution["epochs"]):
            if hasattr(datasets["train"], "set_epoch"):
                datasets["train"].set_epoch(epoch)
            print(f"Epoch {epoch+1}/{execution['epochs']}", flush=True)
            train_metrics = run_epoch(strategy, loaders["train"], metrics_module.create_metrics(evaluation), device,
                                      training=True, epoch=epoch, log_every=execution["log_every"])
            val_metrics = run_epoch(strategy, loaders["val"], metrics_module.create_metrics(evaluation), device,
                                    log_every=execution["log_every"])
            score = val_metrics[evaluation["monitor"]]
            if score is None or not math.isfinite(score):
                raise ValueError("Selected monitor metric is undefined/non-finite")
            improved = score < best if evaluation["mode"]=="min" else score > best
            if improved:
                best = score
            strategy.before_record(epoch, score)
            row = write_epoch_metrics(output, epoch, strategy.learning_rate(), train_metrics, val_metrics)
            strategy.end_epoch(epoch, score)
            saved = {"format": checkpoints.FORMAT, "contract": contract, "runtime": runtime,
                "model": model.state_dict(), "criterion": criterion.state_dict(), "strategy": strategy.state_dict(),
                "teacher": teacher.state_dict() if teacher is not None else None,
                "epoch": epoch, "best_score": best, "rng": checkpoints.capture_rng(device),
                "data_identity": identity, "environment": environment, "resumable": True, "history_row": row}
            checkpoints.save_epoch(saved, output, improved, execution["keep_recent"])
            rng = checkpoints.capture_rng(device)
            try:
                from hgtraining.inference import save_preview
                sample = datasets["val"][0]
                model.eval()
                with torch.inference_mode():
                    prediction = package.predict(model, sample["image"].unsqueeze(0).to(device),
                        sample["valid_mask"].unsqueeze(0).to(device))["heatmaps"][0].cpu().numpy()
                save_preview(prediction, output/"validation_preview.png", contract["target"]["config"]["channel_names"], sample["target"].numpy())
            finally:
                checkpoints.restore_rng(rng, device)
            print(json.dumps(row), flush=True)
        return output
