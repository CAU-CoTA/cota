"""Evaluate held-out data without constructing optimizers or a Trainer."""
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from datasets.build import build_dataset, resource_identity
from hgtraining.checkpoints import load_model, build_clean
from hgtraining.snapshots import load_package, load_source
from .evaluator import run_epoch


class EvaluationSession:
    def __init__(self, model, package, criterion):
        self.model, self.package, self.criterion = model, package, criterion

    def set_training(self, active):
        if active:
            raise ValueError("EvaluationSession cannot train")
        self.model.eval()
        self.criterion.eval()

    def evaluate_batch(self, batch):
        with torch.inference_mode():
            result = self.package.predict(self.model, batch["image"], batch["valid_mask"])
            loss, metrics = self.criterion(result, batch)
        return result, loss, metrics


def evaluate(checkpoint, dataset_path, annotations, output, device="cpu", batch_size=16, num_workers=0, resources=None):
    model, state, package = load_model(checkpoint, device)
    contract = state["contract"]
    if contract.get("pipeline") not in ("modular-clean-1", "modular-hg-1"):
        raise ValueError("This evaluator expects a modular checkpoint")
    criterion = load_package(contract["criterion"]["package"]).create_criterion(contract["criterion"]["config"]).to(device)
    criterion.load_state_dict(state["criterion"], strict=True)
    resources = resources or {}
    identities = resource_identity(contract, resources)
    dataset = build_dataset(contract, dataset_path, annotations, resources=resources)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    metrics = load_source(contract["evaluation"]["source"]).create_metrics(contract["evaluation"]["config"])
    teacher = None
    if contract["stage"] == "degraded":
        teacher, _ = build_clean(contract["clean"], contract.get("clean_training", contract["training"]))
        teacher.load_state_dict(state["teacher"], strict=True)
        teacher.to(device).requires_grad_(False).eval()
    strategy_module = load_source(contract["strategy"])
    if hasattr(strategy_module, "create_evaluation_session"):
        session = strategy_module.create_evaluation_session(model, package, criterion, {"teacher": teacher})
    else:
        session = EvaluationSession(model, package, criterion)
    values = run_epoch(session, loader, metrics, torch.device(device))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"metrics": values, "dataset_identity": dataset.identity,
        "annotations": annotations, "resources": identities, "checkpoint": str(checkpoint)}, indent=2), encoding="utf-8")
    print(json.dumps(values), flush=True)
    return values
