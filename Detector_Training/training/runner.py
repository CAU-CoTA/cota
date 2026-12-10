"""Train or resume the detector selected by one experiment."""
from pathlib import Path
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import checkpoints, results
from .experiment import build, entry_point


def batches(experiment, settings, split, workers, model=None):
    dataset = entry_point(experiment["data"]["builder"])(experiment, split)
    if hasattr(model, "configure_dataset"):
        model.configure_dataset(dataset, experiment["input"])
    size = settings["batch_size"] if split == "train" else settings["val_batch_size"]
    return DataLoader(dataset, batch_size=size, shuffle=split == "train", num_workers=workers,
                      pin_memory=torch.cuda.is_available(), collate_fn=list)


def to_device(samples, device):
    for sample in samples:
        for name, value in sample.items():
            if torch.is_tensor(value):
                sample[name] = value.to(device, non_blocking=True)
        sample["image"] = sample["image"].float().div_(255)
    return samples


def train_epoch(strategy, criterion, loader, device, directory, epoch, epochs, log_interval):
    steps = len(loader)
    totals = {}
    count = 0
    pending = []
    names = ()

    def flush(stream):
        if not pending:
            return
        values = torch.stack([vector for _, _, vector in pending]).cpu().tolist()
        for (step, batch_size, _), scalars in zip(pending, values, strict=True):
            for name, value in zip(names, scalars, strict=True):
                totals[name] = totals.get(name, 0.0) + batch_size * value
            prefix = f"Epoch {epoch}/{epochs}  batch {step}/{steps}"
            terms = "  ".join(f"{name} {value!r}" for name, value in zip(names, scalars, strict=True))
            print(f"{prefix}  {terms}", file=stream)
        stream.flush()
        pending.clear()
        print(f"{prefix}  loss {scalars[0]:.4f}", flush=True)

    with (directory / "train.log").open("a", encoding="utf-8") as stream:
        try:
            for step, samples in enumerate(loader, 1):
                loss = strategy.train_batch(to_device(samples, device))
                metrics = {"loss": loss, **getattr(criterion, "last_terms", {})}
                if not names:
                    names = tuple(metrics)
                vector = torch.stack([metrics[name].detach() for name in names])
                pending.append((step, len(samples), vector))
                count += len(samples)
                if step == 1 or step % log_interval == 0:
                    flush(stream)
        finally:
            flush(stream)
    return {f"train_{name}": total / count for name, total in totals.items()}


@torch.no_grad()
def validate(model, loader, device, amp, spec, *, report=None, log_interval=0):
    model.eval()
    evaluator = build(spec, loader.dataset)
    for step, samples in enumerate(loader, 1):
        with torch.autocast(device.type, enabled=amp):
            predictions = model(to_device(samples, device))
        evaluator.update(samples, predictions)
        if log_interval and (step == 1 or step % log_interval == 0):
            print(f"Validation batch {step}/{len(loader)}", flush=True)
    metrics = evaluator.compute()
    if report is not None:
        report.update(getattr(evaluator, "details", {}))
        report.update(metrics)
    return metrics


def train(experiment, settings, *, local_archive=None, local_val_archive=None):
    execution = settings["execution"]
    epochs = execution["max_epochs"]
    directory = Path(execution["work_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    resume = settings.get("resume")
    if not resume and (any(directory.glob("epoch_*.pt")) or (directory / "best.pt").exists()
                       or (directory / "metrics.csv").exists() or (directory / "train.log").exists()
                       or (directory / "initial_metrics.json").exists()
                       or (directory / "last_checkpoint").exists()):
        raise FileExistsError(f"Choose a new result directory or resume its checkpoint: {directory}")
    saved = checkpoints.read(resume) if resume else None
    embedded = saved.get("extension_inputs", {}) if saved else {}
    augmentation = experiment.get("augmentation")
    if augmentation and "resources" in augmentation:
        augmentation = dict(augmentation)
        parameters = dict(augmentation.get("parameters", {}))
        previous_parameters = (saved["contract"].get("augmentation") or {}).get("parameters", {}) if saved else {}
        for name in augmentation.pop("resources"):
            value = settings.get("resources", {}).get(name) or previous_parameters.get(name)
            if not value:
                raise ValueError(f"Specify the augmentation resource {name!r} in the training notebook.")
            parameters[name] = value
        experiment = dict(experiment, augmentation=dict(augmentation, parameters=parameters))
    # Retention follows this run's output policy even when resuming an older checkpoint.
    keep_recent = settings.get("training", {}).get("keep_recent", 0)
    options = dict(saved["training"] if saved else settings["training"], keep_recent=keep_recent)
    random.seed(options["seed"])
    np.random.seed(options["seed"])
    torch.manual_seed(options["seed"])
    classes = experiment["data"]["classes"]
    identity = dict(model=experiment["model"], classes=classes)
    data = dict(experiment["data"], **settings.get("data", {}))
    extension = experiment.get("extension")
    paths = settings.get("paths", {})
    extension_args = {name: paths.get(key) for name, key in (extension or {}).get("paths", {}).items()}
    contract = dict(identity=identity, stage=experiment["stage"], data=data, input=experiment["input"],
                    target=experiment["target"], loss=experiment["loss"], strategy=experiment["strategy"],
                    evaluation=experiment["evaluation"],
                    augmentation=experiment.get("augmentation"), extension=extension, extension_parameters=extension_args)
    if saved:
        previous = saved["contract"]
        previous_source = saved.get("run_settings", {}).get("source_archive")
        if previous_source:
            previous = dict(previous, data=dict(previous["data"], archive=previous_source))
        elif local_archive and previous["data"].get("archive") == local_archive:
            # Some earlier checkpoints recorded the local copy instead of the original ZIP.
            previous = dict(previous, data=dict(previous["data"], archive=data["archive"]))
        if embedded:
            # An embedded input is restored from this checkpoint; its original location is provenance.
            recorded = dict(previous.get("extension_parameters", {}))
            for name in embedded:
                recorded.pop(name, None)
            current = {k: v for k, v in extension_args.items() if k not in embedded}
            previous = dict(previous, extension_parameters=recorded)
            comparison = dict(contract, extension_parameters=current)
        else:
            comparison = contract
        if previous != comparison:
            raise ValueError("Resume requires the same experiment components and settings")
    first = saved["epoch"] + 1 if saved else 1
    if epochs < first:
        raise ValueError(f"Requested {epochs} total epochs, already completed {first - 1}")
    run_settings = dict(settings, training=options)
    settings_file = "resume_settings.json" if resume and (directory / "settings.json").exists() else "settings.json"
    results.write_json(directory / settings_file, run_settings)
    results.write_json(directory / "config.json", experiment)
    init = experiment["initialization"]
    model = build(experiment["model"], len(classes))
    if saved:
        provenance = saved["initialization"]
    else:
        provenance = entry_point(init["builder"])(model, init, identity=identity,
                                                  parent_checkpoint=settings.get("parent_checkpoint"))
    if extension:
        model = build(extension, model, **(extension_args | embedded))
        if hasattr(model, "checkpoint_inputs"):
            embedded = model.checkpoint_inputs()
    device = torch.device(execution.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if saved:
        model.load_state_dict(saved["state_dict"], strict=True)
    model.to(device)
    criterion = build(experiment["loss"]).to(device)
    strategy = build(experiment["strategy"], model, criterion, options, device)
    evaluation = experiment["evaluation"]
    monitor = evaluation["monitor"]
    mode = evaluation["mode"]
    best = None
    history = []
    initial = None
    if saved:
        criterion.load_state_dict(saved["criterion_state"])
        strategy.load_state_dict(saved["strategy_state"])
        best = saved["best_score"]
        history = saved.get("history", [])
        if not history:
            if Path(resume).resolve().parent == directory.resolve():
                history = [row for row in results.read_history(directory) if row["epoch"] <= saved["epoch"]]
            row = next((row for row in history if row["epoch"] == saved["epoch"]), None)
            if row is None:
                row = {"epoch": saved["epoch"]}
                history.append(row)
            row.update({f"val_{key}": value for key, value in saved.get("validation_metrics", {}).items()})
        initial = saved.get("initial_metrics")
        checkpoints.restore_rng(saved["rng"])
        del saved
    if resume:
        results.restore_reports(directory, history, first - 1)
    workers = execution["num_workers"]
    runtime_data = dict(data)
    if local_archive is not None:
        runtime_data["archive"] = local_archive
        if "train" in data:
            runtime_data["train"] = dict(data["train"], path=local_archive)
    if local_val_archive is not None:
        runtime_data["val"] = dict(data.get("val", {}), path=local_val_archive)
    runtime = dict(experiment, data=runtime_data)
    train_loader = batches(runtime, options, "train", workers, model)
    val_loader = batches(runtime, options, "val", workers, model)
    if not resume:
        print("Initial validation before training", flush=True)
        rng = checkpoints.rng_state()
        initial = {}
        try:
            validate(model, val_loader, device, options["amp"], evaluation, report=initial,
                     log_interval=execution["log_interval"])
        finally:
            checkpoints.restore_rng(rng)
    if initial is not None:
        results.write_json(directory / "initial_metrics.json", initial)
    results.log(directory, f"Starting epoch {first}/{epochs} (resume={resume})")
    for epoch in range(first, epochs + 1):
        started = perf_counter()
        optimizer = getattr(strategy, "optimizer", None)
        lr = optimizer.param_groups[0]["lr"] if optimizer is not None else None
        model.train()
        criterion.train()
        train_metrics = train_epoch(strategy, criterion, train_loader, device, directory, epoch, epochs,
                                    execution["log_interval"])
        improved = False
        score = None
        metrics = {}
        report = {}
        if epoch % options["val_interval"] == 0 or epoch == epochs:
            values = validate(model, val_loader, device, options["amp"], evaluation, report=report,
                              log_interval=execution["log_interval"])
            metrics = {name: float(value) for name, value in values.items()}
            if monitor not in metrics:
                raise ValueError(f"Selected monitor {monitor!r} is missing from validation metrics {list(metrics)}")
            score = metrics[monitor]
            if not math.isfinite(score):
                raise ValueError(f"Non-finite validation metric: {monitor}={score}")
            improved = best is None or (score > best if mode == "max" else score < best)
            if improved:
                best = score
            summary = "  ".join(f"{name} {value:.4f}" for name, value in metrics.items())
            results.log(directory, f"Epoch {epoch}/{epochs}  {summary}")
        strategy.end_epoch(score)
        row = dict(epoch=epoch, seconds=round(perf_counter() - started, 2), lr=lr)
        if hasattr(model, "epoch_metrics"):
            row.update(model.epoch_metrics())
        row.update(train_metrics)
        row.update({f"val_{name}": value for name, value in report.items()})
        history.append(row)
        state = dict(format=checkpoints.FORMAT, identity=identity, contract=contract, training=options,
                     epoch=epoch, best_score=best, validation_metrics=metrics, history=history,
                     initial_metrics=initial, run_settings=run_settings, experiment_config=experiment,
                     initialization=provenance, state_dict=model.state_dict(),
                     criterion_state=criterion.state_dict(), strategy_state=strategy.state_dict(), rng=checkpoints.rng_state())
        if embedded:
            state["extension_inputs"] = embedded
        path = directory / f"epoch_{epoch}.pt"
        checkpoints.save(path, state)
        if improved:
            checkpoints.save(directory / "best.pt", state)
        results.write_validation(directory, row)
        results.write_history(directory, history)
        if keep_recent > 0:
            for old in directory.glob("epoch_*.pt"):
                number = old.stem.removeprefix("epoch_")
                if number.isdigit() and int(number) <= epoch - keep_recent:
                    old.unlink()
