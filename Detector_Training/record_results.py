"""Record a running detector's available measurements in its normal results directory."""
import argparse
import json
import os
from pathlib import Path
import re
import time

from training import results
from training.experiment import component_config
from datasets.evaluation import CocoBoxes


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def snapshot_config(settings, settings_path):
    config_path = (settings_path.parent / settings["experiment_config"]).resolve()
    config = read_json(config_path)
    for key, filename in config.copy().items():
        if isinstance(filename, str) and filename.endswith(".json"):
            config[key] = component_config(config_path.parent, filename)
    config["_file"] = str(config_path)
    return config


def active_settings(directory):
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = [os.fsdecode(value) for value in (proc / "cmdline").read_bytes().split(b"\0")]
            if "--settings" not in args or not any(Path(value).name == "train.py" for value in args):
                continue
            path = proc / "cwd" / args[args.index("--settings") + 1]
            settings = json.loads(path.read_text(encoding="utf-8"))
            if Path(settings["execution"]["work_dir"]).resolve() == directory.resolve():
                return proc, path
        except (OSError, ValueError, IndexError, KeyError):
            continue
    return None, None


def report_settings(directory, proc_path):
    destination = directory / "settings.json"
    live = directory / "settings_live.json"
    source = proc_path or (live if live.is_file() else destination)
    settings = read_json(source)
    if settings.get("resume") and destination.exists():
        destination = directory / "resume_settings.json"
    if destination.exists() and read_json(destination) != settings:
        raise ValueError(f"Run settings differ from {destination}. Check --results before writing.")
    if live.is_file() and not destination.exists() and read_json(live) == settings:
        live.rename(destination)
    if not destination.exists():
        results.write_json(destination, settings)
    config_path = directory / "config.json"
    if config_path.exists():
        config = read_json(config_path)
    else:
        config = snapshot_config(settings, source)
        results.write_json(config_path, config)
    return config


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
BATCH = re.compile(rf"Epoch (\d+)/(\d+)\s+batch (\d+)/(\d+)\s+loss ({NUMBER})")
SUMMARY = re.compile(r"Epoch (\d+)/(\d+)\s+(.+)")
COCO_STAT = re.compile(
    rf"Average (Precision|Recall)\s+\(A[PR]\)\s*@\[\s*IoU=(\S+)\s*\|\s*area=\s*(\w+)"
    rf"\s*\|\s*maxDets=\s*(\d+)\s*\]\s*=\s*({NUMBER})"
)


def coco_stat_name(kind, iou, area, limit):
    if kind == "Precision":
        if area != "all":
            return f"bbox_AP_{area}"
        return {"0.50": "bbox_AP50", "0.75": "bbox_AP75", "0.50:0.95": "bbox_AP"}.get(iou)
    return f"bbox_AR_{area}" if area != "all" else f"bbox_AR{limit}"


def notebook_metrics(path, directory, config):
    classes = config["data"]["classes"]
    selected = config["evaluation"]["parameters"].get("metrics", [])
    log_path = directory / "train.log"
    known = set(log_path.read_text(encoding="utf-8").splitlines()) if log_path.exists() else set()
    new_lines, validations = [], {}
    for cell in read_json(path)["cells"]:
        chunks = ["".join(item.get("text", "")) for item in cell.get("outputs", [])
                  if item.get("output_type") == "stream"]
        pending = {}
        for raw in "".join(chunks).splitlines():
            line = raw.strip()
            stat = COCO_STAT.fullmatch(line)
            if stat:
                kind, iou, area, limit, value = stat.groups()
                name = coco_stat_name(kind, iou, area, limit)
                if name:
                    pending[name] = float(value)
                continue
            category = re.fullmatch(rf"(.+) AP ({NUMBER})", line)
            if category and category[1] in classes:
                pending["AP_" + category[1]] = float(category[2])
                continue
            if BATCH.fullmatch(line):
                pending.clear()
            else:
                summary = SUMMARY.fullmatch(line)
                if not summary:
                    continue
                values = {key: float(v) for key, v in re.findall(rf"(\w+)\s+({NUMBER})", summary[3])
                          if key in selected}
                if not values:
                    continue
                validations[int(summary[1])] = {**pending, **values}
                pending.clear()
            if line not in known:
                new_lines.append(line)
                known.add(line)
    if new_lines:
        with log_path.open("a", encoding="utf-8") as stream:
            for line in new_lines:
                print(line, file=stream)
    return validations


def file_changed(path, seen):
    info = path.stat()
    stamp = (info.st_ino, info.st_size, info.st_mtime_ns)
    if seen.get(path) == stamp:
        return False
    seen[path] = stamp
    return True


def layout(config):
    validation = list(config["evaluation"]["parameters"].get("metrics", []))
    if config["evaluation"]["builder"] == "datasets.evaluation:CocoBoxes":
        validation = [*CocoBoxes.metric_names, "detections",
                      *("AP_" + name for name in config["data"]["classes"])]
    columns = ["seconds", "lr"]
    if config["loss"]["builder"] == "losses.faster_rcnn:NativeTerms":
        columns.extend("train_" + name for name in config["loss"]["parameters"]["weights"])
    columns.append("train_loss")
    return dict.fromkeys(columns), dict.fromkeys(validation)


def record(directory, config, notebook, seen, include_missing):
    train_fields, val_fields = layout(config) if include_missing else ({}, {})
    existing = {row["epoch"]: row for row in results.read_history(directory)}
    printed, checkpoints_by_epoch = {}, {}
    if notebook and file_changed(notebook, seen):
        printed = notebook_metrics(notebook, directory, config)
    paths = [directory / "best.pt", *sorted(directory.glob("epoch_*.pt"))]
    for path in paths:
        try:
            if not file_changed(path, seen):
                continue
            from training import checkpoints
            state = checkpoints.read(path)
        except FileNotFoundError:
            continue
        if state.get("initial_metrics") is not None:
            results.write_json(directory / "initial_metrics.json", state["initial_metrics"])
        for row in state.get("history", []):
            checkpoints_by_epoch.setdefault(row["epoch"], {}).update(row)
        epoch = state["epoch"]
        values = checkpoints_by_epoch.setdefault(epoch, {})
        values.update({f"val_{k}": v for k, v in state.get("validation_metrics", {}).items()})
        if not state["training"].get("scheduler"):
            params = state["training"]["optimizer"]["parameters"]
            if "lr" in params:
                values.setdefault("lr", params["lr"])
        del state
    changed_epochs = printed.keys() | checkpoints_by_epoch.keys()
    if not changed_epochs:
        return
    for epoch in sorted(changed_epochs):
        validation_path = directory / f"val_epoch_{epoch:04d}.json"
        measured = read_json(validation_path) if validation_path.exists() else {}
        row = {"epoch": epoch, **train_fields}
        row.update({f"val_{key}": value for key, value in val_fields.items()})
        # Printed values are rounded. Retain higher precision from files and checkpoints.
        for source in ({f"val_{key}": value for key, value in printed.get(epoch, {}).items()},
                       existing.get(epoch, {}), {f"val_{key}": value for key, value in measured.items()},
                       checkpoints_by_epoch.get(epoch, {})):
            row.update({key: value for key, value in source.items() if value is not None})
        if any(key.startswith("val_") and value is not None for key, value in row.items()):
            results.write_validation(directory, row)
        existing[epoch] = row
    results.write_history(directory, [existing[key] for key in sorted(existing)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--notebook", type=Path, help="Saved notebook holding this run's cell output")
    parser.add_argument("--follow", action="store_true", help="Record newly saved checkpoints and notebook output")
    parser.add_argument("--measured-only", action="store_true", help="Omit unavailable fields")
    args = parser.parse_args()
    directory = args.results.resolve()
    proc, source = active_settings(directory)
    if not directory.is_dir():
        parser.error(f"Result directory does not exist: {directory}")
    if args.notebook and not args.notebook.is_file():
        parser.error(f"Notebook does not exist: {args.notebook}")
    config = report_settings(directory, source)
    include_missing = not args.measured_only
    initial_path = directory / "initial_metrics.json"
    if include_missing and not initial_path.exists():
        _, empty_validation = layout(config)
        results.write_json(initial_path, empty_validation)
    seen = {}
    print(f"Results: {directory}", flush=True)
    while True:
        record(directory, config, args.notebook, seen, include_missing)
        if not args.follow or proc is None or not proc.exists():
            break
        time.sleep(15)
    if args.follow:
        print("Checkpoint monitoring finished.", flush=True)


if __name__ == "__main__":
    main()
