"""Epoch-keyed CSV history; resume follows the selected checkpoint's timeline.

Epoch numbers retain the trainer's existing zero-based convention.
This protects sequential writes/resumes, not concurrent training processes.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path
import shutil
from uuid import uuid4


def _read_history(history):
    if not history.exists() or history.stat().st_size == 0:
        return [], []
    with history.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or "epoch" not in fields or len(set(fields)) != len(fields):
            raise ValueError(f"Invalid metrics CSV header: {history}")
        rows = list(reader)
    for row in rows:
        try:
            epoch = int(row["epoch"])
            if epoch < 0 or None in row or any(value is None for value in row.values()):
                raise ValueError("Invalid CSV row")
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid/incomplete metrics CSV row in {history}: {row}") from error
    return fields, rows


def _canonical_rows(rows, start_epoch=None):
    # The latest occurrence wins when historical duplicate rows already exist.
    by_epoch = {}
    for row in rows:
        epoch = int(row["epoch"])
        if start_epoch is None or epoch < start_epoch:
            by_epoch[epoch] = row
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def _backup(history):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = history.with_name(f"metrics.backup.{stamp}.{uuid4().hex}.csv")
    shutil.copy2(history, destination)
    return destination


def _write_atomic(history, fields, rows):
    temporary = history.with_name(f".{history.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(history)
    finally:
        if temporary.exists():
            temporary.unlink()


def reconcile_epoch_metrics(output, start_epoch):
    """Keep only checkpoint-backed epochs, deduplicate and preserve a backup.

    start_epoch is checkpoint['epoch'] + 1. Rows at/after it belong to a
    discarded continuation and must not be mixed with the resumed run.
    """
    if start_epoch < 0:
        raise ValueError("start_epoch must be nonnegative")
    history = Path(output) / "metrics.csv"
    fields, rows = _read_history(history)
    kept = _canonical_rows(rows, start_epoch=start_epoch)
    if kept == rows:
        return None
    backup = _backup(history)
    _write_atomic(history, fields, kept)
    print(f"CSV resume repair: {len(rows)} -> {len(kept)} rows; "
          f"kept epoch < {start_epoch} (zero-based); backup={backup}", flush=True)
    return backup


def write_epoch_metrics(output, epoch, learning_rate, train_metrics, val_metrics):
    """Upsert one epoch, preserving old/new metric columns and atomic writes."""
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    row = {"epoch": epoch, "lr": learning_rate}
    for split, metrics in (("train", train_metrics), ("val", val_metrics)):
        row.update({f"{split}_{key}": value for key, value in metrics.items()})
    history = Path(output) / "metrics.csv"
    previous_fields, previous = _read_history(history)
    fields = previous_fields + [name for name in row if name not in previous_fields]
    canonical = _canonical_rows(previous)
    if canonical != previous or any(int(old["epoch"]) == epoch for old in previous):
        backup = _backup(history)
        print(f"CSV history repair/update: epoch={epoch}; backup={backup}", flush=True)
    # Preserve legacy metric columns when updating an epoch with fewer metrics.
    by_epoch = {int(old["epoch"]): dict(old) for old in canonical}
    updated = by_epoch.get(epoch, {})
    updated.update(row)
    by_epoch[epoch] = updated
    _write_atomic(history, fields, [by_epoch[key] for key in sorted(by_epoch)])
    return row
