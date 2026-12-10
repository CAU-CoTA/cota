"""Human-readable detector results, with epoch history carried by the resume checkpoint."""
import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


@contextmanager
def _output(path):
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                delete=False, suffix=".tmp")
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with _output(path) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def log(directory, message):
    print(message, flush=True)
    with (directory / "train.log").open("a", encoding="utf-8") as stream:
        print(message, file=stream)


def write_history(directory, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with _output(directory / "metrics.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_history(directory):
    path = directory / "metrics.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: json.loads(value) if value else None for key, value in row.items()}
                for row in csv.DictReader(stream)]


def write_validation(directory, row):
    metrics = {key[4:]: value for key, value in row.items() if key.startswith("val_")}
    if metrics:
        write_json(directory / f"val_epoch_{row['epoch']:04d}.json", metrics)


def restore_reports(directory, rows, epoch):
    # Keep discarded reports available when resuming an earlier checkpoint.
    discarded = [path for path in directory.glob("val_epoch_*.json")
                 if path.stem[10:].isdigit() and int(path.stem[10:]) > epoch]
    history = directory / "metrics.csv"
    if history.exists():
        with history.open(encoding="utf-8-sig", newline="") as stream:
            if any(int(row["epoch"]) > epoch for row in csv.DictReader(stream)):
                discarded.append(history)
    if discarded:
        backup = directory / f"before_resume_{uuid4().hex}"
        backup.mkdir()
        for path in discarded:
            path.replace(backup / path.name)
    write_history(directory, rows)
    for row in rows:
        write_validation(directory, row)
