"""Exclusive result-directory ownership for clean/degraded training.

Uses atomic directory creation, including across processes sharing a filesystem.
Independent cloud-sync mounts cannot provide a distributed locking guarantee.
An abruptly killed process can leave a lock; never automatically steal it.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
from uuid import uuid4


def result_directory(output, resume=None):
    if resume:
        checkpoint = Path(resume).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        directory = checkpoint.parent
        if directory.name == "checkpoints" and re.fullmatch(r"epoch_\d+\.pt", checkpoint.name):
            directory = directory.parent
        return directory
    if output is None:
        raise ValueError("--output is required when starting a new run")
    return Path(output).expanduser().resolve()


@contextmanager
def training_run_lock(output, resume=None, stage="clean", prepare_new=None):
    """Acquire before reading checkpoint or writing CSV/config/checkpoints.

    prepare_new checks existing results while holding the lock, closing the
    check-then-create race between two new training runs.
    """
    directory = result_directory(output, resume)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".training.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        try:
            owner = (lock / "owner.json").read_text(encoding="utf-8")
        except OSError:
            owner = "Owner metadata unavailable (another run may be starting)."
        raise RuntimeError(
            f"Result folder is locked by another training run: {directory}\n"
            f"{owner}\nStop the existing run before retrying. If it was killed, "
            f"verify no training is using this folder, then remove only {lock}. "
            "Locks are never removed automatically by a competing run."
        ) from error
    owner_file = lock / "owner.json"
    token = uuid4().hex
    owner = dict(token=token, pid=os.getpid(), hostname=socket.gethostname(),
                 stage=stage, started_at=datetime.now(timezone.utc).isoformat(),
                 resume=str(Path(resume).expanduser().resolve()) if resume else None)
    try:
        # Exclusive creation also avoids overwriting an unexpected owner file.
        with owner_file.open("x", encoding="utf-8") as stream:
            json.dump(owner, stream, indent=2)
        if not resume and prepare_new is not None:
            prepare_new(directory)
        yield directory
    finally:
        # Do not remove another process's lock if ownership was externally changed.
        try:
            current = json.loads(owner_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            current = None
        if current is not None and current.get("token") == token:
            owner_file.unlink()
            lock.rmdir()
