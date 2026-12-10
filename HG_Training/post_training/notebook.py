"""Notebook plumbing only: dependencies, temporary settings and live errors."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


def _run(command, env):
    posix = hasattr(os, "killpg")
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env, start_new_session=posix,
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            returncode = process.wait()
        except KeyboardInterrupt:
            try:
                os.killpg(process.pid, signal.SIGINT) if posix else process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL) if posix else process.kill()
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def run(source, operation, settings, *, requirements="requirements.txt"):
    """Read all implementation code from source; copy no project or dataset files."""
    source = Path(source).expanduser().resolve()
    if requirements is not None:
        installation = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(source / requirements)],
            capture_output=True, text=True,
        )
        if installation.returncode:
            print(installation.stdout + installation.stderr, flush=True)
            installation.check_returncode()

    env = dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED="1")
    with tempfile.TemporaryDirectory(prefix="hg_operation_") as folder:
        path = Path(folder) / "settings.json"
        path.write_text(json.dumps(settings, indent=2, default=str), encoding="utf-8")
        _run([
            sys.executable, "-u", str(source / "post_training" / "runner.py"),
            "--operation", operation, "--source", str(source), "--settings", str(path),
        ], env)
