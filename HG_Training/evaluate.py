"""Evaluate test ZIPs as supplied, using the model runtime saved in a checkpoint."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True)
    args = parser.parse_args()
    settings_path = Path(args.settings).expanduser().resolve()
    settings = json.loads(settings_path.read_text(encoding="utf-8"))

    import torch
    state = torch.load(settings["checkpoint"], map_location="cpu", weights_only=False)
    if state.get("format") != "hg-training-1" or not state.get("runtime"):
        raise ValueError("A self-contained HG training checkpoint is required")
    runtime = state["runtime"]
    del state
    gc.collect()

    with tempfile.TemporaryDirectory(prefix="hg_test_runtime_") as folder:
        root = Path(folder)
        package_root = root if any("/" in name for name in runtime) else root / "hgtraining"
        package_root.mkdir(parents=True, exist_ok=True)
        for name, source in runtime.items():
            destination = (package_root / name).resolve()
            if not destination.is_relative_to(package_root.resolve()) or not name.endswith(".py"):
                raise ValueError("Unsafe saved runtime filename")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(source, encoding="utf-8")

        # Use the current test evaluator with the checkpoint's exact model/data code.
        script = root / "_evaluate_tests.py"
        script.write_text(
            (Path(__file__).parent / "evaluation" / "standalone.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        env = dict(os.environ, PYTHONPATH=str(root), PYTHONUNBUFFERED="1")
        subprocess.run([sys.executable, "-u", str(script), str(settings_path)], env=env, check=True)


if __name__ == "__main__":
    main()
