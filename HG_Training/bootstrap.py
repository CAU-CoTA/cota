"""Run the runtime embedded in a trusted checkpoint, isolated in a subprocess."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(command):
    args = sys.argv[1:]
    checkpoint = None
    if command == "train":
        if "--settings" not in args:
            raise SystemExit("Usage: python train.py --settings settings.json")
        settings_path = Path(args[args.index("--settings") + 1]).resolve()
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        checkpoint = settings.get("resume")
    elif "--checkpoint" in args:
        checkpoint = args[args.index("--checkpoint") + 1]
    if not checkpoint:
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
        subprocess.run([sys.executable, "-m", "hgtraining.entry", command, *args], env=env, check=True)
        return
    import torch
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("format") != "hg-training-1" or not state.get("runtime"):
        raise ValueError("Convert legacy results before using this entry point")
    if command == "train":
        from hgtraining.variant_resume import upgrade_test_inputs
        upgrade_test_inputs(state, Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory(prefix="hg_saved_runtime_") as folder:
        root = Path(folder)
        tree_layout = any("/" in name for name in state["runtime"])
        package = root if tree_layout else root / "hgtraining"
        package.mkdir(exist_ok=True)
        for name, source in state["runtime"].items():
            path = (package / name).resolve()
            if not path.is_relative_to(package.resolve()) or not name.endswith(".py"):
                raise ValueError("Unsafe saved runtime filename")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        del state
        env = dict(os.environ, PYTHONPATH=str(root))
        # -c keeps dataset/config paths relative to the caller, while importing only the saved runtime.
        code = "import sys; sys.path.pop(0); from hgtraining.entry import main; main()"
        subprocess.run([sys.executable, "-c", code, command, *args], env=env, check=True)

