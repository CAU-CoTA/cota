"""Prepare the archived HG runtime and its model-specific evaluation dependencies."""
import gc
from pathlib import Path
import subprocess
import sys


def evaluation_runtime(checkpoint):
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("format") != "hg-training-1" or not state.get("runtime"):
        raise ValueError("A self-contained HG training checkpoint is required")
    contract, runtime = state["contract"], state["runtime"]
    del state
    gc.collect()

    requirements = Path(__file__).resolve().parents[1] / "requirements"
    stages = ("clean", "degraded") if contract["stage"] == "degraded" else (contract["stage"],)
    manifests = []
    for stage in stages:
        name = contract.get(stage, {}).get("package", {}).get("name")
        if not name:  # Older definitions can contain a single archived source instead of a package.
            continue
        if stage not in {"clean", "degraded", "one_stage"} or Path(name).name != name:
            raise ValueError(f"Invalid model package in HG checkpoint: {stage}/{name}")
        manifest = requirements / stage / f"{name}.txt"
        if manifest.is_file():
            manifests.append(manifest)
    if manifests:
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
        for manifest in manifests:
            print(f"평가용 의존성 확인: {manifest.parent.name}/{manifest.name}", flush=True)
            command.extend(["-r", str(manifest)])
        subprocess.run(command, check=True)
    return runtime
