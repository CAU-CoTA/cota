"""One file carries definitions, resolved settings, runtime, weights and training state."""
import random
from pathlib import Path
import numpy as np
import torch
from .snapshots import load_source, load_package

FORMAT = "hg-training-1"


def read(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != FORMAT:
        raise ValueError("Unsupported checkpoint. Convert old results with convert_results.py first.")
    return state


def build_clean(definition, training):
    if "package" in definition:
        module = load_package(definition["package"])
        if "settings" in definition:
            return module.create_model(definition["settings"]), module
        return module.create_model(definition["config"], definition["quantizer"]), module
    module = load_source(definition["source"])
    model = module.build_model(definition["config"], training)
    return model, module


def build_model(contract):
    if contract["stage"] == "one_stage":
        return build_clean(contract["one_stage"], contract["training"])
    if contract["stage"] == "degraded" and "package" in contract.get("degraded", {}):
        definition = contract["degraded"]
        module = load_package(definition["package"])
        return module.create_model(definition["settings"]), module
    model, clean_module = build_clean(contract["clean"], contract.get("clean_training", contract["training"]))
    if contract["stage"] == "clean":
        return model, clean_module
    recovery = load_source(contract["degraded"]["source"])
    model = recovery.build_model(model, contract["degraded"]["config"], contract["training"])
    return model, recovery


def portable_clean_definition(state):
    """Allow completed legacy clean conversions to initialize a modular recovery model."""
    from copy import deepcopy
    import ast
    import hashlib
    import json
    definition = deepcopy(state["contract"]["clean"])
    if "package" in definition and "settings" in definition:
        return definition
    if "source" not in definition:
        raise ValueError("Clean checkpoint needs a portable package or archived source")
    runtime = state.get("runtime", {})
    data_source = runtime.get("hgtraining/data.py", runtime.get("data.py"))
    if data_source is None:
        raise ValueError("Legacy clean checkpoint lacks its archived preprocessing runtime")
    lines = data_source.splitlines()
    functions = ["\n".join(lines[node.lineno-1:node.end_lineno]) for node in ast.parse(data_source).body
                 if isinstance(node, ast.FunctionDef) and node.name in ("size_pair", "prepare_image", "valid_mask")]
    files = {"model.py": definition["source"]["source"],
             "preprocessing.py": "import numpy as np\nfrom PIL import Image\nimport torch\nfrom torch.nn import functional as F\n\n" + "\n\n".join(functions),
             "__init__.py": 'from .model import build_model\nfrom .preprocessing import prepare_image, valid_mask\n\ndef create_model(settings):\n    return build_model(settings["config"], settings["training"])\n\ndef predict(model,image,valid=None):\n    return model(image)\n'}
    return {"package": {"name": "archived_clean", "files": files,
                        "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()},
            "settings": {"config": definition["config"], "training": deepcopy(state["contract"]["training"])}}


def load_model(path, device="cpu"):
    state = read(path)
    model, module = build_model(state["contract"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), state, module


def capture_rng(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def atomic_save(state, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(destination)


def save_epoch(state, output, improved, keep_recent):
    output = Path(output)
    recent = output / "checkpoints"
    recent.mkdir(exist_ok=True)
    atomic_save(state, recent / f"epoch_{state['epoch'] + 1:06d}.pt")
    atomic_save(state, output / "last.pt")
    if improved:
        atomic_save(state, output / "best.pt")
    files = sorted(recent.glob("epoch_*.pt"))
    for path in files[:-keep_recent]:
        path.unlink()
