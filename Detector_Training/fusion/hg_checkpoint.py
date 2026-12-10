"""Restore an HG for inference from the contents of its training checkpoint."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import torch


def _import_package(files, expected_digest=None):
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("HG model package checksum mismatch")
    name = "_detector_hg_" + digest
    if name in sys.modules:
        return sys.modules[name]
    directory = tempfile.TemporaryDirectory(prefix="detector_hg_")
    root = Path(directory.name).resolve()
    try:
        for filename, source in files.items():
            dest = (root / filename).resolve()
            if not dest.is_relative_to(root) or dest.suffix != ".py":
                raise ValueError(f"Invalid filename in HG package: {filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(
            name, root / "__init__.py", submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        # Deferred relative imports (e.g. a recovery model's clean backbone) need these files.
        module._checkpoint_directory = directory
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    except BaseException:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]
        directory.cleanup()
        raise


def _archived_runtime(state):
    # Older checkpoints placed these entries at the root of their runtime dictionary.
    runtime = state.get("runtime", {})
    prefix = "hgtraining/" if "hgtraining/checkpoints.py" in runtime else ""
    files = {"__init__.py": ""}
    for filename in ("snapshots.py", "checkpoints.py", "data.py"):
        source = runtime.get(prefix + filename)
        if source is None:
            raise ValueError(f"HG training checkpoint is missing embedded runtime entry {filename}")
        files[filename] = source
    return _import_package(files)


def inference_definition(state):
    if state.get("format") != "hg-training-1":
        raise ValueError("Expected an HG training .pt with its embedded model definition")
    contract = state["contract"]
    stage = contract["stage"]
    keys = ("stage", stage, "io")
    if "package" not in contract[stage]:
        keys += ("clean", "training", "clean_training")
    definition = {key: contract[key] for key in keys if key in contract}
    definition["target"] = {"config": {"channel_names": contract["target"]["config"]["channel_names"]}}
    runtime = {name: source for name, source in state.get("runtime", {}).items()
               if name.removeprefix("hgtraining/") in ("snapshots.py", "checkpoints.py", "data.py")}
    return {"format": "fusion-hg-1", "contract": definition, "runtime": runtime}


def load(checkpoint):
    if isinstance(checkpoint, dict):
        if checkpoint.get("format") != "fusion-hg-1":
            raise ValueError("Unsupported embedded HG definition")
        state = checkpoint
        weights = None  # The enclosing detector loads its complete state_dict.
    else:
        original = torch.load(checkpoint, map_location="cpu", weights_only=False)
        weights = original["model"]
        state = inference_definition(original)
        del original
    contract = state["contract"]
    definition = contract[contract["stage"]]
    archived = None
    if "package" in definition:
        package = definition["package"]
        api = _import_package(package["files"], package["sha256"])
        if "settings" in definition:
            model = api.create_model(definition["settings"])
        else:
            model = api.create_model(definition["config"], definition["quantizer"])
    else:
        archived = _archived_runtime(state)
        builder = importlib.import_module(archived.__name__ + ".checkpoints")
        model, api = builder.build_model(contract)

    preprocessing = api
    if not (hasattr(api, "prepare_image") and hasattr(api, "valid_mask")):
        archived = archived or _archived_runtime(state)
        preprocessing = importlib.import_module(archived.__name__ + ".data")
    if weights is not None:
        model.load_state_dict(weights, strict=True)
    return model, api, preprocessing, contract, state
