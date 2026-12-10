"""Trusted Python source snapshots. Hashes detect corruption, not authorship."""
import hashlib
import sys
import types
from pathlib import Path
import importlib.util
import json
import tempfile

_PACKAGES = {}


def snapshot(path):
    path = Path(path)
    source = path.read_text(encoding="utf-8-sig")
    return {"filename": path.name, "source": source,
            "sha256": hashlib.sha256(source.encode()).hexdigest()}


def load_source(saved):
    digest = hashlib.sha256(saved["source"].encode()).hexdigest()
    if digest != saved["sha256"]:
        raise ValueError("Source snapshot hash mismatch")
    name = "_hg_config_" + digest
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__file__ = "<checkpoint:" + saved["filename"] + ">"
        sys.modules[name] = module
        try:
            exec(compile(saved["source"], module.__file__, "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def runtime_bundle():
    root = Path(__file__).resolve().parent.parent
    folders = ("hgtraining", "training", "evaluation", "datasets", "losses")
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for folder in folders for p in sorted((root/folder).rglob("*.py"))}


def package_snapshot(path):
    root = Path(path).resolve()
    if not (root / "__init__.py").is_file():
        raise ValueError(f"Package needs __init__.py: {root}")
    files = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8-sig")
             for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"name": root.name, "files": files, "sha256": digest}


def compose_package(base, child, prefix="clean"):
    files = dict(base["files"])
    for name, source in child["files"].items():
        files[prefix + "/" + name] = source
    return {"name": base["name"], "files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def write_package(saved, destination):
    digest = hashlib.sha256(json.dumps(saved["files"], sort_keys=True).encode()).hexdigest()
    if digest != saved["sha256"]:
        raise ValueError("Package source hash mismatch")
    root = Path(destination).resolve()
    for name, source in saved["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not name.endswith(".py"):
            raise ValueError("Unsafe package filename")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def load_package(saved):
    key = saved["sha256"]
    if hashlib.sha256(json.dumps(saved["files"], sort_keys=True).encode()).hexdigest() != key:
        raise ValueError("Package source hash mismatch")
    if key not in _PACKAGES:
        temporary = tempfile.TemporaryDirectory(prefix="hg_package_")
        root = Path(temporary.name)
        write_package(saved, root)
        name = "_hg_package_" + key
        spec = importlib.util.spec_from_file_location(name, root/"__init__.py", submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            temporary.cleanup()
            raise
        _PACKAGES[key] = (module, temporary)
    return _PACKAGES[key][0]
