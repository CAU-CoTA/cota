"""Dispatch an operation to a Python implementation selected by settings."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


def load_implementation(path):
    if path.is_dir():
        path = path / "__init__.py"
    spec = importlib.util.spec_from_file_location("_hg_post_training_implementation", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=("evaluate", "export"), required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--settings", required=True)
    args = parser.parse_args()
    source = Path(args.source).expanduser().resolve()
    settings_path = Path(args.settings).expanduser().resolve()
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    implementation = Path(settings["implementation"]).expanduser()
    if not implementation.is_absolute():
        implementation = source / implementation
    module = load_implementation(implementation.resolve())
    operation = getattr(module, args.operation, None)
    if not callable(operation):
        raise ValueError(f"{implementation} must define {args.operation}(settings, context)")
    return operation(settings, {"source": source, "settings_path": settings_path})


if __name__ == "__main__":
    main()
