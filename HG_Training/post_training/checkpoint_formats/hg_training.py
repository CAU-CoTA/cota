"""Run evaluate.py and export.py for clean, degraded and one-stage .pt files."""
import subprocess
import sys


def evaluate(settings, context):
    # evaluate.py reads images as supplied, without augmentation.
    subprocess.run([
        sys.executable, "-u", str(context["source"] / "evaluate.py"),
        "--settings", str(context["settings_path"]),
    ], check=True)


def export(settings, context):
    # export.py restores model/package definitions from the checkpoint.
    subprocess.run([
        sys.executable, "-u", str(context["source"] / "export.py"),
        "--checkpoint", str(settings["checkpoint"]),
        "--output", str(settings["output"]),
        "--package-name", settings.get("package_name", "heatmap_generator"),
    ], check=True)
