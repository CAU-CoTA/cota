"""Install the requirements selected by one experiment into the current Python environment."""
import argparse
from pathlib import Path
import subprocess
import sys

from training.experiment import read_experiment, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    args = parser.parse_args()
    experiment = read_experiment(args.experiment)
    cmd = [sys.executable, "-m", "pip", "install", "--prefer-binary", "--disable-pip-version-check"]
    for manifest in experiment["requirements"]:
        cmd.extend(["-r", resolve_path(experiment, manifest)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
