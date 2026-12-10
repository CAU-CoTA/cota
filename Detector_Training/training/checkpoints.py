"""Project checkpoints used by all detectors after their first initialization."""
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from compatibility.model_names import canonical_model, normalize_checkpoint


FORMAT = "detector-training-3"


def read(path):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state.get("format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} checkpoint at {path}")
    return normalize_checkpoint(state)


def save(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as file:
        tmp = Path(file.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def rng_state():
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    numpy = (algorithm, keys.tolist(), position, has_gauss, cached)
    cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    return (random.getstate(), numpy, torch.get_rng_state(), cuda)


def restore_rng(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    algorithm, keys, position, has_gauss, cached = numpy
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(cpu)
    if cuda is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda)
