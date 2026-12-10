"""Transfer the official four-scale R50 checkpoint to three-scale Deformable DETR."""
from codecs import encode
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

import numpy as np
import torch


class _HistoryBuffer:
    """Inert holder for the old training log embedded in the DETR release."""


def _read_weights(path):
    # The 50-epoch release includes NumPy log arrays and an MMEngine HistoryBuffer.
    # Only the state_dict survives initialization. Reading these values needs no runner.
    ndarray, dtype = np.ndarray, np.dtype
    multiarray = (np._core if hasattr(np, "_core") else np.core).multiarray
    numpy_types = {type(dtype(name)) for name in ("float16", "float32", "float64", "int32", "int64", "bool")}
    allowed = [(_HistoryBuffer, "mmengine.logging.history_buffer.HistoryBuffer"), ndarray, dtype,
               (multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
               (multiarray.scalar, "numpy.core.multiarray.scalar"), (encode, "_codecs.encode"), *numpy_types]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def _official_weights(config):
    url = config["source"]
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / Path(urlsplit(url).path).name
    if not path.is_file():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
            temporary = Path(file.name)
        try:
            torch.hub.download_url_to_file(url, str(temporary), hash_prefix=config["sha256_prefix"])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return _read_weights(path)


def load(model, config):
    source = _official_weights(config)
    state = model.state_dict()
    layers = config["source_layers"]
    for key, target in state.items():
        if key.startswith(tuple(config["reset_prefixes"])):
            continue
        parts = key.split(".")
        if key.startswith(("encoder.layers.", "decoder.layers.")):
            parts[2] = str(layers[parts[0]][int(parts[2])])
        name = ".".join(parts)
        value = source[name]
        if ".sampling_offsets." in key or ".attention_weights." in key:
            # Per-head layout is [scale, sampling point, coordinate (offsets only)].
            # Drop stride 64 from EACH head and preserve its stride 8/16/32 rows.
            value = value.reshape(8, 4, -1, *value.shape[1:])
            value = value[:, :3].flatten(0, 2)
        elif key in ("level_embed", "query_embedding.weight") or ".ffn.layers.0.0." in key:
            value = value[:target.shape[0]]
        elif key.endswith(".ffn.layers.1.weight"):
            value = value[:, :target.shape[1]]
        if value.shape != target.shape:
            raise ValueError(f"Incompatible COCO tensor {name}: {value.shape}, expected {target.shape} for {key}")
        state[key] = value
    model.load_state_dict(state, strict=True)
