import platform
from pathlib import Path
import numpy as np
import torch

def environment_info(device):
    import PIL
    import scipy
    return {"torch": str(torch.__version__), "numpy": np.__version__, "pillow": PIL.__version__,
            "scipy": scipy.__version__, "python": platform.python_version(),
            "device_type": device.type,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cuda_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32}

def protect_new(path):
    conflicts = [p.name for p in Path(path).iterdir() if p.name != ".training.lock"]
    if conflicts:
        raise FileExistsError(f"Use an empty result folder: {conflicts}")
