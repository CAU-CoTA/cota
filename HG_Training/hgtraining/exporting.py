"""Export a fixed, ordinarily imported model package and tensor-only weights."""
import json
from pathlib import Path
import tempfile
import torch
from .checkpoints import read
from .snapshots import write_package


def export_model(checkpoint, output, package_name="heatmap_generator"):
    if not package_name.isidentifier():
        raise ValueError("package-name must be a Python identifier")
    state = read(checkpoint)
    contract = state["contract"]
    if contract.get("pipeline") not in ("modular-clean-1", "modular-hg-1"):
        raise ValueError("Standard export requires a modular clean, degraded or one_stage checkpoint")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Export output must be a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hg_export_", dir=output.parent) as temporary:
        staged = Path(temporary)/"deployment"
        staged.mkdir()
        definition = contract[contract["stage"]]
        write_package(definition["package"], staged/package_name)
        config = {"format": "hg-deployment-1", "model": definition["settings"],
                  "preprocessing": contract["io"],
                  "channel_names": contract["target"]["config"]["channel_names"],
                  "package": package_name, "source_sha256": definition["package"]["sha256"]}
        weights = {key: value.detach().cpu() for key,value in state["model"].items()}
        torch.save(weights, staged/"model.pt")
        (staged/"config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        (staged/"requirements.txt").write_text("torch>=2.2\nnumpy>=1.24\nPillow>=10\n", encoding="utf-8")
        (staged/"README.md").write_text(
            f"# Fixed HG deployment\n\nfrom {package_name} import HeatmapPredictor\n\n"
            "predictor = HeatmapPredictor.from_pretrained('/path/to/this/directory', device='cpu')\n"
            "result = predictor('/path/to/image.png')\n\n"
            "Model code imports normally. model.pt is a tensor-only state_dict loaded with weights_only=True.\n"
            "No training runtime, experiment directory, loss module or source-execution loader is needed.\n",
            encoding="utf-8")
        staged.replace(output)
    print(f"Exported fixed model package and weights: {output}", flush=True)
