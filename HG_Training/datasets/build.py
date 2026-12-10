from .coco import CocoDataset
from .augmented import AugmentedDataset
from hgtraining.data import DocumentSource, digest


def resource_identity(contract, resources):
    expected = set(contract.get("augmentation", {}).get("resources", []))
    if set(resources) != expected:
        raise ValueError(f"Required resource keys: {sorted(expected)}")
    result = {}
    for name, path in resources.items():
        source = DocumentSource(path)
        result[name] = digest([[key, source.identity(key)] for key in sorted(source.members)])
    return result


def build_dataset(contract, path, annotations, *, training=False, resources=None, cache_dir=None, split=None):
    resources = resources or {}
    input_definition = contract["one_stage"] if contract["stage"] == "one_stage" else contract["clean"]
    clean = CocoDataset(path, annotations, contract["dataset_name"], contract["target"], contract["io"],
                        cache_dir, model_package=input_definition["package"], split=split)
    if contract["stage"] == "clean":
        return clean
    return AugmentedDataset(clean, contract["augmentation"], contract["training"]["seed"], not training, resources,
                            include_clean_image=contract["stage"] in ("degraded", "one_stage"))
