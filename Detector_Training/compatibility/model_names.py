"""Read the model identifiers used before the experiment folders were renamed."""


# Each entry identifies the same tensor layout on both sides of the rename.
RENAMED = {
    "detectors.faster_rcnn_tiny:Detector": ("faster_rcnn_resnet_pruned", "RCNN", "detectors.faster_rcnn:Detector"),
    "detectors.deformable_detr_tiny:Detector": ("deformable_detr_resnet_pruned", "DETR", "detectors.deformable_detr:Detector"),
}
CURRENT_IDS = {builder: model_id for _, model_id, builder in RENAMED.values()}
LOADERS = {
    "weight_readers.pruned_rcnn:load": "weight_readers.rcnn:load",
    "weight_readers.pruned_deformable_detr:load": "weight_readers.deformable_detr:load",
}


def canonical_model(model):
    builder = model["builder"]
    if builder in RENAMED:
        previous_id, model_id, current_builder = RENAMED[builder]
        if model["id"] == previous_id:
            return dict(model, id=model_id, builder=current_builder)
        raise ValueError(f"Unexpected checkpoint model ID {model['id']!r} for {builder}")
    if builder in CURRENT_IDS and model["id"] != CURRENT_IDS[builder]:
        raise ValueError(f"Checkpoint architecture {model['id']!r} is incompatible with {CURRENT_IDS[builder]}")
    return model


def normalize_checkpoint(state):
    for identity in (state["identity"], state["contract"]["identity"]):
        identity["model"] = canonical_model(identity["model"])
    config = state.get("experiment_config", {})
    if "model" in config:
        config["model"] = canonical_model(config["model"])
    for init in (state.get("initialization", {}), config.get("initialization", {})):
        if init.get("loader") in LOADERS:
            init["loader"] = LOADERS[init["loader"]]
    return state
