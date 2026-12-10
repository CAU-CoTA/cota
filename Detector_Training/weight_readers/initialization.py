"""Initialize a new training stage using its selected source of weights."""
from training import checkpoints
from training.experiment import entry_point


def official(model, config, *, identity, parent_checkpoint):
    entry_point(config["loader"])(model, config)
    return dict(config)


def parent(model, config, *, identity, parent_checkpoint):
    if not parent_checkpoint:
        raise ValueError("Set parent_checkpoint for this stage")
    saved = checkpoints.read(parent_checkpoint)
    previous = saved["identity"]
    same_model = all(previous["model"][key] == identity["model"][key] for key in ("id", "builder"))
    if not same_model or previous["classes"] != identity["classes"] or saved["contract"]["stage"] != config["stage"]:
        raise ValueError(f"Expected the same detector and class order from stage {config['stage']}")
    model.load_state_dict(saved["state_dict"], strict=True)
    return dict(config, source=str(parent_checkpoint), parent_epoch=saved["epoch"])
