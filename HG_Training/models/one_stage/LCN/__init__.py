"""Standalone inference package. No training/loss/evaluation dependencies."""
from dataclasses import asdict
from .configuration import ModelConfig, QuantizerConfig
from .model import HeatmapGenerator
from .preprocessing import prepare_image, valid_mask


def resolve_configuration(values):
    return {"architecture": asdict(ModelConfig(**values["architecture"])),
            "quantizer": asdict(QuantizerConfig(**values.get("quantizer", {})))}


def resolve_io(settings, values):
    io = dict(values)
    for key in ("input_size", "output_size", "heatmap_channels"):
        value = settings["architecture"][key]
        if key in io and io[key] != value:
            raise ValueError(f"Preprocessing conflicts with model {key}")
        io[key] = value
    if io["input_channels"] != 3 or io["image_mode"] != "RGB":
        raise ValueError("This model architecture requires RGB input")
    return io


def create_model(config, quantizer=None):
    # The full settings tree is the common API. The two-argument form is a convenience.
    if "architecture" in config:
        quantizer = config.get("quantizer", {})
        config = config["architecture"]
    return HeatmapGenerator(ModelConfig(**config), QuantizerConfig(**(quantizer or {})))


def predict(model, image, valid=None):
    return model(image)


from .predictor import HeatmapPredictor
