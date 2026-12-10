"""Self-contained HRNet package for HG training, evaluation and export."""
from .model import HRNetW32
from .preprocessing import prepare_image, valid_mask


def resolve_configuration(values):
    architecture = dict(values["architecture"])
    for key in ("input_size", "output_size", "heatmap_channels"):
        if type(architecture[key]) is not int or architecture[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if architecture["input_size"] % 32:
        raise ValueError("HRNet input_size must be divisible by 32 to align its four branches")
    return {"architecture": architecture}


def resolve_io(settings, values):
    if values["input_channels"] != 3 or values["image_mode"] != "RGB":
        raise ValueError("HRNet-W32 requires RGB input")
    return dict(values, **settings["architecture"])


def create_model(settings):
    return HRNetW32(settings["architecture"])


def predict(model, image, valid=None):
    return model(image)


from .predictor import HeatmapPredictor
