from .model import SegFormerB1Heatmaps
from .preprocessing import prepare_image, valid_mask


def resolve_configuration(values):
    return {"architecture": values["architecture"]}


def resolve_io(settings, values):
    if values["input_channels"] != 3 or values["image_mode"] != "RGB":
        raise ValueError("MiT-B1 expects RGB input")
    return dict(values, **settings["architecture"])


def create_model(settings):
    return SegFormerB1Heatmaps(settings)


def predict(model, image, valid=None):
    return model(image)


from .predictor import HeatmapPredictor
