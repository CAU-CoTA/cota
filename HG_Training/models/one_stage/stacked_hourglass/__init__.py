from .model import StackedHourglassHeatmaps
from .preprocessing import prepare_image, valid_mask


def resolve_configuration(values):
    return {"architecture": values["architecture"]}


def resolve_io(settings, values):
    if values["input_channels"] != 3 or values["image_mode"] != "RGB":
        raise ValueError("Stacked Hourglass expects RGB input")
    return dict(values, **settings["architecture"])


def create_model(settings):
    return StackedHourglassHeatmaps(settings)


def predict(model, image, valid=None):
    return model(image)


from .predictor import HeatmapPredictor
