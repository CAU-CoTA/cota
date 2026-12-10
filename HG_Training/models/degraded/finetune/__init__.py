"""Fine-tuning package with no recovery module. Export embeds its exact clean generator as .clean."""
from dataclasses import asdict
from .configuration import FinetuneConfig
from .model import FinetuneGenerator
from .preprocessing import prepare_image, valid_mask


def resolve_configuration(values):
    return asdict(FinetuneConfig(**values))


def create_model(settings, generator=None):
    if generator is None:
        from .clean import create_model as create_clean
        generator = create_clean(settings["clean"])
    return FinetuneGenerator(generator, FinetuneConfig(**settings.get("recovery", {})))


def initialize(model, teacher):
    model.generator.load_state_dict(teacher.state_dict(), strict=True)


def predict(model, image, valid=None):
    return model(image, valid)


from .predictor import HeatmapPredictor
