from dataclasses import asdict
from torch import nn
from .configuration import FinetuneConfig


class FinetuneGenerator(nn.Module):
    """The pretrained clean generator itself, fine-tuned on degraded pages with no recovery module.

    Like the recovery models, the CNN encoder is trained while the patch projection, codebook and decoder
    stay frozen, so predictions are always decoded from clean codes; the only difference from them is that
    no module is added between the encoder and the quantizer.
    """
    def __init__(self, generator, finetune_config=None):
        super().__init__()
        self.config = generator.config
        self.finetune_config = finetune_config or FinetuneConfig()
        self.generator = generator
        for module in self.frozen_modules():
            module.requires_grad_(False)
            module.eval()

    def frozen_modules(self):
        return (self.generator.patch_projection, self.generator.quantizer, self.generator.decoder)

    def train(self, mode=True):
        super().train(mode)
        for module in self.frozen_modules():
            module.eval()
        return self

    def forward(self, image, valid_mask=None):
        return self.generator(image)

    def model_config_dict(self):
        return asdict(self.config)

    def finetune_config_dict(self):
        return asdict(self.finetune_config)
