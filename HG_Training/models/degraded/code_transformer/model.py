from dataclasses import asdict
import torch
from torch import nn
from torch.nn import functional as F
from .configuration import RecoveryConfig
from .layers import CodeTransformer

class CodeTransformerGenerator(nn.Module):
    """Student encoder + global code-prediction Transformer on top of a pretrained clean VQ generator.

    The clean projection, codebook and decoder stay frozen, so predicted codes decode exactly like clean codes.
    Forward uses the hard (argmax) code; during training the heatmap loss reaches the Transformer through a
    straight-through softmax over the codebook (value = hard lookup, gradient = expected embedding).
    """
    def __init__(self, generator, recovery_config=None):
        super().__init__()
        self.config = generator.config
        self.recovery_config = recovery_config or RecoveryConfig()
        self.generator = generator
        token_stride = self.config.encoder_stride * self.config.patch_size
        if self.config.input_size % token_stride:
            raise ValueError("input_size must be divisible by encoder_stride * patch_size")
        side = self.config.input_size // token_stride
        self.transformer = CodeTransformer(self.config.embedding_dim, side, side,
                                           self.config.num_codes, self.recovery_config)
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
        latent = self.generator.encode(image)
        batch, dim, height, width = latent.shape
        valid_tokens = None
        if valid_mask is not None:
            valid_tokens = F.interpolate(valid_mask.float(), size=(height, width), mode="area").flatten(1) > 0
        logits = self.transformer(latent, valid_tokens)
        codes = logits.argmax(-1)
        codebook = self.generator.quantizer.embedding.weight
        recovered = F.embedding(codes, codebook)
        if self.training and torch.is_grad_enabled():
            soft = logits.softmax(-1).to(codebook.dtype) @ codebook
            recovered = recovered + soft - soft.detach()
        recovered = recovered.transpose(1, 2).reshape(batch, dim, height, width)
        return {"heatmaps": self.generator.decode_latent(recovered), "code_logits": logits,
                "codes": codes.reshape(batch, height, width), "latent": latent}

    def model_config_dict(self):
        return asdict(self.config)

    def recovery_config_dict(self):
        return asdict(self.recovery_config)
