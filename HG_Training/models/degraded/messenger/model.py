from dataclasses import asdict
import json
import torch
from torch import nn
from torch.nn import functional as F
from .configuration import DegradedConfig
from .layers import MessengerTransformer

class OcclusionHeatmapGenerator(nn.Module):
    """Finetune CNN encoder + degraded model; preserve projection, codebook and decoder."""
    def __init__(self, generator, degraded_config=None):
        super().__init__()
        self.config = generator.config
        self.degraded_config = degraded_config or DegradedConfig(ffn_dim=2 * self.config.embedding_dim)
        self.generator = generator
        # Clean generators without encoder_stride downsample by 4.
        # Keep the token grid consistent with the checkpoint-defined encoder.
        stride = getattr(self.config, "encoder_stride", 4)
        token_stride = stride * self.config.patch_size
        if stride <= 0 or self.config.input_size % token_stride:
            raise ValueError("input_size must be divisible by encoder_stride * patch_size")
        side = self.config.input_size // token_stride
        self.transformer = MessengerTransformer(self.config.embedding_dim, side, side,
                                                self.config.num_codes, self.degraded_config)
        for module in (self.generator.patch_projection, self.generator.quantizer, self.generator.decoder):
            module.requires_grad_(False)
            module.eval()

    def train(self, mode=True):
        super().train(mode)
        for module in (self.generator.patch_projection, self.generator.quantizer, self.generator.decoder):
            module.eval()
        return self

    def initialize_clean(self, clean_state):
        if json.loads(json.dumps(clean_state["model_config"])) != json.loads(json.dumps(asdict(self.config))):
            raise ValueError("Clean checkpoint model configuration differs")
        self.generator.load_state_dict(clean_state["model"], strict=True)

    def forward(self, image, valid_mask=None, return_attention=False):
        latent = self.generator.encode(image)
        batch, _, height, width = latent.shape
        valid_tokens = None
        if valid_mask is not None:
            valid_tokens = F.interpolate(valid_mask.float(), size=(height, width), mode="area").flatten(1) > 0
        result = self.transformer(latent, valid_tokens, return_attention)
        regular_codes = result["regular_logits"].argmax(-1).reshape(batch, height, width)
        messenger_codes = result["messenger_logits"].argmax(-1).reshape(batch, height, width)
        regular = self.generator.quantizer.lookup(regular_codes)
        messenger = self.generator.quantizer.lookup(messenger_codes)
        recovered = (1 - result["alpha"]) * regular + result["alpha"] * messenger
        result.update(heatmaps=self.generator.decode_latent(recovered),
                      regular_codes=regular_codes, messenger_codes=messenger_codes)
        return result

    def model_config_dict(self):
        return asdict(self.config)

    def degraded_config_dict(self):
        return asdict(self.degraded_config)
