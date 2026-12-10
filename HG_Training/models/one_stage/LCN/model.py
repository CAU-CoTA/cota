from dataclasses import asdict
import torch
from torch import nn
from .configuration import ModelConfig, QuantizerConfig
from .layers import Encoder, VectorQuantizer, Decoder

class HeatmapGenerator(nn.Module):
    """clean_baseline VQ heatmap generator with a fixed local contrast normalization as the first encoder layer."""
    def __init__(self, config=None, quantizer=None):
        super().__init__()
        self.config = config or ModelConfig()
        self.quantizer_config = quantizer or QuantizerConfig()
        c = self.config
        self.encoder = Encoder(c.feature_dim, c.encoder_channels, c.encoder_residual_blocks,
                               c.downsample_residual_blocks, c.encoder_context_blocks, c.context_kernel,
                               c.lcn_sigma, c.lcn_eps)
        # Equivalent to flattening each feature patch and applying one shared Linear.
        self.patch_projection = nn.Conv2d(c.feature_dim, c.embedding_dim,
                                          c.patch_size, stride=c.patch_size)
        self.quantizer = VectorQuantizer(c.num_codes, c.embedding_dim,
                                         self.quantizer_config.distance_chunk_size,
                                         warmup_steps=self.quantizer_config.dead_code_warmup_steps,
                                         check_interval=self.quantizer_config.dead_code_check_interval,
                                         unused_steps=self.quantizer_config.dead_code_unused_steps,
                                         max_fraction=self.quantizer_config.dead_code_max_fraction)
        self.decoder = Decoder(c.embedding_dim, c.heatmap_channels,
                               c.input_size // (c.encoder_stride * c.patch_size), c.output_size,
                               c.decoder_width, c.decoder_min_width, c.decoder_residual_blocks,
                               c.decoder_context_blocks, c.context_kernel)

    def encode(self, image):
        if image.ndim != 4 or image.shape[1:] != (3, self.config.input_size, self.config.input_size):
            raise ValueError(f"Expected Bx3x{self.config.input_size}x{self.config.input_size}")
        return self.patch_projection(self.encoder(image))

    def decode_latent(self, latent):
        return self.decoder(latent)

    def decode_codes(self, indices):
        return self.decode_latent(self.quantizer.lookup(indices))

    def forward(self, image):
        latent = self.encode(image)
        quantized, result = self.quantizer(latent)
        result.update(heatmaps=self.decode_latent(quantized), latent=latent)
        return result

    def config_dict(self):
        return asdict(self.config)
