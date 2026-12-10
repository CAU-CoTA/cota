from dataclasses import dataclass, asdict

@dataclass
class ModelConfig:
    encoder_channels: tuple = (64, 128)
    encoder_residual_blocks: int = 2
    downsample_residual_blocks: int = 2
    encoder_stride: int = 8
    decoder_width: int = 256
    decoder_min_width: int = 32
    decoder_residual_blocks: int = 1
    input_size: int = 256
    output_size: int = 128
    heatmap_channels: int = 2
    feature_dim: int = 256
    patch_size: int = 1
    embedding_dim: int = 256
    num_codes: int = 2048

    # Global row/column context at the 32x32 latent grid.
    encoder_context_blocks: int = 2
    decoder_context_blocks: int = 1
    context_kernel: int = 5

    # IBN: InstanceNorm on the first ibn_ratio of channels after the first ibn_layers stride convs.
    # Removes per-page appearance statistics (brightness/contrast/colour). ibn_layers=0 disables.
    ibn_layers: int = 2
    ibn_ratio: float = 0.5

    def __post_init__(self):
        if self.ibn_layers not in (0, 1, 2):
            raise ValueError("ibn_layers must be 0, 1 or 2 (the two stem stride convs)")
        if not 0 < self.ibn_ratio <= 1:
            raise ValueError("ibn_ratio must be in (0,1]")
        if min(self.encoder_context_blocks, self.decoder_context_blocks) < 0:
            raise ValueError("Context block counts must be nonnegative")
        if self.context_kernel < 1 or self.context_kernel % 2 == 0:
            raise ValueError("context_kernel must be a positive odd integer")
        if len(self.encoder_channels) != 2 or any(type(c) is not int or c < 1 for c in self.encoder_channels):
            raise ValueError("This encoder expects two positive intermediate channel sizes")
        if min(self.encoder_residual_blocks, self.downsample_residual_blocks, self.decoder_residual_blocks) < 0 or min(self.decoder_width, self.decoder_min_width) < 2:
            raise ValueError("Residual counts must be nonnegative; decoder widths must be >= 2")
        for name in ("input_size", "output_size", "heatmap_channels", "feature_dim",
                     "patch_size", "embedding_dim", "num_codes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.feature_dim < 2:
            raise ValueError("feature_dim must be at least 2")
        if self.encoder_stride != 8:
            raise ValueError("This architecture implements encoder_stride=8")
        if self.input_size % (self.encoder_stride * self.patch_size):
            raise ValueError("input_size must be divisible by encoder_stride * patch_size")
        latent_size = self.input_size // (self.encoder_stride * self.patch_size)
        if self.output_size < latent_size or self.output_size % latent_size:
            raise ValueError("output_size must be a power-of-two multiple of latent size")
        factor = self.output_size // latent_size
        if factor & (factor - 1):
            raise ValueError("output_size must be a power-of-two multiple of latent size")

@dataclass
class QuantizerConfig:
    distance_chunk_size: int = 1024
    dead_code_warmup_steps: int = 500
    dead_code_check_interval: int = 100
    dead_code_unused_steps: int = 500
    dead_code_max_fraction: float = 0.05

    def __post_init__(self):
        for key in ("distance_chunk_size", "dead_code_check_interval", "dead_code_unused_steps"):
            if type(getattr(self,key)) is not int or getattr(self,key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.dead_code_warmup_steps) is not int or self.dead_code_warmup_steps < 0:
            raise ValueError("dead_code_warmup_steps must be nonnegative")
        if not 0 < self.dead_code_max_fraction <= 1:
            raise ValueError("dead_code_max_fraction must be in (0,1]")
