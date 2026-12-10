from dataclasses import dataclass,asdict

@dataclass
class DegradedConfig:
    depth: int = 3
    heads: int = 8
    ffn_dim: int = 1024
    update_messenger: bool = True

    def validate(self, dim):
        if min(self.depth, self.heads, self.ffn_dim) < 1 or dim % self.heads or dim % 4:
            raise ValueError("Positive depth/heads/FFN required; embedding dim must divide into heads and 4")
