from dataclasses import dataclass

@dataclass
class RecoveryConfig:
    depth: int = 3
    heads: int = 8
    ffn_dim: int = 1024
    dropout: float = 0.1

    def validate(self, dim):
        if min(self.depth, self.heads, self.ffn_dim) < 1:
            raise ValueError("depth, heads and ffn_dim must be positive")
        if dim % self.heads or dim % 4:
            raise ValueError("Embedding dim must divide into heads and 4 (2D position encoding)")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
