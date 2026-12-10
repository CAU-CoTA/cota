import torch
from torch import nn
from torch.nn import functional as F

def position_encoding(height, width, dim):
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    frequency = 1 / (10000 ** (torch.arange(dim // 4).float() / max(1, dim // 4 - 1)))
    xx = xx.flatten()[:, None] * frequency
    yy = yy.flatten()[:, None] * frequency
    return torch.cat((xx.sin(), xx.cos(), yy.sin(), yy.cos()), -1).unsqueeze(0)  # 1,HW,dim

class TransformerBlock(nn.Module):
    """Pre-norm self-attention block; invalid (letterbox padding) tokens are excluded as keys."""
    def __init__(self, dim, heads, ffn_dim, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask=None):
        batch, count, dim = x.shape
        q, k, v = (t.reshape(batch, count, self.heads, dim // self.heads).transpose(1, 2)
                   for t in self.qkv(self.norm1(x)).chunk(3, -1))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask,
                                                  dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(attended.transpose(1, 2).flatten(2)))
        return x + self.drop(self.ffn(self.norm2(x)))

class CodeTransformer(nn.Module):
    """Predicts, for every latent token, the clean codebook index from the whole page's context."""
    def __init__(self, dim, height, width, num_codes, config):
        super().__init__()
        config.validate(dim)
        self.height, self.width = height, width
        self.register_buffer("position", position_encoding(height, width, dim), persistent=False)
        self.embed = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([TransformerBlock(dim, config.heads, config.ffn_dim, config.dropout)
                                     for _ in range(config.depth)])
        self.norm = nn.LayerNorm(dim)
        self.code_head = nn.Linear(dim, num_codes)

    def forward(self, latent, valid_tokens=None):
        batch, _, height, width = latent.shape
        if (height, width) != (self.height, self.width):
            raise ValueError("Latent spatial shape differs from the pretrained generator")
        tokens = self.embed(latent.flatten(2).transpose(1, 2)) + self.position.to(latent.dtype)
        key_mask = None if valid_tokens is None else valid_tokens[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, key_mask)
        return self.code_head(self.norm(tokens))  # B,HW,num_codes
