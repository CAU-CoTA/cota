import torch
from torch import nn
from torch.nn import functional as F

def masked_attention(logits, blocked):
    """Hard exclusion before softmax; even entirely masked rows remain finite."""
    blocked = blocked.expand_as(logits)
    scores = logits.masked_fill(blocked, -torch.inf)
    scores = scores.masked_fill(blocked.all(-1, keepdim=True), 0)
    return scores.softmax(-1).masked_fill(blocked, 0)

def position_encoding(height, width, dim):
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    frequency = 1 / (10000 ** (torch.arange(dim // 4).float() / max(1, dim // 4 - 1)))
    xx = xx.flatten()[:, None] * frequency
    yy = yy.flatten()[:, None] * frequency
    return torch.cat((xx.sin(), xx.cos(), yy.sin(), yy.cos()), -1).unsqueeze(0)

class MessengerBlock(nn.Module):
    def __init__(self, dim, heads, ffn_dim):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.messenger_q = nn.Linear(dim, dim, bias=False)
        self.attention_output = nn.Linear(dim, dim, bias=False)
        # Like the original, the two branches share the FFN and output projection.
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, ffn_dim),
                                 nn.GELU(), nn.Linear(ffn_dim, dim))
        self.occlusion_head = nn.Linear(dim, 1)

    def split_heads(self, tensor):
        batch, count, _ = tensor.shape
        return tensor.reshape(batch, count, self.heads, self.head_dim).transpose(1, 2)

    def join_heads(self, tensor):
        return tensor.transpose(1, 2).flatten(2)

    def forward(self, tokens, messenger, previous_alpha=None, valid_tokens=None, comparison_norm=None):
        batch, count, _ = tokens.shape
        normalized = self.attention_norm(tokens)
        q, k, v = [self.split_heads(item) for item in self.qkv(normalized).chunk(3, -1)]
        mq = self.split_heads(self.messenger_q(self.attention_norm(messenger)))
        scale = self.head_dim ** -0.5
        if valid_tokens is None:
            valid_tokens = torch.ones(batch, count, device=tokens.device, dtype=torch.bool)
        invalid_keys = ~valid_tokens[:, None, None, :]
        self_weights = masked_attention((q @ k.transpose(-2, -1)) * scale, invalid_keys)
        cross_scores = (mq @ k.transpose(-2, -1)) * scale
        if previous_alpha is not None:
            # Preserve the original degraded model's score modulation by source-patch alpha.
            cross_scores = cross_scores * (1 - previous_alpha[:, None, None, :])
        diagonal = torch.eye(count, device=tokens.device, dtype=torch.bool)[None, None]
        cross_weights = masked_attention(cross_scores, invalid_keys | diagonal)
        tokens = tokens + self.attention_output(self.join_heads(self_weights @ v))
        tokens = tokens + self.ffn(tokens)
        recovered = self.attention_output(self.join_heads(cross_weights @ v))
        recovered = recovered + self.ffn(recovered)
        x = comparison_norm(tokens) if comparison_norm is not None else F.layer_norm(tokens, (tokens.shape[-1],))
        m = comparison_norm(recovered) if comparison_norm is not None else F.layer_norm(recovered, (recovered.shape[-1],))
        alpha = self.occlusion_head((x - m).square()).sigmoid().squeeze(-1)
        alpha = alpha.masked_fill(~valid_tokens, 0)
        return tokens, recovered, alpha, cross_weights

class MessengerTransformer(nn.Module):
    def __init__(self, dim, height, width, num_codes, config):
        super().__init__()
        config.validate(dim)
        self.config = config
        self.height, self.width = height, width
        self.register_buffer("position", position_encoding(height, width, dim), persistent=False)
        self.token_embedding = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.messenger = nn.Parameter(torch.empty(1, height * width, dim))
        nn.init.normal_(self.messenger, std=1.0)
        self.blocks = nn.ModuleList([MessengerBlock(dim, config.heads, config.ffn_dim)
                                     for _ in range(config.depth)])
        self.output_norm = nn.LayerNorm(dim)
        self.code_head = nn.Linear(dim, num_codes)

    def forward(self, latent, valid_tokens=None, return_attention=False):
        batch, _, height, width = latent.shape
        if (height, width) != (self.height, self.width):
            raise ValueError("Latent spatial shape differs from pretrained HG")
        tokens = self.token_embedding(latent.flatten(2).transpose(1, 2)) + self.position.to(dtype=latent.dtype)
        initial = self.messenger.expand(batch, -1, -1)
        messenger, alpha = initial, None
        for block in self.blocks:
            tokens, recovered, alpha, attention = block(tokens, messenger, alpha, valid_tokens,
                                                       comparison_norm=self.output_norm)
            messenger = recovered if self.config.update_messenger else initial
        result = {
            "regular_logits": self.code_head(self.output_norm(tokens)),
            "messenger_logits": self.code_head(self.output_norm(recovered)),
            "alpha": alpha.reshape(batch, 1, height, width),
        }
        if return_attention:
            result["messenger_attention"] = attention
        return result
