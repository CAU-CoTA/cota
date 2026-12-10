import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(), nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.ReLU(), nn.Conv2d(channels // 2, channels, 1),
        )

    def forward(self, x):
        return x + self.block(x)

class StripContext(nn.Module):
    """Residual row/column context. Zero-initialized output: identity at start."""
    def __init__(self, channels, kernel=5):
        super().__init__()
        hidden = channels // 2
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.local = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.row = nn.Conv2d(2 * hidden, hidden, (kernel, 1), padding=(kernel // 2, 0))
        self.col = nn.Conv2d(2 * hidden, hidden, (1, kernel), padding=(0, kernel // 2))
        self.out = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = F.relu(self.reduce(F.relu(x)))
        row = self.row(torch.cat([h.mean(3, keepdim=True), h.amax(3, keepdim=True)], 1))  # B,C,H,1
        col = self.col(torch.cat([h.mean(2, keepdim=True), h.amax(2, keepdim=True)], 1))  # B,C,1,W
        return x + self.out(F.relu(self.local(h) + row + col))

def position_encoding_2d(height, width, dim, device, dtype):
    yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    frequency = 1 / (10000 ** (torch.arange(dim // 4, device=device).float() / max(1, dim // 4 - 1)))
    xx = xx.flatten()[:, None] * frequency
    yy = yy.flatten()[:, None] * frequency
    return torch.cat((xx.sin(), xx.cos(), yy.sin(), yy.cos()), -1).unsqueeze(0).to(dtype)  # 1,HW,dim

class LatentAttention(nn.Module):
    """Pre-norm transformer layer over all HxW positions. Zero-initialized residual: identity at start.

    dim == channels: standard layer on the tokens (attention proj / FFN output zero-init).
    dim <  channels: light layer in a reduced space; zero-init 1x1 expand back to channels.
    """
    def __init__(self, channels, dim, heads, ffn_mult):
        super().__init__()
        self.heads, self.dim = heads, dim
        self.reduced = dim != channels
        self.reduce = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, dim)) if self.reduced else nn.Identity()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.GELU(), nn.Linear(ffn_mult * dim, dim))
        if self.reduced:
            self.expand = nn.Linear(dim, channels)
            last = (self.expand,)
        else:
            last = (self.proj, self.ffn[-1])
        for layer in last:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # B,HW,C
        h = self.reduce(tokens)
        a = self.norm1(h) + position_encoding_2d(height, width, self.dim, x.device, h.dtype)
        q, k, v = (t.reshape(batch, -1, self.heads, self.dim // self.heads).transpose(1, 2)
                   for t in self.qkv(a).chunk(3, -1))
        h = h + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        h = h + self.ffn(self.norm2(h))
        tokens = tokens + self.expand(h) if self.reduced else h
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)

class Encoder(nn.Module):
    def __init__(self, channels=256, intermediate=(64, 128), residual_blocks=2, downsample_residual_blocks=2,
                 context_blocks=2, context_kernel=5, attention_blocks=1, attention_dim=128,
                 attention_heads=4, attention_ffn_mult=2):
        super().__init__()
        first, second = intermediate
        self.net = nn.Sequential(
            nn.Conv2d(3, first, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(first, second, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(second, channels, 3, padding=1),
            *[ResidualBlock(channels) for _ in range(residual_blocks)], nn.ReLU(),
            nn.Conv2d(channels, channels, 4, stride=2, padding=1),
            *[ResidualBlock(channels) for _ in range(downsample_residual_blocks)],
            *[StripContext(channels, context_kernel) for _ in range(context_blocks)],
            *[LatentAttention(channels, attention_dim, attention_heads, attention_ffn_mult)
              for _ in range(attention_blocks)], nn.ReLU(),
        )

    def forward(self, image):
        return self.net(image)

class VectorQuantizer(nn.Module):
    """Gradient-trained VQ with training-only dead-code replacement.

    Replacement happens BEFORE embedding lookup/loss builds its autograd graph.
    Indices are recomputed after replacement so counts describe the returned codes.
    Usage ages, steps and replacement counts are persistent checkpoint buffers.
    This does not switch codebook optimization to EMA or reset Adam moments.
    """
    def __init__(self, num_codes, dim, chunk_size=1024,
                 warmup_steps=500, check_interval=100, unused_steps=500, max_fraction=0.05):
        super().__init__()
        self.embedding = nn.Embedding(num_codes, dim)
        nn.init.uniform_(self.embedding.weight, -1 / num_codes, 1 / num_codes)
        self.chunk_size = chunk_size
        self.warmup_steps = warmup_steps
        self.check_interval = check_interval
        self.unused_steps = unused_steps
        self.max_fraction = max_fraction
        self.register_buffer("training_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_used_step", torch.zeros(num_codes, dtype=torch.long))
        self.register_buffer("replacement_events", torch.zeros((), dtype=torch.long))
        self.register_buffer("total_replaced", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_replaced_count", torch.zeros((), dtype=torch.long))

    def lookup(self, indices):
        """BHW code indices -> BCHW features."""
        return self.embedding(indices).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def _nearest_indices(self, flat):
        codes = self.embedding.weight.float()
        norms = codes.square().sum(1)
        indices = []
        for part in flat.detach().float().split(self.chunk_size):
            distances = part.square().sum(1, keepdim=True) + norms - 2 * part @ codes.t()
            indices.append(distances.argmin(1))
        return torch.cat(indices)

    @torch.no_grad()
    def _replace_dead_codes(self, flat, indices):
        self.training_steps.add_(1)
        step = int(self.training_steps.item())
        self.last_replaced_count.zero_()
        self.last_used_step[indices.unique()] = step
        if step < self.warmup_steps or (step - self.warmup_steps) % self.check_interval:
            return False
        dead = torch.nonzero(step - self.last_used_step >= self.unused_steps,
                             as_tuple=False).flatten()
        # Floor enforces the fraction cap; a tiny codebook may have a zero budget.
        limit = min(int(self.embedding.num_embeddings * self.max_fraction),
                    dead.numel(), flat.shape[0])
        if limit == 0:
            return False
        # Oldest first; code index breaks ties deterministically.
        order = torch.argsort(self.last_used_step[dead], stable=True)
        dead = dead[order[:limit]]
        candidates = self._replacement_candidates(flat, indices, limit)
        self.embedding.weight.index_copy_(0, dead, candidates.to(self.embedding.weight.dtype))
        # Give each revived code a full unused window before it can expire again.
        self.last_used_step[dead] = step
        self.replacement_events.add_(1)
        self.total_replaced.add_(limit)
        self.last_replaced_count.fill_(limit)
        return True

    @torch.no_grad()
    def _replacement_candidates(self, flat, indices, limit):
        chosen = torch.randperm(flat.shape[0], device=flat.device)[:limit]
        return flat.detach()[chosen]

    def forward(self, z):
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, c)
        indices = self._nearest_indices(flat)
        # eval()/inference/validation do not change either codebook or policy state.
        if self.training and torch.is_grad_enabled():
            if self._replace_dead_codes(flat.detach(), indices):
                indices = self._nearest_indices(flat)
                with torch.no_grad():
                    self.last_used_step[indices.unique()] = self.training_steps
        indices = indices.reshape(b, h, w)
        quantized = self.lookup(indices)
        codebook_loss = F.mse_loss(quantized, z.detach())
        commitment_loss = F.mse_loss(z, quantized.detach())
        straight_through = z + (quantized - z).detach()
        counts = torch.bincount(indices.flatten(), minlength=self.embedding.num_embeddings).float()
        probs = counts / counts.sum()
        perplexity = (-(probs * probs.clamp_min(1e-10).log()).sum()).exp()
        return straight_through, {
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss, "indices": indices,
            "perplexity": perplexity, "code_counts": counts,
        }

class Decoder(nn.Module):
    def __init__(self, dim, channels, latent_size, output_size, width=256, min_width=32, residual_blocks=1,
                 context_blocks=1, context_kernel=5):
        super().__init__()
        layers = [nn.Conv2d(dim, width, 3, padding=1),
                  *[ResidualBlock(width) for _ in range(residual_blocks)],
                  *[StripContext(width, context_kernel) for _ in range(context_blocks)], nn.ReLU()]
        size = latent_size
        while size < output_size:
            next_width = max(min_width, width // 2)
            layers.extend([
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(width, next_width, 3, padding=1), nn.ReLU(),
            ])
            width, size = next_width, size * 2
        layers.append(nn.Conv2d(width, channels, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z).sigmoid()
