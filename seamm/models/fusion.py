"""Fusion transformer (CLS token, key padding, intermediate outputs) and the attention slot pooling."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from seamm.utils.softmax import softmax

# width, depth, heads
PRESETS = {"vit_t": (192, 12, 3), "vit_s": (384, 12, 6), "vit_b": (768, 12, 12)}


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


def _activation(name: str) -> nn.Module:
    if name == "quick_gelu":
        return QuickGELU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation {name!r}")


class Attention(nn.Module):
    """Multi-head self-attention on [B, N, D] through `scaled_dot_product_attention`."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f"width {dim} is not divisible by {heads} heads")
        self.heads = heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """attn_mask: bool, broadcastable to [B, heads, N, N], True = attend."""
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-LN transformer block: x + attn(ln_1(x)); x + mlp(ln_2(x))."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 act: str = "gelu"):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.ln_2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(dim, hidden)), ("act", _activation(act)), ("c_proj", nn.Linear(hidden, dim)),
        ]))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), attn_mask)
        return x + self.mlp(self.ln_2(x))


def init_vit_(module: nn.Module) -> None:
    """timm-style init: trunc-normal(0.02) Linear weights, zero biases."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class FusionTransformer(nn.Module):
    """CLS token + pre-LN blocks + final LayerNorm over a token sequence.

    `preset` sets width/depth/heads; `width`, `depth`, `heads` override it. CLIP-style init.
    """

    def __init__(self, preset: str = "vit_s", width: int | None = None, depth: int | None = None,
                 heads: int | None = None, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 act: str = "quick_gelu", grad_checkpointing: bool = False):
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"preset must be one of {list(PRESETS)}, got {preset!r}")
        p_width, p_depth, p_heads = PRESETS[preset]
        self.width = int(width or p_width)
        self.depth = int(depth or p_depth)
        self.heads = int(heads or p_heads)
        self.grad_checkpointing = grad_checkpointing
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.width))
        self.blocks = nn.ModuleList([Block(self.width, self.heads, mlp_ratio, dropout, act)
                                     for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.width)
        self.initialize()

    def initialize(self) -> None:
        proj_std = (self.width ** -0.5) * ((2 * self.depth) ** -0.5)
        attn_std = self.width ** -0.5
        fc_std = (2 * self.width) ** -0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.qkv.weight, std=attn_std)
            nn.init.zeros_(block.attn.qkv.bias)
            nn.init.normal_(block.attn.proj.weight, std=proj_std)
            nn.init.zeros_(block.attn.proj.bias)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

    def default_layers(self, n: int = 4) -> list[int]:
        """`n` evenly spaced block indices ending at the last one, e.g. [2, 5, 8, 11] for depth 12;
        with fewer blocks than `n`, every block once and then the last one repeated."""
        if self.depth >= n:
            return [round((i + 1) * self.depth / n) - 1 for i in range(n)]
        return list(range(self.depth)) + [self.depth - 1] * (n - self.depth)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None,
                return_layers=None):
        """x: [B, N, D]; key_padding_mask: [B, N] bool, True = ignored (the CLS key never is).

        Returns (final-normed [B, 1 + N, D], [final-norm applied to the output of each block in
        `return_layers`]).
        """
        B = x.shape[0]
        x = torch.cat([self.cls_token.expand(B, -1, -1).to(x.dtype), x], dim=1)
        attn_mask = None
        if key_padding_mask is not None and bool(key_padding_mask.any()):
            keep = torch.cat([key_padding_mask.new_ones(B, 1), ~key_padding_mask], dim=1)
            attn_mask = keep[:, None, None, :]
        wanted = set(return_layers or ())
        saved = {}
        use_ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        for i, block in enumerate(self.blocks):
            x = checkpoint(block, x, attn_mask, use_reentrant=False) if use_ckpt else block(x, attn_mask)
            if i in wanted:
                saved[i] = self.norm(x)
        return self.norm(x), [saved[i] for i in (return_layers or ())]

    @staticmethod
    def pool(out: torch.Tensor, key_padding_mask: torch.Tensor | None, mode: str = "cls") -> torch.Tensor:
        """[B, 1 + N, D] -> [B, D]. `mean` averages the non-padded tokens (CLS excluded) and falls
        back to the CLS output for a row without any."""
        if mode == "cls":
            return out[:, 0]
        if mode != "mean":
            raise ValueError(f"pool must be 'cls' or 'mean', got {mode!r}")
        tokens = out[:, 1:]
        if key_padding_mask is None:
            return tokens.mean(1)
        w = (~key_padding_mask).to(tokens.dtype).unsqueeze(-1)
        count = w.sum(1)
        mean = (tokens * w).sum(1) / count.clamp(min=1)
        return torch.where(count > 0, mean, out[:, 0])


class AttentionSlotPool(nn.Module):
    """Pools the frames of one slot per token position with a learned query that starts at zero,
    so it is exactly the mean at init. Values are the tokens themselves (no projection)."""

    def __init__(self, dim: int, heads: int = 1):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by {heads} heads")
        self.heads = heads
        self.query = nn.Parameter(torch.zeros(heads, dim // heads))
        self.key = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x: [M, F, L, D] frames of M slots; valid: [M, F] bool with >= 1 True per row -> [M, L, D]."""
        M, Fr, L, D = x.shape
        H, Dh = self.heads, D // self.heads
        k = self.key(x).view(M, Fr, L, H, Dh)
        scores = torch.einsum("mflhd,hd->mlhf", k, self.query.to(k.dtype)) * Dh ** -0.5
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        attn = softmax(scores.float(), -1).to(x.dtype)
        return torch.einsum("mlhf,mflhd->mlhd", attn, x.view(M, Fr, L, H, Dh)).reshape(M, L, D)
