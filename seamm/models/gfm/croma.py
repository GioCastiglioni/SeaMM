# Adapted from https://github.com/antofuller/CROMA and https://github.com/VMarsocci/pangaea-bench (MIT).
"""CROMA on one date: SAR ViT and optical ViT feed a cross-attention encoder (joint), or one ViT alone."""

import itertools
import math

import torch
import torch.nn as nn
from einops import rearrange
from torch import einsum

from seamm.models.gfm.base import GFMEncoder, load_matching

SIZES = {  # embed dim, optical ViT depth (SAR ViT and cross encoder use half of it)
    "base": (768, 12),
    "large": (1024, 24),
}
PATCH = 8
HEADS = 16
CKPT_PREFIX = {"s1_encoder": "s1_encoder", "s2_encoder": "s2_encoder", "joint_encoder": "cross_encoder"}


def relative_layers(depth: int) -> list[int]:
    """Blocks at relative depths 1/3, 1/2, 2/3 and 1 (PANGAEA's [3, 5, 7, 11] for 12 blocks)."""
    return [depth // 3 - 1, depth // 2 - 1, 2 * depth // 3 - 1, depth - 1]


def get_2dalibi(num_heads, num_patches):
    points = list(itertools.product(range(int(math.sqrt(num_patches))), range(int(math.sqrt(num_patches)))))

    def get_slopes(n):
        def get_slopes_power_of_2(n):
            start = 2 ** (-(2 ** -(math.log2(n) - 3)))
            ratio = start
            return [start * ratio**i for i in range(n)]

        if math.log2(n).is_integer():
            return get_slopes_power_of_2(n)
        closest_power_of_2 = 2 ** math.floor(math.log2(n))
        return get_slopes_power_of_2(closest_power_of_2) + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]

    slopes = torch.Tensor(get_slopes(num_heads)).unsqueeze(1)
    idxs = []
    for p1 in points:
        for p2 in points:
            dist = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
            idxs.append(dist * slopes * -1)
    return torch.cat(idxs, dim=1).view(1, num_heads, num_patches, num_patches)


class FFN(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        self.net = nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(inner_dim, dim))
        self.input_norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.net(self.input_norm(x))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        assert dim % num_heads == 0, "dim must be evenly divisible by num_heads"
        self.scale = (dim // num_heads) ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, relative_position_bias):
        x = self.input_norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))
        scores = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale + relative_position_bias
        attn = self.dropout(scores.softmax(dim=-1))
        out = rearrange(einsum("b h i j, b h j d -> b h i d", attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        assert dim % num_heads == 0, "dim must be evenly divisible by num_heads"
        self.scale = (dim // num_heads) ** -0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context, relative_position_bias):
        x = self.input_norm(x)
        context = self.input_norm(context)  # the same norm for both streams, as in the original
        q, k, v = self.to_q(x), self.to_k(context), self.to_v(context)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))
        scores = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale + relative_position_bias
        attn = self.dropout(scores.softmax(dim=-1))
        out = rearrange(einsum("b h i j, b h j d -> b h i d", attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)


class BaseTransformer(nn.Module):
    def __init__(self, dim, depth, num_heads=8, attn_dropout=0.0, ff_dropout=0.0, ff_mult=4):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.ModuleList([Attention(dim, num_heads, attn_dropout), FFN(dim, ff_mult, ff_dropout)]) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, relative_position_bias, output_layers=None):
        """As BaseTransformerCrossAttn.forward."""
        output = []
        for i, (self_attn, ffn) in enumerate(self.layers):
            x = self_attn(x, relative_position_bias) + x
            x = ffn(x) + x
            if output_layers is not None and i in output_layers:
                output.append(x)
        if output_layers is None:
            return self.norm_out(x)
        output[-1] = self.norm_out(output[-1])
        return output


class BaseTransformerCrossAttn(nn.Module):
    def __init__(self, dim, depth, num_heads=8, attn_dropout=0.0, ff_dropout=0.0, ff_mult=4):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList([Attention(dim, num_heads, attn_dropout), CrossAttention(dim, num_heads, attn_dropout),
                               FFN(dim, ff_mult, ff_dropout)])
                for _ in range(depth)
            ]
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, context, relative_position_bias, output_layers=None):
        """output_layers None: final normalised tokens. Otherwise a list of the tokens after each listed
        layer; as in the original, norm_out is applied to the last element of the list."""
        output = []
        for i, (self_attn, cross_attn, ffn) in enumerate(self.layers):
            x = self_attn(x, relative_position_bias) + x
            x = cross_attn(x, context, relative_position_bias) + x
            x = ffn(x) + x
            if output_layers is not None and i in output_layers:
                output.append(x)
        if output_layers is None:
            return self.norm_out(x)
        output[-1] = self.norm_out(output[-1])
        return output


class ViT(nn.Module):
    def __init__(self, dim, depth, in_channels):
        super().__init__()
        self.linear_input = nn.Linear(PATCH * PATCH * in_channels, dim)
        self.transformer = BaseTransformer(dim=dim, depth=depth, num_heads=HEADS)

    def forward(self, imgs, attn_bias, output_layers=None):
        x = rearrange(imgs, "b c (h i) (w j) -> b (h w) (c i j)", i=PATCH, j=PATCH)
        return self.transformer(self.linear_input(x), attn_bias, output_layers)


class CROMA(GFMEncoder):
    """The encoders follow input_bands: optical + sar -> both ViTs and the cross encoder (joint); optical or
    sar alone -> that ViT only (PANGAEA's croma_optical / croma_sar). features: tokens of the last encoder at
    `output_layers` as [B, C, H/8, W/8]; pooled: mean of its final tokens."""

    def __init__(self, input_bands: dict, input_size: int = 120, weights: str | None = None, size: str = "base",
                 output_layers: list | None = None, neck_scales: list | None = (4, 2, 1, 0.5)):
        super().__init__(input_bands, input_size, weights)
        if size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}, got {size!r}")
        bands = self.input_bands
        if not bands or set(bands) - {"optical", "sar"}:
            raise ValueError(f"CROMA input_bands must be optical and/or sar, got {sorted(bands)}")
        if "optical" in bands and len(bands["optical"]) != 12:
            raise ValueError("CROMA optical input_bands must be the 12 S2 bands")
        if "sar" in bands and list(bands["sar"]) != ["VV", "VH"]:
            raise ValueError("CROMA sar input_bands must be [VV, VH]")
        if input_size % PATCH:
            raise ValueError(f"input_size must be a multiple of {PATCH}, got {input_size}")
        self.size = size
        self.mode = "joint" if len(bands) == 2 else next(iter(bands))
        self.width, depth = SIZES[size]
        if "sar" in bands:
            self.s1_encoder = ViT(self.width, depth // 2, in_channels=2)
        if "optical" in bands:
            self.s2_encoder = ViT(self.width, depth, in_channels=12)
        if self.mode == "joint":
            self.cross_encoder = BaseTransformerCrossAttn(self.width, depth // 2, num_heads=HEADS)
        self.depth = depth if self.mode == "optical" else depth // 2
        output_layers = relative_layers(self.depth) if output_layers is None else list(output_layers)
        if output_layers != sorted(set(output_layers)) or not 0 <= output_layers[0] or output_layers[-1] >= self.depth:
            raise ValueError(f"output_layers must be increasing indices below {self.depth}, got {output_layers}")
        self.output_layers = output_layers
        self.output_dims = [self.width] * len(output_layers)
        self.neck_scales = list(neck_scales) if neck_scales is not None else None
        self._bias_cache = {}
        self.init_weights()

    def _attn_bias(self, grid: int, device, dtype):
        key = (grid, device, dtype)
        if key not in self._bias_cache:
            self._bias_cache[key] = get_2dalibi(HEADS, grid * grid).to(device=device, dtype=dtype)
        return self._bias_cache[key]

    def _encode(self, x: dict, output_layers):
        frames = self.single_date(x)
        missing = [s for s in self.input_bands if s not in frames]
        if missing:
            raise ValueError(f"CROMA ({self.mode}) needs {' and '.join(self.input_bands)} at the same date, "
                             f"missing {missing}")
        sizes = {tuple(f.shape[-2:]) for f in frames.values()}
        h, w = next(iter(sizes))
        if len(sizes) > 1 or h != w or h % PATCH:
            raise ValueError(f"CROMA needs square images with a side multiple of {PATCH}, got {sorted(sizes)}")
        ref = next(iter(frames.values()))
        bias = self._attn_bias(h // PATCH, ref.device, ref.dtype)
        if self.mode == "optical":
            out = self.s2_encoder(frames["optical"], bias, output_layers)
        elif self.mode == "sar":
            out = self.s1_encoder(frames["sar"], bias, output_layers)
        else:
            out = self.cross_encoder(self.s1_encoder(frames["sar"], bias), self.s2_encoder(frames["optical"], bias),
                                     bias, output_layers)
        return out, h // PATCH

    def features(self, x: dict) -> list:
        out, g = self._encode(x, self.output_layers)
        return [t.permute(0, 2, 1).reshape(t.shape[0], -1, g, g).contiguous() for t in out]

    def pooled(self, x: dict) -> torch.Tensor:
        tokens, _ = self._encode(x, None)
        return tokens.mean(dim=1)

    def load_pretrained(self, path: str, logger=None) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = {f"{CKPT_PREFIX[p]}.{k}": v for p, sub in ckpt.items()
                 if p in CKPT_PREFIX and hasattr(self, CKPT_PREFIX[p]) for k, v in sub.items()}
        return load_matching(self, state, path, logger)
