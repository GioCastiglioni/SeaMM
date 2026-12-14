# Adapted from https://github.com/VMarsocci/pangaea-bench/blob/main/pangaea/encoders/terramind_encoder.py (TerraMind code: Apache-2.0, IBM TerraTorch / Apple 4M).
"""TerraMind v1 encoder (S2L2A + S1GRD patch embeddings, one transformer over both token sets); frozen reference."""

import logging
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from seamm.models.gfm.base import GFMEncoder, load_matching

# embed dim, depth, heads
SIZES = {"base": (768, 12, 12), "large": (1024, 24, 16)}
PATCH = 16
PRETRAIN_SIZE = 224
EMBED_KEYS = {"optical": "untok_sen2l2a@224", "sar": "untok_sen1grd@224"}
# TerraMind S2L2A channel order (terratorch PRETRAINED_BANDS): B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B11 B12 (no B10 in L2A)
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
CHANNELS = {"optical": len(S2_BANDS), "sar": len(S1_BANDS)}


def build_2d_sincos_posemb(h, w, embed_dim=1024, temperature=10000.0):
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
    pos_dim = embed_dim // 4
    omega = 1.0 / (temperature ** (torch.arange(pos_dim, dtype=torch.float32) / pos_dim))
    out_w = torch.einsum("n,d->nd", [grid_w.reshape(-1), omega])
    out_h = torch.einsum("n,d->nd", [grid_h.reshape(-1), omega])
    return torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], dim=1).unsqueeze(0)


class LayerNorm(nn.Module):
    """LayerNorm whose bias can be a fixed zero buffer (the checkpoint stores it)."""

    def __init__(self, normalized_shape: int, eps=1e-5, bias=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        if bias:
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
        else:
            self.register_buffer("bias", torch.zeros(normalized_shape))
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, eps=self.eps)


class GatedMlp(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = int(2 * (hidden_features or in_features) / 3)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)) * self.fc3(x))


class Attention(nn.Module):
    explicit_softmax = False  # True: the original's matmul + softmax instead of SDPA

    def __init__(self, dim, num_heads=8, qkv_bias=False, proj_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.explicit_softmax:
            attn = ((q @ k.transpose(-2, -1)) * (C // self.num_heads) ** -0.5).softmax(dim=-1)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        else:
            x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, norm_layer=LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=False, proj_bias=False)
        self.norm2 = norm_layer(dim)
        self.mlp = GatedMlp(dim, hidden_features=int(dim * mlp_ratio), bias=False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ImageEncoderEmbedding(nn.Module):
    """Patch projection + fixed 2D sin-cos positions + learned modality embedding (no bias, as TerraMind)."""

    def __init__(self, num_channels: int, patch_size: int, dim_tokens: int, image_size: int = PRETRAIN_SIZE):
        super().__init__()
        self.patch_size = patch_size
        self.dim_tokens = dim_tokens
        self.image_size = image_size
        grid = image_size // patch_size
        self.register_buffer("pos_emb", build_2d_sincos_posemb(grid, grid, dim_tokens))
        self.mod_emb = nn.Parameter(torch.zeros(1, 1, dim_tokens))
        nn.init.normal_(self.mod_emb, std=0.02)
        self.proj = nn.Linear(num_channels * patch_size * patch_size, dim_tokens, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        if H % p or W % p:
            raise ValueError(f"image size {H}x{W} must be divisible by the patch size {p}")
        tokens = self.proj(rearrange(x, "b d (nh ph) (nw pw) -> b (nh nw) (ph pw d)", ph=p, pw=p))
        pos_emb = self.pos_emb
        if (H, W) != (self.image_size, self.image_size):
            g = self.image_size // p
            pos_emb = pos_emb.reshape(1, g, g, self.dim_tokens).permute(0, 3, 1, 2)
            pos_emb = F.interpolate(pos_emb, size=(H // p, W // p), mode="bicubic", align_corners=False)
            pos_emb = pos_emb.permute(0, 2, 3, 1).reshape(1, -1, self.dim_tokens)
        return tokens + pos_emb + self.mod_emb


class TerraMind(GFMEncoder):
    """Single-date TerraMind v1. S2L2A and S1GRD tokens (whichever sensors are present) go through one
    transformer; per-modality tokens are averaged back to one [B, N, D] grid ("mean" merge, as PANGAEA).
    features: tokens after blocks `output_layers` as [B, D, H/16, W/16] (the last one after the final norm);
    modality_features: the same levels per sensor, without the merge; pooled: mean of the final normalised
    merged tokens."""

    def __init__(self, input_bands: dict, input_size: int = 224, weights: str | None = None, size: str = "base",
                 output_layers: list | None = None, neck_scales: list | None = (4, 2, 1, 0.5),
                 dim: int | None = None, depth: int | None = None, num_heads: int | None = None):
        super().__init__(input_bands, input_size, weights)
        if size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}, got {size!r}")
        d0, depth0, heads0 = SIZES[size]
        dim, depth, num_heads = dim or d0, depth or depth0, num_heads or heads0
        for s, bands in self.input_bands.items():
            expected = S2_BANDS if s == "optical" else S1_BANDS if s == "sar" else None
            if expected is None:
                raise ValueError(f"TerraMind reads optical and sar only, got sensor {s!r}")
            if bands != expected:
                raise ValueError(f"TerraMind needs {s} bands {expected} in this order, got {bands}")
        if input_size % PATCH:
            raise ValueError(f"input_size must be a multiple of {PATCH}, got {input_size}")
        if output_layers is None:  # relative depths of PANGAEA's large [7, 11, 15, 23] (1/3, 1/2, 2/3, 1)
            output_layers = [7, 11, 15, 23] if depth == 24 else [3, 5, 7, 11] if depth == 12 else None
        if output_layers is None:
            raise ValueError("output_layers must be given for a custom depth")
        output_layers = list(output_layers)
        if output_layers != sorted(set(output_layers)) or output_layers[0] < 0 or output_layers[-1] != depth - 1:
            raise ValueError(f"output_layers must be increasing and end at the last block {depth - 1}, got {output_layers}")
        self.size, self.width, self.depth = size, dim, depth
        self.output_layers = output_layers
        self.output_dims = [dim] * len(output_layers)
        self.neck_scales = list(neck_scales) if neck_scales is not None else None
        embeddings = {EMBED_KEYS[s]: ImageEncoderEmbedding(CHANNELS[s], PATCH, dim) for s in ("optical", "sar")
                      if s in self.input_bands}
        if not embeddings:
            raise ValueError("input_bands must contain optical and/or sar")
        self.encoder_embeddings = nn.ModuleDict(embeddings)
        norm_layer = partial(LayerNorm, eps=1e-6, bias=False)
        self.encoder = nn.ModuleList([Block(dim, num_heads, 4.0, norm_layer) for _ in range(depth)])
        self.encoder_norm = norm_layer(dim)
        self.init_weights()

    def _run(self, x: dict, layers) -> tuple:
        """Tokens of every sensor after `layers` [B, sum N_s, D], the sensors, their token counts and the grid."""
        frames = self.single_date(x)
        tokens, names = [], []
        for s in ("sar", "optical"):  # same token order as PANGAEA
            if s not in frames:
                continue
            if frames[s].shape[1] != CHANNELS[s]:
                raise ValueError(f"{s} has {frames[s].shape[1]} channels, TerraMind needs {CHANNELS[s]}")
            tokens.append(self.encoder_embeddings[EMBED_KEYS[s]](frames[s]))
            names.append(s)
        if not tokens:
            raise ValueError("x['frames'] has no optical or sar input")
        h = frames[names[0]].shape[-1]
        t = torch.cat(tokens, dim=1)
        out = []
        for i, block in enumerate(self.encoder):
            t = block(t)
            if i in layers:
                out.append(t)
        out[-1] = self.encoder_norm(t)
        return out, names, [tk.shape[1] for tk in tokens], h // PATCH

    def _encode(self, x: dict, layers) -> tuple:
        out, _, mods, g = self._run(x, layers)
        return [torch.stack(torch.split(o, mods, dim=1), dim=1).mean(dim=1) for o in out], g

    @staticmethod
    def _grid(o: torch.Tensor, g: int) -> torch.Tensor:
        return o.permute(0, 2, 1).reshape(o.shape[0], -1, g, g).contiguous()

    def features(self, x: dict) -> list:
        out, g = self._encode(x, self.output_layers)
        return [self._grid(o, g) for o in out]

    def modality_features(self, x: dict) -> dict:
        """{sensor: levels as in features} for every sensor of x, from one pass over all their tokens."""
        out, names, mods, g = self._run(x, self.output_layers)
        parts = [torch.split(o, mods, dim=1) for o in out]
        return {s: [self._grid(p[k], g) for p in parts] for k, s in enumerate(names)}

    def pooled(self, x: dict) -> torch.Tensor:
        out, _ = self._encode(x, [self.depth - 1])
        return out[-1].mean(dim=1)

    def load_pretrained(self, path: str, logger=None) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        wanted = tuple(f"encoder_embeddings.{k}." for k in self.encoder_embeddings) + ("encoder.", "encoder_norm.")
        state = {k: v for k, v in ckpt.items() if k.startswith(wanted)}
        skipped = sorted({k.split(".")[0] if not k.startswith("encoder_embeddings") else ".".join(k.split(".")[:2])
                          for k in ckpt if k not in state})
        (logger or logging.getLogger(__name__)).info(
            f"TerraMind: skipped {len(ckpt) - len(state)} checkpoint tensors (decoder, tokenizers, other modalities): {skipped}")
        return load_matching(self, state, path, logger)
