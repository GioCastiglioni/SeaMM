"""Position, day-of-year and location encodings added to the frame tokens."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from seamm.constants import DAYS_PER_YEAR


def sincos_2d(h: int, w: int, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """Fixed 2-D sin-cos code [1, dim, h, w] (MoCo-v3); channels are [sin(r), cos(r), sin(c), cos(c)]."""
    if dim % 4:
        raise ValueError(f"2-D sin-cos positions need dim divisible by 4, got {dim}")
    q = dim // 4
    omega = 1.0 / temperature ** (torch.arange(q, dtype=torch.float32) / q)
    r, c = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                          indexing="ij")
    out_r = r.flatten()[:, None] * omega[None]
    out_c = c.flatten()[:, None] * omega[None]
    emb = torch.cat([out_r.sin(), out_r.cos(), out_c.sin(), out_c.cos()], dim=1)
    return emb.view(h, w, dim).permute(2, 0, 1).unsqueeze(0)


class SinCosPosition2D(nn.Module):
    """Sin-cos code built on a reference grid and bicubically resized to the actual grid."""

    def __init__(self, dim: int, ref_grid: tuple[int, int]):
        super().__init__()
        self.dim = dim
        self.ref_grid = (int(ref_grid[0]), int(ref_grid[1]))
        self.register_buffer("ref", sincos_2d(*self.ref_grid, dim), persistent=False)

    def forward(self, h: int, w: int) -> torch.Tensor:
        """[h * w, dim], row-major like `Tensor.flatten(2)` of a [.., h, w] map."""
        pe = self.ref
        if (h, w) != self.ref_grid:
            pe = F.interpolate(pe, size=(h, w), mode="bicubic", align_corners=False)
        return pe.flatten(2)[0].transpose(0, 1)


def harmonics(x: torch.Tensor, n: int) -> torch.Tensor:
    """[...] -> [..., 2n]: sin and cos of 2*pi*k*x for k = 1..n (period 1)."""
    k = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
    ang = 2 * math.pi * x.float().unsqueeze(-1) * k
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class DOYEncoding(nn.Module):
    """Day-of-year code: harmonics of the (hemisphere-shifted) doy -> Linear -> width.

    In training, `jitter_days` adds uniform noise in [-j, j] days per frame (independent per call,
    hence per view) and `dropout` zeroes the code of each frame with that probability.
    """

    def __init__(self, width: int, n_harmonics: int = 4, hemisphere_aware: bool = True,
                 jitter_days: float = 0.0, dropout: float = 0.0):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.hemisphere_aware = hemisphere_aware
        self.jitter_days = float(jitter_days)
        self.dropout = float(dropout)
        self.proj = nn.Linear(2 * n_harmonics, width)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, doy: torch.Tensor, lat_deg: torch.Tensor) -> torch.Tensor:
        """doy, lat_deg: [N] -> [N, width]. doy is the fraction (day_of_year - 1) / 365.25."""
        d = doy.float()
        if self.hemisphere_aware:
            d = d + 0.5 * (lat_deg < 0).float()
        if self.training and self.jitter_days > 0:
            d = d + (torch.rand_like(d) * 2 - 1) * self.jitter_days / DAYS_PER_YEAR
        emb = self.proj(harmonics(torch.remainder(d, 1.0), self.n_harmonics))
        if self.training and self.dropout > 0:
            emb = emb * (torch.rand(emb.shape[0], 1, device=emb.device) >= self.dropout).to(emb.dtype)
        return emb


class GeoEncoding(nn.Module):
    """Location code: harmonics of lat/360 and lon/360 -> Linear -> width (one vector per sample)."""

    def __init__(self, width: int, n_harmonics: int = 8, dropout: float = 0.0):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.dropout = float(dropout)
        self.proj = nn.Linear(4 * n_harmonics, width)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, lat_deg: torch.Tensor, lon_deg: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([harmonics(lat_deg / 360.0, self.n_harmonics),
                           harmonics(lon_deg / 360.0, self.n_harmonics)], dim=-1)
        emb = self.proj(feats)
        if self.training and self.dropout > 0:
            emb = emb * (torch.rand(emb.shape[0], 1, device=emb.device) >= self.dropout).to(emb.dtype)
        return emb


class LearnedEmbedding(nn.Module):
    """A table of `n` learned vectors (sensor or season identity), trunc-normal std 0.02."""

    def __init__(self, n: int, dim: int, std: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n, dim))
        nn.init.trunc_normal_(self.weight, std=std)

    def forward(self, idx=None) -> torch.Tensor:
        return self.weight if idx is None else self.weight[idx]
