# Adapted from https://github.com/IGNF/MAESTRO (maestro/layers/embed.py, maestro/layers/utils.py, Apache-2.0).
"""MAESTRO patch embedding and the sin-cos position and date encodings (functions kept as in the original)."""

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


class PatchifyBands(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.patch_size = patch_size
        self.conv = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.GroupNorm(1, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        _, D, _, _, _ = x.shape
        x = rearrange(x, "b d c h w -> (b d) c h w")
        x = self.norm(self.conv(x))
        return rearrange(x, "(b d) c h w -> b d (h w) c", d=D)


class Patchify(nn.Module):
    """One band group (all the bands of a sensor); the module path patchify_bands.0 is the checkpoint's."""

    def __init__(self, bands: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.patchify_bands = nn.ModuleList([PatchifyBands(bands, embed_dim, patch_size)])

    def forward(self, x: Tensor) -> Tensor:
        return self.patchify_bands[0](x)


def reshape_encoding(encoding: Tensor, grid_size: int) -> Tensor:
    """Average a position / date encoding over blocks so that it covers a grid_size x grid_size token grid."""
    encoding = encoding.reshape((1,) * (5 - encoding.ndim) + encoding.shape)
    encoding = encoding.expand(
        (*encoding.shape[:-3], max(grid_size, encoding.shape[-3]), max(grid_size, encoding.shape[-2]), encoding.shape[-1])
    )
    if encoding.shape[-3] % grid_size:
        B = encoding.shape[0]
        resize = grid_size * round(encoding.shape[-3] / float(grid_size))
        encoding = rearrange(encoding, "b d h w c -> (b d) c h w")
        encoding = F.interpolate(encoding, (resize,) * 2, mode="bilinear")
        encoding = rearrange(encoding, "(b d) c h w -> b d h w c", b=B)
    encoding = encoding.unflatten(-3, (grid_size, -1))
    encoding = encoding.unflatten(-2, (grid_size, -1))
    return encoding.mean(dim=(-2, -4)).flatten(-3, -2)


def encode_dates(dates: Tensor, ref_date: Tensor, dim: int, date_dim: int, fac_date_enc: float, grid_size: int,
                 len_bands: int = 1) -> Tensor:
    """Date encoding [B, D, grid_size**2, dim] from (year, day of year, hour) and a reference date."""
    dates = dates.reshape(dates.shape + (1,) * (5 - dates.ndim))
    ref_date = ref_date.reshape(ref_date.shape + (1,) * (5 - ref_date.ndim))

    year = dates[:, :, 0]
    doy = dates[:, :, 1] / 365.25
    hour = dates[:, :, 2] / 24.0
    year_ref = ref_date[:, :, 0]
    doy_ref = ref_date[:, :, 1] / 365.25
    diff = (year + doy) - (year_ref + doy_ref)

    doy = 2 * np.pi * doy
    hour = 2 * np.pi * hour
    date_encoding = torch.stack([diff, torch.sin(doy), torch.cos(doy), torch.sin(hour), torch.cos(hour)], dim=-1)
    date_encoding = reshape_encoding(date_encoding, grid_size=grid_size)
    date_encoding *= fac_date_enc

    diff, date_encoding = torch.split(date_encoding, [1, 4], dim=-1)
    pad_zeros = torch.zeros_like(diff).expand(-1, -1, -1, dim - date_dim)
    pad_diff = diff.expand(-1, -1, -1, date_dim - 4)
    date_encoding = torch.cat([pad_zeros, pad_diff, date_encoding], dim=-1)
    if len_bands == 1:
        return date_encoding
    date_encoding = date_encoding.unflatten(1, (1, -1)).expand(-1, len_bands, -1, -1, -1)
    return date_encoding.flatten(1, 2)


def posemb_sincos_2d(h: int, w: int, dim: int, date_dim: int, temperature: int = 10000) -> Tensor:
    """2-D sin-cos position encoding [h, w, dim]; the last date_dim channels are zero (reserved for dates)."""
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    if dim % 4 or date_dim % 4:
        raise ValueError(f"Invalid embedding dimensions {dim}, {date_dim}. Expected multiples of 4")
    omega = torch.arange((dim - date_dim) // 4) / ((dim - date_dim) // 4 - 1)
    omega = 1.0 / (temperature**omega)
    y = y[:, :, None] * omega[None, None, :]
    x = x[:, :, None] * omega[None, None, :]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos(), torch.zeros((h, w, date_dim))], dim=-1).float()
