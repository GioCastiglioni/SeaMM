"""Handling of absent bands in front of a stem's first layer.

After standardisation a zero-filled band means "mean reflectance", not "absent". `learned` replaces
absent bands by a learned per-band value (initialised at 0) and rescales the present ones by
C / |present| (ChannelViT, SMARTIES, AnySat), per sample. `zero` keeps the input untouched and adds
no parameters, so its outputs and checkpoints are those of a stem without this module.
"""

import torch
import torch.nn as nn

MISSING_BANDS = ("zero", "learned")


class MissingBands(nn.Module):
    def __init__(self, n_bands: int, mode: str = "zero"):
        super().__init__()
        if mode not in MISSING_BANDS:
            raise ValueError(f"missing_bands must be one of {MISSING_BANDS}, got {mode!r}")
        self.mode = mode
        self.fill = nn.Parameter(torch.zeros(n_bands)) if mode == "learned" else None

    def forward(self, x: torch.Tensor, band_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x [N, C, H, W]; band_mask BoolTensor [N, C] (True = present) or None (all present)."""
        if self.fill is None or band_mask is None:
            return x
        m = band_mask.to(x.device)
        if m.shape != x.shape[:2]:
            raise ValueError(f"band_mask {tuple(m.shape)} does not match the input {tuple(x.shape[:2])}")
        scale = m.shape[1] / m.sum(1, keepdim=True).clamp(min=1)
        fill = self.fill.to(x.dtype)[None, :, None, None]
        return torch.where(m[:, :, None, None], x * scale.to(x.dtype)[:, :, None, None], fill)
