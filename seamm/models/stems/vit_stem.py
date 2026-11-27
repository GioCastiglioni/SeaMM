"""Patch-embedding stem followed by a few pre-LN transformer blocks (one output level)."""

import torch.nn as nn

from seamm.models.embeddings import SinCosPosition2D
from seamm.models.fusion import Block, init_vit_
from seamm.models.stems.missing import MissingBands
from seamm.models.stems.spectral import apply_first_conv, make_first_conv


class ViTStem(nn.Module):
    """Patch embedding (kernel = stride = `patch_size`) + fixed sin-cos positions + `depth` blocks
    + LayerNorm, returned as one map [N, embed_dim, H / p, W / p]."""

    def __init__(self, bands, patch_size: int = 16, embed_dim: int = 192, depth: int = 2,
                 num_heads: int = 3, mlp_ratio: float = 4.0, first_layer: str = "standard",
                 input_size: int = 224, spectral: dict | None = None, pretrained: bool = False,
                 missing_bands: str = "zero"):
        super().__init__()
        if pretrained:
            raise ValueError("vit_stem has no pretrained weights")
        self.bands = list(bands)
        self.missing = MissingBands(len(self.bands), missing_bands)
        self.patch_size = patch_size
        self.out_channels = [embed_dim]
        self.patch_embed = make_first_conv(first_layer, self.bands, embed_dim, patch_size, patch_size, 0,
                                           spectral=spectral)
        self.pos = SinCosPosition2D(embed_dim, (input_size // patch_size, input_size // patch_size))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, act="gelu")
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        init_vit_(self.blocks)

    def grid_sizes(self, h: int, w: int) -> list[tuple[int, int]]:
        return [(h // self.patch_size, w // self.patch_size)]

    def forward(self, x, bands=None, band_mask=None) -> list:
        x = self.missing(x, band_mask if bands is None else None)
        x = apply_first_conv(self.patch_embed, x, bands, self.bands)
        N, D, h, w = x.shape
        x = x.flatten(2).transpose(1, 2) + self.pos(h, w).to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return [self.norm(x).transpose(1, 2).reshape(N, D, h, w)]
