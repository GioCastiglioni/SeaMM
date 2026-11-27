"""Feature2Pyramid neck (PANGAEA): rescales single-resolution ViT levels into a pyramid. Uses
BatchNorm2d; convert with nn.SyncBatchNorm.convert_sync_batchnorm under DDP."""

import torch.nn as nn


def _rescale_op(channels: int, k: float) -> nn.Module:
    if k == 4:
        return nn.Sequential(
            nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2),
        )
    if k == 2:
        return nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2)
    if k == 1:
        return nn.Identity()
    if k == 0.5:
        return nn.MaxPool2d(kernel_size=2, stride=2)
    if k == 0.25:
        return nn.MaxPool2d(kernel_size=4, stride=4)
    raise ValueError(f"invalid rescale {k} for Feature2Pyramid (use 4, 2, 1, 0.5 or 0.25)")


class Feature2Pyramid(nn.Module):
    """Level i is rescaled by rescales[i]; `rescales=None` (already a pyramid) is the identity.
    Channels are preserved, so the output channels equal `in_channels`."""

    def __init__(self, in_channels: list[int], rescales: list[float] | None = None):
        super().__init__()
        self.in_channels = [int(c) for c in in_channels]
        self.rescales = None if rescales is None else [float(r) for r in rescales]
        if self.rescales is not None:
            if len(self.rescales) != len(self.in_channels):
                raise ValueError(f"{len(self.rescales)} rescales for {len(self.in_channels)} levels")
            self.ops = nn.ModuleList(_rescale_op(c, r) for c, r in zip(self.in_channels, self.rescales))
        else:
            self.ops = None

    @property
    def out_channels(self) -> list[int]:
        return list(self.in_channels)

    def forward(self, feats: list):
        if len(feats) != len(self.in_channels):
            raise ValueError(f"expected {len(self.in_channels)} feature levels, got {len(feats)}")
        if self.ops is None:
            return list(feats)
        return [op(f) for op, f in zip(self.ops, feats)]
