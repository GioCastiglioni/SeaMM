"""Light heads: a dense linear probe and pooled classification heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from seamm.decoders.upernet import EncoderDecoder, spatial_size


class SegLinearProbe(EncoderDecoder):
    """1x1 conv on one `encoder(x, out='features')` level; logits upsampled (bilinear) to the input size."""

    def __init__(self, encoder: nn.Module, num_classes: int, level: int = -1, finetune: bool = False,
                 groups: list[str] | None = None, downstream_modules=("slot_pool",)):
        super().__init__(encoder, finetune, groups, downstream_modules)
        dims = list(encoder.output_dims)
        self.level = level
        self.conv = nn.Conv2d(dims[level], num_classes, kernel_size=1)
        self.num_classes = num_classes

    def forward(self, x: dict, output_size=None) -> torch.Tensor:
        feat = self.encode(x, out="features")[self.level]
        logits = self.conv(feat)
        size = tuple(output_size) if output_size is not None else spatial_size(x)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def mlp_head(in_dim: int, num_classes: int, hidden: int = 512, n_hidden: int = 2, dropout: float = 0.15) -> nn.Sequential:
    """Classification MLP: (Linear -> LayerNorm -> GELU -> Dropout) x n_hidden -> Linear."""
    layers, d = [], in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, num_classes))
    return nn.Sequential(*layers)


def make_cls_head(kind: str, in_dim: int, num_classes: int, hidden: int = 512, n_hidden: int = 2,
                  dropout: float = 0.15) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, num_classes)
    if kind == "mlp":
        return mlp_head(in_dim, num_classes, hidden, n_hidden, dropout)
    raise ValueError(f"kind must be 'linear' or 'mlp', got {kind}")


class ClsHead(EncoderDecoder):
    """Linear or MLP head on `encoder(x, out='pooled')[0]`: [B, width] -> [B, num_classes].
    Used for single-label (cross entropy) and multilabel (BCE) classification."""

    def __init__(self, encoder: nn.Module, num_classes: int, kind: str = "linear", finetune: bool = False,
                 hidden: int = 512, n_hidden: int = 2, dropout: float = 0.15, groups: list[str] | None = None,
                 downstream_modules=("slot_pool",)):
        super().__init__(encoder, finetune, groups, downstream_modules)
        self.kind = kind
        self.head = make_cls_head(kind, int(encoder.width), num_classes, hidden, n_hidden, dropout)
        self.num_classes = num_classes

    def forward(self, x: dict) -> torch.Tensor:
        z = self.encode(x, out="pooled")[0]
        return self.head(z)
