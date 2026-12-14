"""Encoder + decoder base class and the UperNet segmentation decoder.

The UperNet head (PPM + FPN + bottleneck) follows mmsegmentation. It uses BatchNorm2d (convert
under DDP), and the 1x1 classifier runs before the bilinear upsampling to the input size
(equivalent and cheaper: both maps are linear and the interpolation weights sum to one).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from seamm.decoders.neck import Feature2Pyramid


def spatial_size(x: dict) -> tuple[int, int]:
    return tuple(next(iter(x["frames"].values())).shape[-2:])


class EncoderDecoder(nn.Module):
    """Holds an encoder with the SeasonalMM API and applies the freezing policy.

    finetune=False: encoder parameters are frozen (via `encoder.freeze(True)` when available) and
    the encoder runs in eval mode, except the submodules named in `downstream_modules`
    (slot_pool='attn'), which stay trainable and in train mode; the encoder then runs with autograd
    on so they receive gradients. Modules in `unused_modules` (the pretraining projector) are always
    frozen so DDP does not wait for their gradients.
    groups: optional group names (encoder.group_names) to keep; the encoder then sees that single
    mask instead of the full one (subset probing).
    `set_encoder_frozen` switches between both policies during training (staged fine-tuning).
    """

    def __init__(self, encoder: nn.Module, finetune: bool = False, groups: list[str] | None = None,
                 downstream_modules=("slot_pool",), unused_modules=("projector",)):
        super().__init__()
        self.encoder = encoder
        self.groups = list(groups) if groups else None
        self.downstream_module_names = self._find_modules(downstream_modules)
        unused = self._find_modules(unused_modules)
        self._trainable = {name: p.requires_grad and not self._under(name, unused)
                           for name, p in encoder.named_parameters()}
        self.set_encoder_frozen(not finetune)
        self.group_mask = None
        if self.groups is not None:
            names = list(encoder.group_names)
            unknown = [g for g in self.groups if g not in names]
            if unknown:
                raise ValueError(f"unknown groups {unknown}; encoder groups are {names}")
            self.group_mask = torch.zeros(1, len(names), dtype=torch.bool)
            for g in self.groups:
                self.group_mask[0, names.index(g)] = True

    def set_encoder_frozen(self, frozen: bool) -> None:
        self.finetune = not frozen
        if hasattr(self.encoder, "freeze"):
            self.encoder.freeze(frozen)
        for name, p in self.encoder.named_parameters():
            own_rule = p.requires_grad if hasattr(self.encoder, "freeze") else (
                not frozen or self._under(name, self.downstream_module_names))
            p.requires_grad = own_rule and self._trainable[name]
        self.encoder_has_trainable = any(p.requires_grad for p in self.encoder.parameters())
        self.train(self.training)

    @staticmethod
    def _under(param_name: str, module_names: list[str]) -> bool:
        return any(param_name.startswith(m + ".") for m in module_names)

    def _find_modules(self, keys) -> list[str]:
        keys = tuple(keys or ())
        found = [n for n, _ in self.encoder.named_modules()
                 if n and any(n == k or n.endswith("." + k) for k in keys)]
        return [n for n in found if not any(n.startswith(o + ".") for o in found if o != n)]

    def encode(self, x: dict, out: str = "features", masks: torch.Tensor | None = None):
        if masks is None:
            masks = self.group_mask
        grad = torch.is_grad_enabled() and (self.finetune or self.encoder_has_trainable)
        with torch.set_grad_enabled(grad):
            return self.encoder(x, masks=masks, out=out)

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.finetune:
            self.encoder.eval()
            for name in self.downstream_module_names:
                self.encoder.get_submodule(name).train(mode)
        return self


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__(nn.Conv2d(cin, cout, kernel_size=k, padding=k // 2), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class PPM(nn.ModuleList):
    """Pooling Pyramid Module (PSPNet)."""

    def __init__(self, pool_scales, in_channels: int, channels: int, align_corners: bool = False):
        super().__init__()
        self.align_corners = align_corners
        for s in pool_scales:
            self.append(nn.Sequential(nn.AdaptiveAvgPool2d(s), ConvBNReLU(in_channels, channels, 1)))

    def forward(self, x):
        return [F.interpolate(m(x), size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)
                for m in self]


class UperNetHead(nn.Module):
    """PPM on the last level, FPN over all levels, fused 3x3 bottleneck, 1x1 classifier.
    Returns logits at the resolution of the first level."""

    def __init__(self, in_channels: list[int], channels: int, num_classes: int, pool_scales=(1, 2, 3, 6),
                 dropout: float = 0.0):
        super().__init__()
        in_channels = [int(c) for c in in_channels]
        pool_scales = tuple(int(s) for s in pool_scales)
        self.align_corners = False
        self.psp_modules = PPM(pool_scales, in_channels[-1], channels, self.align_corners)
        self.bottleneck = ConvBNReLU(in_channels[-1] + len(pool_scales) * channels, channels, 3)
        self.lateral_convs = nn.ModuleList(ConvBNReLU(c, channels, 1) for c in in_channels[:-1])
        self.fpn_convs = nn.ModuleList(ConvBNReLU(channels, channels, 3) for _ in in_channels[:-1])
        self.fpn_bottleneck = ConvBNReLU(len(in_channels) * channels, channels, 3)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def features(self, inputs: list) -> torch.Tensor:
        laterals = [conv(inputs[i]) for i, conv in enumerate(self.lateral_convs)]
        x = inputs[-1]
        laterals.append(self.bottleneck(torch.cat([x] + self.psp_modules(x), dim=1)))
        n = len(laterals)
        for i in range(n - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="bilinear", align_corners=self.align_corners)
        outs = [self.fpn_convs[i](laterals[i]) for i in range(n - 1)] + [laterals[-1]]
        outs = [outs[0]] + [F.interpolate(o, size=outs[0].shape[2:], mode="bilinear",
                                          align_corners=self.align_corners) for o in outs[1:]]
        return self.fpn_bottleneck(torch.cat(outs, dim=1))

    def forward(self, inputs: list) -> torch.Tensor:
        return self.conv_seg(self.dropout(self.features(inputs)))


class UperNet(EncoderDecoder):
    """encoder(x, out='features') -> [1x1 conv per level to `in_proj` channels] -> Feature2Pyramid(encoder.neck_scales)
    -> UperNet head -> logits upsampled to the input size: [B, num_classes, H, W]."""

    def __init__(self, encoder: nn.Module, num_classes: int, channels: int = 512, finetune: bool = False,
                 pool_scales=(1, 2, 3, 6), dropout: float = 0.0, groups: list[str] | None = None,
                 downstream_modules=("slot_pool",), in_proj: int | None = None):
        super().__init__(encoder, finetune, groups, downstream_modules)
        in_channels = list(encoder.output_dims)
        self.in_proj = None
        if in_proj:  # trained with the decoder, also when probing
            self.in_proj = nn.ModuleList(nn.Conv2d(c, int(in_proj), 1) for c in in_channels)
            in_channels = [int(in_proj)] * len(in_channels)
        self.neck = Feature2Pyramid(in_channels, getattr(encoder, "neck_scales", None))
        self.head = UperNetHead(in_channels, channels, num_classes, pool_scales, dropout)
        self.num_classes = num_classes

    def forward(self, x: dict, output_size=None) -> torch.Tensor:
        feats = self.encode(x, out="features")
        if self.in_proj is not None:
            feats = [p(f) for p, f in zip(self.in_proj, feats)]
        logits = self.head(self.neck(feats))
        size = tuple(output_size) if output_size is not None else spatial_size(x)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
