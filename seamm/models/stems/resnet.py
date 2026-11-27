"""torchvision ResNet-18/50 stems with levels at strides 4/8/16/32 (16 with `dilate_last`)."""

import os

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet50

from seamm.models.stems.missing import MissingBands
from seamm.models.stems.spectral import (apply_first_conv, conv_out, load_hub_weights,
                                            make_first_conv)

_RESNETS = {
    18: (resnet18, [64, 128, 256, 512], ["resnet18-f37072fd.pth"]),
    50: (resnet50, [256, 512, 1024, 2048], ["resnet50-0676ba61.pth", "resnet50-11ad3fa6.pth"]),
}


def _dilate_layer(layer: nn.Sequential) -> None:
    """Stride 1 instead of 2, and dilation 2 in the later blocks (torchvision's dilation scheme)."""
    first = layer[0]
    for m in first.modules():
        if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
            m.stride = (1, 1)
    for block in list(layer)[1:]:
        for m in block.modules():
            if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
                m.dilation, m.padding = (2, 2), (2, 2)


class ResNetStem(nn.Module):
    """ResNet body without avgpool/fc. ImageNet weights load only from the local hub cache."""

    def __init__(self, bands, depth: int = 18, pretrained: bool = False, dilate_last: bool = False,
                 first_layer: str = "standard", weights_path: str | None = None,
                 spectral: dict | None = None, input_size: int | None = None,
                 missing_bands: str = "zero"):
        super().__init__()
        if depth not in _RESNETS:
            raise ValueError(f"depth must be one of {list(_RESNETS)}, got {depth}")
        builder, channels, files = _RESNETS[depth]
        self.bands = list(bands)
        self.missing = MissingBands(len(self.bands), missing_bands)
        self.depth = depth
        self.dilate_last = dilate_last
        self.out_channels = list(channels)
        net = builder(weights=None)
        sd = None
        if pretrained:
            cache = os.path.join(torch.hub.get_dir(), "checkpoints")
            path = weights_path or next((os.path.join(cache, f) for f in files
                                         if os.path.isfile(os.path.join(cache, f))), None)
            sd = load_hub_weights(files[0], path)
        rgb = sd["conv1.weight"] if sd is not None else None
        self.conv1 = make_first_conv(first_layer, self.bands, 64, 7, 2, 3, bias=False,
                                     rgb_weight=rgb, spectral=spectral)
        if isinstance(self.conv1, nn.Conv2d) and rgb is None:
            nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.bn1, self.relu, self.maxpool = net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.pretrained_loaded = sd is not None
        if sd is not None:
            rest = {k: v for k, v in sd.items() if not k.startswith(("fc.", "conv1."))}
            self.load_state_dict(rest, strict=False)
        if dilate_last:
            _dilate_layer(self.layer4)

    def grid_sizes(self, h: int, w: int) -> list[tuple[int, int]]:
        def sizes(n):
            l1 = conv_out(conv_out(n, 7, 2, 3), 3, 2, 1)
            l2 = conv_out(l1, 3, 2, 1)
            l3 = conv_out(l2, 3, 2, 1)
            return [l1, l2, l3, l3 if self.dilate_last else conv_out(l3, 3, 2, 1)]
        return list(zip(sizes(h), sizes(w)))

    def forward(self, x, bands=None, band_mask=None) -> list:
        x = self.missing(x, band_mask if bands is None else None)
        x = self.maxpool(self.relu(self.bn1(apply_first_conv(self.conv1, x, bands, self.bands))))
        levels = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            levels.append(x)
        return levels
