"""AlexNet feature stem with multi-level outputs and optional ImageNet init for any band set."""

import torch.nn as nn

from seamm.models.stems.missing import MissingBands
from seamm.models.stems.spectral import (apply_first_conv, conv_out, load_hub_weights,
                                            make_first_conv)

ALEXNET_WEIGHTS = "alexnet-owt-7be5be79.pth"  # torchvision AlexNet_Weights.IMAGENET1K_V1


class AlexNetStem(nn.Module):
    """torchvision AlexNet `features` (same module indices, so ImageNet keys load as is).

    `truncate="conv5"` stops before the last max-pool (13x13x256 at 224 px); `"pool5"` keeps it
    (6x6, CoMM). Levels: conv1 (64, stride 4), conv2 (192, stride 8), conv5 (256), coarse last.
    """

    def __init__(self, bands, pretrained: bool = True, truncate: str = "conv5",
                 first_layer: str = "standard", weights_path: str | None = None,
                 spectral: dict | None = None, input_size: int | None = None,
                 missing_bands: str = "zero"):
        super().__init__()
        if truncate not in ("conv5", "pool5"):
            raise ValueError(f"truncate must be 'conv5' or 'pool5', got {truncate!r}")
        self.bands = list(bands)
        self.missing = MissingBands(len(self.bands), missing_bands)
        self.truncate = truncate
        sd = load_hub_weights(ALEXNET_WEIGHTS, weights_path) if pretrained else None
        rgb = sd["features.0.weight"] if sd is not None else None
        layers = [
            make_first_conv(first_layer, self.bands, 64, 11, 4, 2, rgb_weight=rgb, spectral=spectral),
            nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
        ]
        if truncate == "pool5":
            layers.append(nn.MaxPool2d(3, 2))
        self.features = nn.Sequential(*layers)
        self.level_indices = (1, 4, len(layers) - 1)
        self.out_channels = [64, 192, 256]
        self.pretrained_loaded = sd is not None
        if sd is not None:
            rest = {k[len("features."):]: v for k, v in sd.items()
                    if k.startswith("features.") and not k.startswith("features.0.")}
            self.features.load_state_dict(rest, strict=False)

    def grid_sizes(self, h: int, w: int) -> list[tuple[int, int]]:
        def sizes(n):
            c1 = conv_out(n, 11, 4, 2)
            c2 = conv_out(c1, 3, 2)
            c5 = conv_out(c2, 3, 2)
            return [c1, c2, conv_out(c5, 3, 2) if self.truncate == "pool5" else c5]
        return list(zip(sizes(h), sizes(w)))

    def forward(self, x, bands=None, band_mask=None) -> list:
        x = self.missing(x, band_mask if bands is None else None)
        x = apply_first_conv(self.features[0], x, bands, self.bands)
        levels = []
        for i in range(1, len(self.features)):
            x = self.features[i](x)
            if i in self.level_indices:
                levels.append(x)
        return levels
