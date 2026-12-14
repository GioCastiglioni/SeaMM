"""Per-sensor stems: `stem(x: [N, C, H, W]) -> list[Tensor]` of multi-level maps, coarse last.

Every stem exposes `bands`, `out_channels` (channels per level) and `grid_sizes(h, w)` (spatial
size per level for an h x w input, computed without running the network).
"""

from seamm.models.stems.alexnet import AlexNetStem
from seamm.models.stems.missing import MISSING_BANDS, MissingBands
from seamm.models.stems.resnet import ResNetStem
from seamm.models.stems.spectral import SpectralConv2d, make_first_conv
from seamm.models.stems.terramind import TerraMindStem
from seamm.models.stems.vit_stem import ViTStem

STEMS = ("alexnet", "resnet18", "resnet50", "vit_stem", "terramind")


def build_stem(name: str, bands, input_size: int = 224, **kwargs):
    """Build a stem by name for the given band list; `kwargs` go to the stem constructor."""
    if name == "alexnet":
        return AlexNetStem(bands, input_size=input_size, **kwargs)
    if name in ("resnet18", "resnet50"):
        return ResNetStem(bands, depth=int(name[len("resnet"):]), input_size=input_size, **kwargs)
    if name == "vit_stem":
        return ViTStem(bands, input_size=input_size, **kwargs)
    if name == "terramind":
        return TerraMindStem(bands, input_size=input_size, **kwargs)
    raise ValueError(f"Unknown stem {name!r}; expected one of {STEMS}")


__all__ = ["AlexNetStem", "ResNetStem", "ViTStem", "TerraMindStem", "SpectralConv2d", "make_first_conv", "build_stem", "STEMS",
           "MissingBands", "MISSING_BANDS"]
