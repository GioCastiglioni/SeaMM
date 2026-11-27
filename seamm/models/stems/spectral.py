"""Input layer of the stems: band-aware first convolutions and the offline ImageNet weight loader.

- `standard`: an `nn.Conv2d` over the given bands. With ImageNet weights, the RGB filters go to
  B4/B3/B2 (matched by band name), SAR channels get the mean RGB filter and every other band keeps
  a Kaiming init.
- `spectral`: `SpectralConv2d`, a DOFA-style hypernetwork that generates each band's filters from
  its central wavelength (SAR channels from learned embeddings keyed by name). The parameters do
  not depend on the band set, so one checkpoint serves any subset of known bands.
"""

import math
import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from seamm.constants import BAND_WAVELENGTHS_UM, SAR_CHANNELS

RGB_BANDS = ("B4", "B3", "B2")  # ImageNet channel order R, G, B
FIRST_LAYERS = ("standard", "spectral")


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def conv_out(n: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Output length of a convolution or max-pool (floor mode)."""
    return (n + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def check_bands(bands) -> list[str]:
    bands = [str(b) for b in bands]
    unknown = [b for b in bands if b not in BAND_WAVELENGTHS_UM and b not in SAR_CHANNELS]
    if unknown:
        raise KeyError(f"Unknown bands {unknown}; known: {list(BAND_WAVELENGTHS_UM) + list(SAR_CHANNELS)}")
    return bands


def sincos_1d(values: torch.Tensor, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """[N] -> [N, dim]: sin half then cos half (MAE/DOFA 1-D code)."""
    half = dim // 2
    omega = torch.arange(half, dtype=torch.float32, device=values.device) / half
    omega = 1.0 / temperature ** omega
    out = values.float()[:, None] * omega[None]
    return torch.cat([out.sin(), out.cos()], dim=1)


def rgb_to_bands_weight(rgb_weight: torch.Tensor, bands) -> torch.Tensor:
    """Expand ImageNet RGB filters [O, 3, kh, kw] to the given bands [O, C, kh, kw]."""
    out_ch, _, kh, kw = rgb_weight.shape
    weight = torch.empty(out_ch, len(bands), kh, kw, dtype=rgb_weight.dtype)
    nn.init.kaiming_normal_(weight, mode="fan_out", nonlinearity="relu")
    mean_rgb = rgb_weight.mean(dim=1)
    for c, band in enumerate(bands):
        if band in RGB_BANDS:
            weight[:, c] = rgb_weight[:, RGB_BANDS.index(band)]
        elif band in SAR_CHANNELS:
            weight[:, c] = mean_rgb
    return weight


class SpectralConv2d(nn.Module):
    """Convolution whose per-band filters are generated from band embeddings (DOFA-style).

    Optical bands are embedded by a 1-D sin-cos code of their wavelength in nm; SAR channels by a
    learned embedding. A shared MLP maps each embedding to that band's filters. The bank is scaled
    by 1/sqrt(C) so the output scale does not grow with the number of bands. The bias is learned
    and band-independent.
    """

    def __init__(self, bands, out_channels: int, kernel_size, stride=1, padding=0, bias: bool = True,
                 embed_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.embed_dim = embed_dim
        self.bands = check_bands(bands)
        self.sar_embed = nn.Embedding(len(SAR_CHANNELS), embed_dim)
        nn.init.normal_(self.sar_embed.weight, std=math.sqrt(0.5))  # same norm as the sin-cos code
        self.band_mlp = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
                                      nn.LayerNorm(hidden_dim))
        kh, kw = self.kernel_size
        self.weight_head = nn.Linear(hidden_dim, out_channels * kh * kw)
        # Kaiming-like scale of the generated filters at init (LayerNorm gives unit-scale features).
        nn.init.normal_(self.weight_head.weight, std=math.sqrt(2.0 / (kh * kw)) / math.sqrt(hidden_dim))
        nn.init.zeros_(self.weight_head.bias)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    @property
    def in_channels(self) -> int:
        return len(self.bands)

    def band_embeddings(self, bands, device) -> torch.Tensor:
        is_sar = torch.tensor([b not in BAND_WAVELENGTHS_UM for b in bands], device=device)
        wl_nm = torch.tensor([BAND_WAVELENGTHS_UM.get(b, 0.0) * 1000.0 for b in bands], device=device)
        sar_idx = torch.tensor([SAR_CHANNELS.index(b) if b in SAR_CHANNELS else 0 for b in bands],
                               device=device)
        return torch.where(is_sar[:, None], self.sar_embed(sar_idx), sincos_1d(wl_nm, self.embed_dim))

    def generate_weight(self, bands=None) -> torch.Tensor:
        bands = self.bands if bands is None else check_bands(bands)
        emb = self.band_embeddings(bands, self.weight_head.weight.device)
        kh, kw = self.kernel_size
        w = self.weight_head(self.band_mlp(emb))  # [C, O*kh*kw]
        w = w.view(len(bands), self.out_channels, kh, kw).transpose(0, 1)
        return w / math.sqrt(len(bands))

    def forward(self, x: torch.Tensor, bands=None) -> torch.Tensor:
        n_bands = len(self.bands if bands is None else bands)
        if x.shape[1] != n_bands:
            raise ValueError(f"Input has {x.shape[1]} channels but {n_bands} bands were given")
        return F.conv2d(x, self.generate_weight(bands), self.bias, self.stride, self.padding)


def make_first_conv(first_layer: str, bands, out_channels: int, kernel_size, stride, padding,
                    bias: bool = True, rgb_weight: torch.Tensor | None = None,
                    spectral: dict | None = None) -> nn.Module:
    """First layer over `bands`. `rgb_weight` (ImageNet [O, 3, k, k]) only affects `standard`."""
    if first_layer not in FIRST_LAYERS:
        raise ValueError(f"first_layer must be one of {FIRST_LAYERS}, got {first_layer!r}")
    bands = check_bands(bands)
    if first_layer == "spectral":
        return SpectralConv2d(bands, out_channels, kernel_size, stride, padding, bias, **(spectral or {}))
    conv = nn.Conv2d(len(bands), out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
    if rgb_weight is not None:
        with torch.no_grad():
            conv.weight.copy_(rgb_to_bands_weight(rgb_weight.float(), bands))
            if conv.bias is not None:
                conv.bias.zero_()
    return conv


def apply_first_conv(layer: nn.Module, x: torch.Tensor, bands=None, own_bands=None) -> torch.Tensor:
    """Run a first layer; `bands` may differ from the stem's own bands only for a spectral layer."""
    if isinstance(layer, SpectralConv2d):
        return layer(x, bands)
    if bands is not None and list(bands) != list(own_bands or []):
        raise ValueError("a standard first layer cannot change its bands at run time; use "
                         "first_layer='spectral'")
    return layer(x)


_HUB_CACHE: dict[str, dict] = {}


def load_hub_weights(filename: str, weights_path: str | None = None) -> dict | None:
    """State dict of a torchvision checkpoint from the local hub cache, or None (with a warning).

    Never downloads: compute nodes may have no network. Pass `weights_path` to use another file.
    """
    path = weights_path or os.path.join(torch.hub.get_dir(), "checkpoints", filename)
    if path in _HUB_CACHE:
        return _HUB_CACHE[path]
    if not os.path.isfile(path):
        warnings.warn(f"ImageNet weights not found at {path}; the stem keeps a random init.")
        return None
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    _HUB_CACHE[path] = sd
    return sd
