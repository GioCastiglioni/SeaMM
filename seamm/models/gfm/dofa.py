# Adapted from https://github.com/zhu-xlab/DOFA (MIT), via PANGAEA-Bench pangaea/encoders/dofa_encoder.py.
"""DOFA (Dynamic One-For-All): single-date ViT whose patch embedding is generated from the band wavelengths."""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from timm.models.vision_transformer import Block

from seamm.models.gfm.base import GFMEncoder, load_matching

# Central wavelengths in micrometres (PANGAEA configs/encoder/dofa.yaml); every SAR band is 3.75.
S2_WAVELENGTHS = {"B1": 0.44, "B2": 0.49, "B3": 0.56, "B4": 0.665, "B5": 0.705, "B6": 0.74, "B7": 0.783,
                  "B8": 0.832, "B8A": 0.864, "B9": 0.945, "B10": 1.373, "B11": 1.61, "B12": 2.20}
SAR_WAVELENGTHS = {"VV": 3.75, "VH": 3.75, "VV-VH": 3.75}


def band_wavelength(sensor: str, band: str) -> float:
    table = S2_WAVELENGTHS if sensor == "optical" else SAR_WAVELENGTHS if sensor.startswith("sar") else None
    if table is None or band not in table:
        raise ValueError(f"DOFA has no wavelength for band {band!r} of sensor {sensor!r}")
    return table[band]


def get_1d_sincos_pos_embed_from_grid_torch(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = torch.einsum("m,d->md", pos.reshape(-1), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


class TransformerWeightGenerator(nn.Module):
    def __init__(self, input_dim, output_dim, embed_dim, num_heads=4, num_layers=1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads, activation="gelu", norm_first=False, batch_first=False,
            dropout=0.0,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                         enable_nested_tensor=False)
        self.fc_weight = nn.Linear(input_dim, output_dim)
        self.fc_bias = nn.Linear(input_dim, embed_dim)
        self.wt_num = 128
        self.weight_tokens = nn.Parameter(torch.empty([self.wt_num, input_dim]))
        self.bias_token = nn.Parameter(torch.empty([1, input_dim]))
        torch.nn.init.normal_(self.weight_tokens, std=0.02)
        torch.nn.init.normal_(self.bias_token, std=0.02)

    def forward(self, x):
        pos_wave = x
        x = torch.cat([self.weight_tokens, pos_wave], dim=0)
        x = torch.cat([x, self.bias_token], dim=0)
        transformer_output = self.transformer_encoder(x)
        weights = self.fc_weight(transformer_output[self.wt_num:-1] + pos_wave)
        bias = self.fc_bias(transformer_output[-1])
        return weights, bias


class FCResLayer(nn.Module):
    def __init__(self, linear_size=128):
        super().__init__()
        self.nonlin1 = nn.ReLU(inplace=True)
        self.nonlin2 = nn.ReLU(inplace=True)
        self.w1 = nn.Linear(linear_size, linear_size)
        self.w2 = nn.Linear(linear_size, linear_size)

    def forward(self, x):
        y = self.nonlin1(self.w1(x))
        y = self.nonlin2(self.w2(y))
        return x + y


class Dynamic_MLP_OFA(nn.Module):
    """Patch embedding whose kernel and bias are generated from the wavelengths (micrometres) of the bands."""

    def __init__(self, wv_planes, kernel_size=16, embed_dim=768):
        super().__init__()
        self.wv_planes = wv_planes
        self.kernel_size = kernel_size
        self.embed_dim = embed_dim
        self.weight_generator = TransformerWeightGenerator(wv_planes, kernel_size * kernel_size * embed_dim,
                                                           embed_dim)
        self.scaler = 0.01
        self.fclayer = FCResLayer(wv_planes)
        self.weight_generator.apply(self.weight_init)
        self.fclayer.apply(self.weight_init)

    @staticmethod
    def weight_init(m):
        if isinstance(m, nn.Linear):
            init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)

    def forward(self, img_feat, wvs):
        inplanes = wvs.size(0)
        waves = get_1d_sincos_pos_embed_from_grid_torch(self.wv_planes, wvs * 1000).float()
        waves = self.fclayer(waves)
        weight, bias = self.weight_generator(waves)
        weight = weight.view(inplanes, self.kernel_size, self.kernel_size, self.embed_dim).permute([3, 0, 1, 2])
        bias = bias.view([self.embed_dim]) * self.scaler
        x = F.conv2d(img_feat, weight * self.scaler, bias=bias, stride=self.kernel_size, padding=1, dilation=1)
        return x.flatten(2).transpose(1, 2), waves


class DOFA(GFMEncoder):
    """DOFA ViT-B/16. Levels are the patch tokens (CLS dropped) of blocks `output_layers` (0-based) as
    [B, embed_dim, g, g]; the final LayerNorm `norm` is applied to the last block, as in PANGAEA.
    `pooled` follows DOFA's own linear-probing path (dofa_v1.py, global_pool=True): the mean of the patch
    tokens of the last block, then `fc_norm` (absent from the checkpoint, so a default-initialised LayerNorm).
    The channels of all sensors present are concatenated in `input_bands` order, each with its wavelength."""

    native_temporal = False

    def __init__(self, input_bands: dict, input_size: int = 224, weights: str | None = None, patch_size: int = 16,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12, mlp_ratio: float = 4.0,
                 wv_planes: int = 128, output_layers=(3, 5, 7, 11), neck_scales=(4, 2, 1, 0.5)):
        super().__init__(input_bands, input_size, weights)
        if input_size % patch_size:
            raise ValueError(f"input_size {input_size} must be a multiple of patch_size {patch_size}")
        self.output_layers = [int(i) for i in output_layers]
        if not self.output_layers or max(self.output_layers) >= depth or min(self.output_layers) < 0:
            raise ValueError(f"output_layers {self.output_layers} out of range for depth {depth}")
        self.patch_size = patch_size
        self.grid = input_size // patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.wavelengths = {s: [band_wavelength(s, b) for b in bands] for s, bands in self.input_bands.items()}

        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = Dynamic_MLP_OFA(wv_planes=wv_planes, kernel_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid**2 + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
                                     for _ in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim)

        self.output_dims = [embed_dim] * len(self.output_layers)
        self.neck_scales = list(neck_scales) if neck_scales is not None else None
        self.width = embed_dim
        self.init_weights()

    def load_pretrained(self, path: str, logger=None) -> dict:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        pe = sd.get("pos_embed")
        if pe is not None and pe.shape != self.pos_embed.shape:
            sd = {**sd, "pos_embed": self._resize_pos_embed(pe)}
        return load_matching(self, sd, path, logger)

    def _resize_pos_embed(self, pe: torch.Tensor) -> torch.Tensor:
        """Bicubic resize of the patch grid (the CLS entry is kept), as in DOFA's own downstream code."""
        n = int(math.sqrt(pe.shape[1] - 1))
        grid = pe[:, 1:].reshape(1, n, n, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(self.grid, self.grid), mode="bicubic", align_corners=False)
        return torch.cat([pe[:, :1], grid.permute(0, 2, 3, 1).flatten(1, 2)], dim=1)

    def _image_and_waves(self, x: dict):
        frames = self.single_date(x)
        sensors = [s for s in self.input_bands if s in frames]
        if not sensors:
            raise ValueError("none of the encoder's sensors is present in the input")
        for s in sensors:
            if frames[s].shape[1] != len(self.input_bands[s]):
                raise ValueError(f"sensor {s}: {frames[s].shape[1]} channels, input_bands has "
                                 f"{len(self.input_bands[s])}")
            if frames[s].shape[-2:] != (self.grid * self.patch_size,) * 2:
                raise ValueError(f"DOFA expects {self.input_size} px inputs, got {tuple(frames[s].shape[-2:])}")
        img = torch.cat([frames[s] for s in sensors], dim=1)
        waves = [w for s in sensors for w in self.wavelengths[s]]
        return img, torch.tensor(waves, device=img.device, dtype=torch.float32)

    def _tokens(self, x: dict):
        img, waves = self._image_and_waves(x)
        t, _ = self.patch_embed(img, waves)
        t = t + self.pos_embed[:, 1:]
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(t.shape[0], -1, -1)
        return torch.cat([cls, t], dim=1)

    def features(self, x: dict) -> list:
        t = self._tokens(x)
        out = []
        for i, blk in enumerate(self.blocks):
            t = blk(t)
            if i == self.depth - 1:
                t = self.norm(t)
            if i in self.output_layers:
                out.append(t[:, 1:].transpose(1, 2).reshape(t.shape[0], -1, self.grid, self.grid).contiguous())
            if i >= max(self.output_layers):
                break
        return out

    def pooled(self, x: dict) -> torch.Tensor:
        t = self._tokens(x)
        for blk in self.blocks:
            t = blk(t)
        return self.fc_norm(t[:, 1:].mean(dim=1))
