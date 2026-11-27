"""Single-sensor ViT applied per date, with an L-TAE over time (`ViTLTAE`).

- `pos_embed` is a fixed 2-D sin-cos code; `pos_embed="zero"` gives a zero tensor instead.
- Input is the SeaMM model input dict `x`; only `x["frames"][sensor]` is encoded. The L-TAE
  `geotime` code gets doy (fraction of year), lat / 90 and lon / 180 from `x`.
- Padded frames are the all-zero frames plus frames with slot -1 in samples that have season slots
  at all (to_model_input marks every frame -1 when no AssignSeasons op ran).
- Any input size divisible by the patch size (pos_embed resampled bicubically); output layers may
  repeat.
- Downstream interface: `out="pooled"` and `out="features"` (per-frame maps collapsed over time
  with the L-TAE attention) plus `neck_scales`.
"""

import logging
import math
from functools import partial

import torch
import torch.nn as nn
from omegaconf import DictConfig, ListConfig, OmegaConf
from timm.layers import trunc_normal_ as _timm_trunc_normal_
from timm.models.vision_transformer import Block, PatchEmbed

from seamm.constants import DAYS_PER_YEAR, OPTICAL
from seamm.models.vit_ltae.pos_embed import resample_pos_embed, sincos_2d
from seamm.models.ltae import LTAE2d

_log = logging.getLogger(__name__)


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (DictConfig, ListConfig)) else v


def _trunc_normal_(tensor, std):
    # Truncates at +-1 std (not the usual +-2).
    _timm_trunc_normal_(tensor, mean=0.0, std=std, a=-std, b=std)


def neck_scales_for(n_levels: int) -> list[float]:
    """Level i is rescaled by [4, 2, 1, 0.5][int(4 i / n_levels)]."""
    return [[4, 2, 1, 0.5][int(4 * i / n_levels)] for i in range(n_levels)]


class ViTLTAE(nn.Module):
    """ViT per frame -> L-TAE over time (last output layer) -> projector (avg pool + MLP)."""

    def __init__(
        self,
        input_bands: dict,
        sensor: str = OPTICAL,
        input_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        output_layers: list[int] = (3, 5, 7, 11),
        init_std: float = 0.02,
        projection_dim: int = 64,
        projector_hidden: int = 2048,
        positional_encoding: str | None = "geotime",
        pos_embed: str = "sincos",
        ltae_d_model: int = 256,
        ltae_n_head: int = 16,
        ltae_d_k: int = 4,
        ltae_dropout: float = 0.2,
    ):
        super().__init__()
        input_bands = _plain(input_bands)
        if not isinstance(input_bands, dict):
            input_bands = {sensor: list(input_bands)}
        if sensor not in input_bands or not input_bands[sensor]:
            raise ValueError(f"input_bands has no bands for sensor {sensor!r}")
        output_layers = list(_plain(output_layers))
        if not output_layers or max(output_layers) >= depth or min(output_layers) < 0:
            raise ValueError(f"output_layers {output_layers} must lie in [0, {depth - 1}]")
        if pos_embed not in ("sincos", "zero"):
            raise ValueError(f"pos_embed must be 'sincos' or 'zero', got {pos_embed!r}")
        if positional_encoding not in ("geotime", "normal", None):
            raise ValueError(f"unknown positional_encoding {positional_encoding!r}")

        self.sensor = sensor
        self.input_bands = {sensor: list(input_bands[sensor])}
        self.in_chans = len(self.input_bands[sensor])
        self.input_size = int(input_size)
        self.patch_size = int(patch_size)
        self.embed_dim = self.width = int(embed_dim)
        self.output_layers = output_layers
        self.init_std = init_std
        self.pos_embed_kind = pos_embed
        self.group_names = [sensor]
        self.n_groups = 1

        self.patch_embed = PatchEmbed(self.input_size, self.patch_size, in_chans=self.in_chans,
                                      embed_dim=embed_dim, strict_img_size=False)
        self.grid = (self.input_size // self.patch_size,) * 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if pos_embed == "sincos":
            pe = sincos_2d(embed_dim, *self.grid, cls_token=True).unsqueeze(0)
        else:
            pe = torch.zeros(1, self.grid[0] * self.grid[1] + 1, embed_dim)
        self.register_buffer("pos_embed", pe)

        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, qkv_bias=qkv_bias, norm_layer=norm_layer)
             for _ in range(depth)]
        )
        self.norm = norm_layer(embed_dim)
        self.apply(self._init_weights)
        self._fix_init_weight()

        self.tmap = LTAE2d(
            in_channels=embed_dim,
            d_model=ltae_d_model,
            n_head=ltae_n_head,
            mlp=[ltae_d_model, embed_dim],
            dropout=ltae_dropout,
            return_att=True,
            d_k=ltae_d_k,
            positional_encoding=positional_encoding,
            layer_norm=True,
        )
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(embed_dim, projector_hidden),
            nn.LayerNorm(projector_hidden),
            nn.GELU(),
            nn.Linear(projector_hidden, projector_hidden),
            nn.LayerNorm(projector_hidden),
            nn.GELU(),
            nn.Linear(projector_hidden, projection_dim),
        )
        self.projector.apply(self._init_weights)

        self.output_dims = [embed_dim] * len(output_layers)
        self.neck_scales = neck_scales_for(len(output_layers))

    def _fix_init_weight(self):
        for layer_id, layer in enumerate(self.blocks):
            layer.attn.proj.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))
            layer.mlp.fc2.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            _trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def full_mask(self) -> torch.Tensor:
        return torch.ones(1, 1, dtype=torch.bool)

    def _n_masks(self, masks) -> int:
        if masks is None:
            return 1
        if masks.dim() != 2 or masks.shape[1] != 1 or not bool(masks.all()):
            raise ValueError("ViTLTAE has a single group; only full masks [K, 1] are supported")
        return masks.shape[0]

    def forward(self, x: dict, masks: torch.Tensor | None = None, out: str = "pooled"):
        """out="pooled": [K, B, D] (mean of the L-TAE map); out="features": list of [B, D, h, w];
        out="encode": the dict of `encode`."""
        k = self._n_masks(masks)
        if out == "pooled":
            z = self.encode(x)["map"].mean(dim=(-2, -1))
            return z.unsqueeze(0).expand(k, -1, -1)
        if out == "features":
            enc = self.encode(x)
            return self.collapse_time(enc["frames"], enc["att"])
        if out == "encode":
            return self.encode(x)
        raise ValueError(f"ViTLTAE does not support out={out!r}")

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """[B, D, h, w] map (avg-pooled) or [B, D] vector -> [B, projection_dim]."""
        return self.projector(z) if z.dim() == 4 else self.projector[2:](z)

    def frames_of(self, x: dict) -> torch.Tensor:
        frames = x["frames"].get(self.sensor)
        if frames is None:
            raise KeyError(f"ViTLTAE encodes sensor {self.sensor!r}, input has {list(x['frames'])}")
        if frames.dim() == 4:
            frames = frames.unsqueeze(2)
        return frames

    def padding_mask(self, x: dict) -> torch.Tensor:
        """BoolTensor[B, T], True = padded/invalid frame."""
        frames = self.frames_of(x)
        pad = frames.detach().abs().amax(dim=(1, 3, 4)) == 0
        slot = x.get("slot", {}).get(self.sensor)
        if slot is not None:
            slot = slot.to(pad.device)
            has_slots = (slot >= 0).any(dim=1, keepdim=True)
            pad = pad | ((slot < 0) & has_slots)
        return pad

    def batch_positions(self, x: dict, B: int, T: int, device) -> dict:
        doy = x.get("doy", {}).get(self.sensor)
        doy = torch.zeros(B, T, device=device) if doy is None else doy.to(device).float()
        lat = x.get("lat", torch.zeros(B)).to(device).float().reshape(B)
        lon = x.get("lon", torch.zeros(B)).to(device).float().reshape(B)
        # "normal" encodes days within the year, not days since a reference date.
        return {"doy": doy, "lat": lat / 90.0, "lon": lon / 180.0, "time_linear": doy * DAYS_PER_YEAR}

    def _pos_embed_for(self, grid: tuple[int, int]) -> torch.Tensor:
        return resample_pos_embed(self.pos_embed, grid, self.grid, num_prefix=1)

    def encode(self, x: dict, pad_mask: torch.Tensor | None = None) -> dict:
        """Returns dict(map=[B, D, h, w] L-TAE output, frames=list of [B, T, D, h, w] per output
        layer, pad_mask=[B, T], att=[n_head, B, T, h, w])."""
        frames = self.frames_of(x)
        B, C, T, H, W = frames.shape
        if C != self.in_chans:
            raise ValueError(f"expected {self.in_chans} {self.sensor} channels, got {C}")
        if pad_mask is None:
            pad_mask = self.padding_mask(x)
        pad_mask = pad_mask.to(frames.device).bool()
        grid = (H // self.patch_size, W // self.patch_size)

        h = self.patch_embed(frames.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W))
        h = torch.cat([self.cls_token.expand(h.shape[0], -1, -1), h], dim=1)
        h = h + self._pos_embed_for(grid).to(h.dtype)

        maps = {}
        last = len(self.blocks) - 1
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i == last:
                h = self.norm(h)
            if i in self.output_layers:
                maps[i] = h[:, 1:].transpose(1, 2).reshape(B, T, -1, *grid)
        per_layer = [maps[i] for i in self.output_layers]

        out, att = self.tmap(
            per_layer[-1].permute(0, 2, 1, 3, 4),
            batch_positions=self.batch_positions(x, B, T, frames.device),
            pad_mask=pad_mask,
        )
        return {"map": out, "frames": per_layer, "pad_mask": pad_mask, "att": att}

    @staticmethod
    def collapse_time(feature_maps: list[torch.Tensor], att: torch.Tensor) -> list[torch.Tensor]:
        """Head h weights its channel group by att_h(t), summed over T."""
        n_heads = att.shape[0]
        collapsed = []
        for fm in feature_maps:
            B, T, C, Hf, Wf = fm.shape
            if (Hf, Wf) != tuple(att.shape[-2:]):
                a = nn.functional.interpolate(att.reshape(-1, 1, *att.shape[-2:]), size=(Hf, Wf),
                                              mode="bilinear", align_corners=False)
                a = a.reshape(n_heads, B, T, 1, Hf, Wf)
            else:
                a = att.unsqueeze(3)
            a = a.to(fm.dtype)
            if C % n_heads == 0:
                f = fm.reshape(B, T, n_heads, C // n_heads, Hf, Wf).permute(2, 0, 1, 3, 4, 5)
                f = (f * a).sum(dim=2)  # [heads, B, C/heads, h, w]
                collapsed.append(f.permute(1, 0, 2, 3, 4).reshape(B, C, Hf, Wf))
            else:
                collapsed.append((fm * a.mean(dim=0)).sum(dim=1))
        return collapsed

    def load_pretrained(self, path: str, logger=None, keep_sincos_pos_embed: bool = False) -> dict:
        """Load a checkpoint ({"state_dict"}, {"model"} or a raw state dict).

        Weights whose shape differs are skipped and reported. The checkpoint's pos_embed is loaded
        (resampled to this grid, and kept even if all zero) unless `keep_sincos_pos_embed`, which
        keeps this model's own sin-cos code.
        """
        log = logger or _log
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt
        if isinstance(ckpt, dict):
            if isinstance(ckpt.get("state_dict"), dict):
                sd = ckpt["state_dict"]
            elif isinstance(ckpt.get("model"), dict):
                sd = ckpt["model"]
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        own = self.state_dict()
        if not any(k in own for k in sd) and any(k.startswith("model.") for k in sd):
            sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}

        if "pos_embed" in sd:
            if keep_sincos_pos_embed:
                sd.pop("pos_embed")
            else:
                pe = sd["pos_embed"]
                n_old = pe.shape[1] - 1
                side = int(round(n_old ** 0.5))
                if side * side == n_old and pe.shape[-1] == self.embed_dim:
                    sd["pos_embed"] = resample_pos_embed(pe, self.grid, (side, side), num_prefix=1)
                if float(sd["pos_embed"].abs().max()) == 0.0:
                    log.warning("%s: checkpoint pos_embed is all zero (trained without spatial "
                                "positions); loading it as is", path)

        shape_mismatch = [k for k, v in sd.items() if k in own and tuple(v.shape) != tuple(own[k].shape)]
        unexpected = [k for k in sd if k not in own]
        loadable = {k: v for k, v in sd.items() if k in own and k not in shape_mismatch}
        self.load_state_dict(loadable, strict=False)
        missing = [k for k in own if k not in loadable]
        log.info("Loaded %d/%d tensors from %s", len(loadable), len(own), path)
        for name, keys in (("missing", missing), ("unexpected", unexpected), ("shape mismatch", shape_mismatch)):
            if keys:
                log.warning("%s keys (%d): %s", name, len(keys), keys)
        return {"missing": missing, "unexpected": unexpected, "shape_mismatch": shape_mismatch}
