"""AnySat (Astruc et al., CVPR 2025) as a frozen reference encoder with its own temporal attention.

Every sensor series goes through AnySat's per-pixel L-TAE (dates in days), the resulting pixel maps are
grouped into patches of patch_size metres (10 m pixels), encoded by the sub-patch transformer, concatenated
over sensors and processed by the joint transformer whose last block fuses the sensors.
"""

import logging

import numpy as np
import torch

from seamm.constants import DAYS_PER_YEAR
from seamm.models.gfm.anysat.modules import AnyCore
from seamm.models.gfm.base import GFMEncoder, load_matching
from seamm.utils.misc import recompute

log = logging.getLogger(__name__)

SENSOR_MODALITY = {"optical": "s2", "sar": "s1-asc"}
SENSOR_BANDS = {"optical": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"], "sar": ["VV", "VH"]}
FEATURE_MODES = ("layers", "pyramid", "dense")
DATE_MODES = ("reference", "doy", "zero")


def _to_map(tokens: torch.Tensor, g: int) -> torch.Tensor:
    """[B, g*g, C] -> [B, C, g, g]."""
    b, _, c = tokens.shape
    return tokens.transpose(1, 2).reshape(b, c, g, g)


def subpatch_map(subs: torch.Tensor, g: int, s: int) -> torch.Tensor:
    """Sub-patch tokens [B, g*g, s*s, C] -> pixel map [B, C, g*s, g*s]."""
    b, _, _, c = subs.shape
    return subs.view(b, g, g, s, s, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, g * s, g * s)


def dense_map(patches: torch.Tensor, subs: torch.Tensor, g: int, s: int) -> torch.Tensor:
    """AnySat 'dense' output: patch token and sub-patch token of every pixel, [B, 2C, g*s, g*s]."""
    both = torch.cat([patches[:, :, None].expand(-1, -1, subs.shape[2], -1), subs], dim=-1)
    return subpatch_map(both, g, s)


class AnySatEncoder(GFMEncoder):
    """patch_size: metres per patch (multiple of 10; the grid side is H / (patch_size / 10)).
    feature_mode: layers (4 patch-grid maps: outputs of the joint blocks `output_layers`, 0-based, averaged
    over sensors, plus the fused final map), pyramid (like layers with the first map replaced by the
    full-resolution sub-patch map) or dense (AnySat's own 2D dense map, one level).
    date_mode: reference (days since reference_date, 0 if null), doy (day of year) or zero.
    ltae_rows: maximum pixel-date rows per L-TAE call (bounds memory, the result does not change).
    grad_checkpoint: when the encoder is trained, samples are encoded in groups of this many and each group is
    recomputed in backward instead of keeping its activations (0: off; the result does not change)."""

    native_temporal = True

    def __init__(self, input_bands: dict, input_size: int | None = None, weights: str | None = None,
                 patch_size: int = 40, feature_mode: str = "layers", output_layers=(1, 3, 5),
                 date_mode: str = "reference", reference_date: str | None = None, ltae_rows: int | None = 131072,
                 embed_dim: int = 768, depth: int = 6, num_heads: int = 12, ltae_heads: int = 16, ltae_d_k: int = 8,
                 grad_checkpoint: int = 1):
        super().__init__(input_bands, input_size, weights)
        for s, bands in self.input_bands.items():
            if s not in SENSOR_MODALITY:
                raise ValueError(f"AnySat reads the sensors {sorted(SENSOR_MODALITY)}, got {s!r}")
            if bands != SENSOR_BANDS[s]:
                raise ValueError(f"input_bands[{s!r}] must be exactly {SENSOR_BANDS[s]}, got {bands}")
        if patch_size % 10 or patch_size <= 0:
            raise ValueError(f"patch_size is in metres at 10 m pixels, a positive multiple of 10: got {patch_size}")
        if feature_mode not in FEATURE_MODES or date_mode not in DATE_MODES:
            raise ValueError(f"feature_mode in {FEATURE_MODES}, date_mode in {DATE_MODES}")
        self.output_layers = tuple(int(i) for i in output_layers)
        if any(not 0 <= i < depth for i in self.output_layers):
            raise ValueError(f"output_layers must be in [0, {depth}), got {list(self.output_layers)}")
        self.patch_size, self.scale = int(patch_size), int(patch_size) // 10
        self.feature_mode, self.date_mode = feature_mode, date_mode
        self.ltae_rows = ltae_rows
        self.grad_checkpoint = int(grad_checkpoint or 0)
        self.reference_days = None
        if reference_date:
            self.reference_days = int((np.datetime64(str(reference_date), "D") - np.datetime64("1970-01-01", "D")).astype(int))
        self.model = AnyCore([SENSOR_MODALITY[s] for s in self.input_bands], embed_dim, depth, num_heads,
                             ltae_heads=ltae_heads, ltae_d_k=ltae_d_k)
        self.width = embed_dim
        n = len(self.output_layers) + 1
        steps = [self.scale / 2 ** k for k in range(n)]  # patch-grid maps rescaled to H, H/2, H/4, ...
        if feature_mode == "layers":
            self.output_dims, self.neck_scales = [embed_dim] * n, steps
        elif feature_mode == "pyramid":
            self.output_dims, self.neck_scales = [embed_dim] * n, [1.0] + steps[1:]
        else:
            self.output_dims, self.neck_scales = [2 * embed_dim], None
        self.init_weights()

    def _dates(self, x: dict, sensor: str) -> torch.Tensor:
        if self.date_mode == "doy":
            return x["doy"][sensor].float() * DAYS_PER_YEAR
        if self.date_mode == "reference" and self.reference_days is not None:
            return x["days"][sensor].float() - self.reference_days
        return torch.zeros(x["slot"][sensor].shape, dtype=torch.float32, device=x["slot"][sensor].device)

    def _groups(self, x: dict):
        """Samples grouped by their number of valid frames per sensor: {counts: [sample indices]}."""
        sensors = [s for s in self.input_bands if s in x["frames"]]
        counts = torch.stack([(x["slot"][s] >= 0).sum(1) for s in sensors], dim=1).tolist()
        groups = {}
        for b, c in enumerate(counts):
            if not any(c):
                raise ValueError(f"sample {b} has no valid frame in {sensors}")
            groups.setdefault(tuple(c), []).append(b)
        return sensors, groups

    def _gather(self, x: dict, sensor: str, idx: list, count: int):
        """Valid frames [Bg, count, C, H, W] and dates [Bg, count] of the samples `idx`."""
        valid = x["slot"][sensor] >= 0
        dates = self._dates(x, sensor)
        frames = x["frames"][sensor]
        if count == frames.shape[2]:
            sel = torch.as_tensor(idx, device=frames.device)
            return frames[sel].permute(0, 2, 1, 3, 4), dates[sel]
        f, d = [], []
        for b in idx:
            keep = valid[b].nonzero().flatten()
            f.append(frames[b][:, keep].permute(1, 0, 2, 3))
            d.append(dates[b][keep])
        return torch.stack(f), torch.stack(d)

    def _run(self, x: dict, features: bool):
        sensors, groups = self._groups(x)
        B = x["frames"][sensors[0]].shape[0]
        out = None
        for counts, idx in groups.items():
            frames, dates = {}, {}
            for s, c in zip(sensors, counts):
                if c:
                    m = SENSOR_MODALITY[s]
                    frames[m], dates[m] = self._gather(x, s, idx, c)
            keep_sub = None
            if features and self.feature_mode != "layers":
                keep_sub = "s2" if "s2" in frames else next(iter(frames))
            r = self._encode_group(frames, dates, self.output_layers if features else (), keep_sub)
            h = next(iter(frames.values())).shape[-1]
            res = self._maps(r, h // self.scale) if features else [r["cls"]]
            if out is None:
                out = [t.new_empty((B,) + tuple(t.shape[1:])) for t in res]
            sel = torch.as_tensor(idx, device=res[0].device)
            for o, t in zip(out, res):
                o[sel] = t
        return out

    def _encode_group(self, frames: dict, dates: dict, layers, keep_sub) -> dict:
        kw = dict(layers=layers, subpatch_modality=keep_sub, max_rows=self.ltae_rows)
        n = next(iter(frames.values())).shape[0]
        k = self.grad_checkpoint
        if not (k and torch.is_grad_enabled() and any(p.requires_grad for p in self.model.parameters())):
            return self.model(frames, dates, self.scale, **kw)
        parts = [recompute(self.model, {m: f[i:i + k] for m, f in frames.items()},
                           {m: d[i:i + k] for m, d in dates.items()}, self.scale, **kw) for i in range(0, n, k)]
        return {"cls": torch.cat([p["cls"] for p in parts]), "patches": torch.cat([p["patches"] for p in parts]),
                "layers": [torch.cat(ls) for ls in zip(*[p["layers"] for p in parts])],
                "subpatches": None if parts[0]["subpatches"] is None else torch.cat([p["subpatches"] for p in parts])}

    def _maps(self, r: dict, g: int) -> list:
        if self.feature_mode == "dense":
            return [dense_map(r["patches"], r["subpatches"], g, self.scale)]
        maps = [_to_map(t, g) for t in r["layers"]] + [_to_map(r["patches"], g)]
        if self.feature_mode == "pyramid":
            maps[0] = subpatch_map(r["subpatches"], g, self.scale)
        return maps

    def features(self, x: dict) -> list:
        return self._run(x, True)

    def pooled(self, x: dict) -> torch.Tensor:
        return self._run(x, False)[0]

    def load_pretrained(self, path: str, logger=None) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        ckpt = ckpt.get("state_dict", ckpt)
        mine = {f"projector_{m}." for m in self.model.modalities}
        state, skipped = {}, 0
        for k, v in ckpt.items():
            if k.startswith("projector_") and not k.startswith(tuple(mine)):
                skipped += 1
            else:
                state[f"model.{k}"] = v
        summary = load_matching(self, state, path, logger)
        (logger or log).info(f"  skipped {skipped} tensors of projectors of modalities not used here")
        summary["skipped"] = skipped
        return summary
