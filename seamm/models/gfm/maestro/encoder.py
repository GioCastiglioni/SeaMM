# Adapted from https://github.com/IGNF/MAESTRO (maestro/ssl/mae.py, maestro/ssl/mim.py, Apache-2.0).
"""MAESTRO encoder (group fusion), frozen, for dense and pooled downstream use.

Every date of every sensor is a set of tokens of the model: a sensor group (S2, S1) is encoded by its own
transformer over all its dates and tokens, then `inter_depth` shared blocks mix the groups. The model
works on crops of `crop_size` pixels (16 px = 160 m at 10 m); larger images are tiled into crops, encoded
independently and stitched back into one map at patch resolution. Dates enter as (year, day of year, hour)
encodings relative to a reference date; padded frames (slot -1) are dropped, not encoded.
"""

import logging
import pickle
import types

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from seamm.models.gfm.base import GFMEncoder, load_matching
from seamm.models.gfm.maestro.layers import Patchify, encode_dates, posemb_sincos_2d, reshape_encoding
from seamm.models.gfm.maestro.vit import Transformer
from seamm.utils.misc import recompute

log = logging.getLogger(__name__)

# SeaMM sensor -> (modality name of the checkpoint, group name of the checkpoint)
SENSORS = {"optical": ("s2", "s2"), "sar": ("s1_asc", "s1"), "sar_desc": ("s1_des", "s1")}
DEFAULT_NUM_DATES = {"optical": 16, "sar": 4, "sar_desc": 4}
DEFAULT_NORM_FAC = {"optical": 10000.0, "sar": 20.0, "sar_desc": 20.0}
FALLBACK_YEAR = 2019


def civil_from_days(days: Tensor) -> tuple[Tensor, Tensor]:
    """Days since 1970-01-01 (int64) -> (year, day of year with 1 January = 1), proleptic Gregorian."""
    z = days + 719468
    era = torch.div(z, 146097, rounding_mode="floor")
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy_mar = doe - (365 * yoe + yoe // 4 - yoe // 100)  # 1 March = 0
    mp = (5 * doy_mar + 2) // 153
    month = mp + torch.where(mp < 10, 3, -9)
    year = yoe + era * 400 + (month <= 2)
    leap = ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)
    doy = torch.where(month <= 2, doy_mar - 305, doy_mar + 60 + leap.long())
    return year, doy


class _Stub:
    """Stands in for classes of the original package stored in a Lightning checkpoint (hyper-parameters)."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("maestro", "hydra_zen", "omegaconf", "pytorch_lightning", "lightning"):
            return _Stub
        return super().find_class(module, name)


_STUB_PICKLE = types.ModuleType("stub_pickle")
for _name in ("load", "loads", "dump", "dumps", "UnpicklingError", "HIGHEST_PROTOCOL"):
    setattr(_STUB_PICKLE, _name, getattr(pickle, _name))
_STUB_PICKLE.Unpickler = _Unpickler


def read_checkpoint(path: str) -> dict:
    """State dict of a MAESTRO Lightning checkpoint, loaded lazily (memory-mapped) when possible."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as e:  # hyper-parameters of the checkpoint hold config objects of the original package
        log.info(f"weights_only load failed ({type(e).__name__}); loading with stubbed config classes")
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True, pickle_module=_STUB_PICKLE)
    return ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt


class MAESTRO(GFMEncoder):
    native_temporal = True
    group_names = ("all",)

    def __init__(self, input_bands: dict, input_size: int | None = 128, weights: str | None = None,
                 embed_dim: int = 768, depth: int = 12, inter_depth: int = 3, heads: int = 12, dim_head: int = 64,
                 mlp_ratio: int = 4, crop_size: int = 16, patch_size: int = 2, grid_pos_enc: int = 256,
                 date_dim: int = 8, num_dates: dict | None = None, norm_fac: dict | None = None,
                 output_layers=(3, 6, 9, 12), neck_scales=(2, 1, 0.5, 0.25), crop_batch: int = 32,
                 ref_date="auto", weights_key: str = "model", grad_checkpoint: bool = True):
        """num_dates: dates per sensor the model is used with (longer series are thinned to it, shorter ones are
        used as they are). norm_fac: the raw values are divided by it (MAESTRO normalises only so).
        ref_date: "auto" (1 July of the year of the median date of the sample) or [year, day of year, hour].
        crop_batch: crops encoded together (memory); with grad_checkpoint, when the encoder is trained each such
        chunk is recomputed in backward instead of keeping its activations. weights_key: "model" or "ema_model" of the checkpoint."""
        super().__init__(input_bands, input_size, weights)
        unknown = [s for s in self.input_bands if s not in SENSORS]
        if unknown:
            raise ValueError(f"MAESTRO has no modality for the sensors {unknown}; use {list(SENSORS)}")
        if crop_size % patch_size:
            raise ValueError("crop_size must be a multiple of patch_size")
        self.embed_dim, self.depth, self.inter_depth = embed_dim, depth, inter_depth
        self.group_depth = depth - inter_depth
        self.crop_size, self.patch_size = crop_size, patch_size
        self.grid = crop_size // patch_size
        self.date_dim = date_dim
        self.num_dates = {**DEFAULT_NUM_DATES, **(dict(num_dates) if num_dates else {})}
        self.norm_fac = {**DEFAULT_NORM_FAC, **(dict(norm_fac) if norm_fac else {})}
        self.output_layers = [int(k) for k in output_layers]
        if not self.output_layers or any(not 1 <= k <= depth for k in self.output_layers):
            raise ValueError(f"output_layers must lie in [1, {depth}], got {self.output_layers}")
        self.neck_scales = None if neck_scales is None else [float(s) for s in neck_scales]
        self.output_dims = [embed_dim] * len(self.output_layers)
        self.width = embed_dim
        self.crop_batch = int(crop_batch)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.ref_date = ref_date if ref_date == "auto" else [float(v) for v in ref_date]
        self.weights_key = weights_key
        self._warned = set()

        self.sensors = list(self.input_bands)
        self.groups = {}
        for s in self.sensors:
            self.groups.setdefault(SENSORS[s][1], []).append(s)
        self.patch_embed = nn.ModuleDict(
            {SENSORS[s][0]: Patchify(len(self.input_bands[s]), embed_dim, patch_size) for s in self.sensors})
        self.encoder = nn.ModuleDict({g: Transformer(embed_dim, self.group_depth, heads, dim_head, embed_dim * mlp_ratio)
                                      for g in self.groups})
        self.encoder_inter = (Transformer(embed_dim, inter_depth, heads, dim_head, embed_dim * mlp_ratio)
                              if inter_depth else None)
        pos = reshape_encoding(posemb_sincos_2d(grid_pos_enc, grid_pos_enc, embed_dim, date_dim), self.grid)
        self.register_buffer("pos_encoding", pos.float(), persistent=False)  # [1, 1, grid**2, embed_dim]
        self.init_weights()

    def load_pretrained(self, path: str, logger=None) -> dict:
        sd = read_checkpoint(path)
        prefix = self.weights_key + "."
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if not sd:
            raise KeyError(f"{path} has no tensors under '{prefix}'")
        used = tuple([f"patch_embed.{SENSORS[s][0]}." for s in self.sensors] + [f"encoder.{g}." for g in self.groups]
                     + (["encoder_inter."] if self.encoder_inter is not None else []))
        keep = {k: v for k, v in sd.items() if k.startswith(used)}
        (logger or log).info(f"MAESTRO: {len(keep)} of {len(sd)} '{self.weights_key}' tensors belong to the modalities "
                             f"in use ({[SENSORS[s][0] for s in self.sensors]}); decoder, heads, mask tokens and the "
                             f"other modalities are left out")
        summary = load_matching(self, keep, path, logger)
        if summary["missing"] or summary["shape_mismatch"]:
            raise RuntimeError(f"MAESTRO: {len(summary['missing'])} tensors missing and {len(summary['shape_mismatch'])} "
                               f"with another shape in {path}, e.g. {(summary['missing'] or summary['shape_mismatch'])[:3]}")
        return summary

    # dates ---------------------------------------------------------------------------------------------

    def _ref(self, days: Tensor) -> Tensor:
        """Reference date [B, 1, 3] (year, doy, hour) from the epoch days [B, n] of all the sensors of a sample."""
        B = days.shape[0]
        if self.ref_date != "auto":
            return torch.tensor(self.ref_date, dtype=torch.float32, device=days.device).expand(B, 1, 3)
        years = []
        for b in range(B):
            d = days[b][days[b] > 0].round().long()
            years.append(int(civil_from_days(d.median().reshape(1))[0]) if d.numel() else FALLBACK_YEAR)
        ref = torch.tensor([[y, 182, 0] for y in years], dtype=torch.float32, device=days.device)
        return ref[:, None]

    @staticmethod
    def _dates(days: Tensor, ref: Tensor) -> Tensor:
        """Epoch days [B, n] -> (year, doy, hour) [B, n, 3] float32; undated frames (day <= 0, e.g. So2Sat)
        take the reference date."""
        d = days.round().long()
        year, doy = civil_from_days(d)
        dates = torch.stack([year, doy, torch.zeros_like(doy)], -1).float()
        return torch.where((d > 0)[..., None], dates, ref.expand_as(dates))

    # encoder -------------------------------------------------------------------------------------------

    def _split(self, x: Tensor, tok: dict, sensors: list) -> dict:
        """[n, sum(D*L), C] of one group -> {sensor: [n, D, L, C]}."""
        out, i = {}, 0
        for s in sensors:
            D, L = tok[s].shape[1:3]
            out[s] = x[:, i:i + D * L].unflatten(1, (D, L))
            i += D * L
        return out

    def _encode_chunk(self, crops: dict, date_enc: dict, levels: list) -> list:
        """crops {sensor: [n, D, C, crop, crop]}, date_enc {sensor: [n, D, 1, C]} -> per level [n, L, C], the
        tokens averaged over dates and then over sensors."""
        tok = {}
        for s, f in crops.items():
            tok[s] = self.patch_embed[SENSORS[s][0]](f) + self.pos_encoding + date_enc[s]
        groups = {g: [s for s in ss if s in tok] for g, ss in self.groups.items()}
        groups = {g: ss for g, ss in groups.items() if ss}
        want_group = {k: None for k in levels if k <= self.group_depth}
        want_inter = {k - self.group_depth: None for k in levels if k > self.group_depth}
        stream, final = {}, {}
        for g, ss in groups.items():
            col = dict.fromkeys(want_group)
            final[g] = self.encoder[g](torch.cat([tok[s].flatten(1, 2) for s in ss], 1), collect=col)
            stream[g] = col
        if self.encoder_inter is not None:
            sizes = [final[g].shape[1] for g in groups]
            col = dict.fromkeys(want_inter)
            out = self.encoder_inter(torch.cat(list(final.values()), 1), collect=col)
            col = {k: (out if k == self.inter_depth else v) for k, v in col.items()}  # the last block's output is normed
            final = dict(zip(groups, out.split(sizes, 1)))
            inter = {k: dict(zip(groups, v.split(sizes, 1))) for k, v in col.items()}
        results = []
        for k in levels:
            per_sensor = {}
            for g, ss in groups.items():
                if k > self.group_depth:
                    x = inter[k - self.group_depth][g]
                elif k == self.depth:  # no shared blocks: the normed output of the group transformer
                    x = final[g]
                else:
                    x = stream[g][k]
                per_sensor.update(self._split(x, tok, ss))
            results.append(torch.stack([v.mean(1) for v in per_sensor.values()]).mean(0))
        return results

    def _crops(self, frames: Tensor) -> tuple[Tensor, tuple]:
        """[B, n, C, H, W] -> crops [B * gh * gw, n, C, crop, crop] (reflect-padded to a multiple of crop)."""
        B, n, C, H, W = frames.shape
        c = self.crop_size
        ph, pw = -H % c, -W % c
        if ph or pw:
            x = frames.reshape(B * n, C, H, W)
            mode = "reflect" if ph < H and pw < W else "replicate"
            frames = F.pad(x, (0, pw, 0, ph), mode=mode).reshape(B, n, C, H + ph, W + pw)
        gh, gw = (H + ph) // c, (W + pw) // c
        x = frames.reshape(B, n, C, gh, c, gw, c).permute(0, 3, 5, 1, 2, 4, 6)
        return x.reshape(B * gh * gw, n, C, c, c), (gh, gw)

    def _pick(self, n: int, k: int, sensor: str) -> Tensor:
        """k of n dates: the centre of each of k equal chunks (the median-based rule needs the pixels, see
        TemporalSubsample mode chunk_median)."""
        if sensor not in self._warned:
            self._warned.add(sensor)
            log.warning(f"MAESTRO: {n} dates of {sensor!r} > {k}; thinning to chunk centres "
                        f"(use temporal=maestro_dates for MAESTRO's own selection)")
        return torch.floor((torch.arange(k) + 0.5) * n / k).long()

    def _run(self, x: dict, levels: list) -> list:
        frames = {s: x["frames"][s] for s in self.sensors if s in x["frames"]}
        if not frames:
            raise ValueError(f"MAESTRO needs one of the sensors {self.sensors} in x['frames']")
        ref = next(iter(frames.values()))
        B, (H, W), dev = ref.shape[0], ref.shape[-2:], ref.device
        if any(f.shape[-2:] != ref.shape[-2:] for f in frames.values()):
            raise ValueError("MAESTRO: all sensors must share H and W")
        counts = torch.stack([(x["slot"][s] >= 0).sum(1) for s in frames], 1).cpu()
        if (counts.sum(1) == 0).any():
            raise ValueError("MAESTRO: a sample has no valid frame in any sensor")
        h_tok, w_tok = -(-H // self.patch_size), -(-W // self.patch_size)
        out = [None] * len(levels)
        by_count = {}
        for b in range(B):
            by_count.setdefault(tuple(counts[b].tolist()), []).append(b)
        for key, idx in by_count.items():
            sel, days, raw = {}, {}, {}
            for (s, f), n in zip(frames.items(), key):
                if n == 0:
                    continue
                per_sample = []
                for b in idx:
                    v = (x["slot"][s][b] >= 0).nonzero().flatten().cpu()
                    if n > self.num_dates[s]:
                        v = v[self._pick(n, self.num_dates[s], s)]
                    per_sample.append(v.to(dev))
                raw[s] = torch.stack([f[b][:, v].permute(1, 0, 2, 3) for b, v in zip(idx, per_sample)])
                days[s] = torch.stack([x["days"][s][b][v] for b, v in zip(idx, per_sample)])
                sel[s] = raw[s] / self.norm_fac[s]
            ref_date = self._ref(torch.cat(list(days.values()), 1))
            date_enc = {s: encode_dates(self._dates(d, ref_date), ref_date, self.embed_dim, self.date_dim, 1.0, 1)
                        for s, d in days.items()}
            crops = {s: self._crops(v) for s, v in sel.items()}
            (gh, gw) = next(iter(crops.values()))[1]
            n_crops = gh * gw
            chunks = [[] for _ in levels]
            total = len(idx) * n_crops
            again = self.grad_checkpoint and torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters())
            for i in range(0, total, self.crop_batch):
                j = min(i + self.crop_batch, total)
                img = torch.arange(i, j, device=dev) // n_crops
                args = ({s: c[0][i:j] for s, c in crops.items()}, {s: e[img] for s, e in date_enc.items()}, levels)
                res = recompute(self._encode_chunk, *args) if again else self._encode_chunk(*args)
                for acc, r in zip(chunks, res):
                    acc.append(r)
            g = self.grid
            for li, acc in enumerate(chunks):
                t = torch.cat(acc, 0).reshape(len(idx), gh, gw, g, g, -1).permute(0, 5, 1, 3, 2, 4)
                m = t.reshape(len(idx), -1, gh * g, gw * g)[:, :, :h_tok, :w_tok]
                if out[li] is None:
                    out[li] = m.new_empty(B, *m.shape[1:])
                out[li][torch.as_tensor(idx, device=dev)] = m
        return out

    def features(self, x: dict) -> list:
        return self._run(x, self.output_layers)

    def pooled(self, x: dict) -> Tensor:
        return self._run(x, [self.depth])[0].mean((2, 3))
