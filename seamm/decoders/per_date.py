"""Per-date decoder (PANGAEA multi-temporal protocol).

Each date is encoded alone: the B x T frames become N <= B*T single-frame inputs that keep their
own slot, so the encoder's full mask only finds that frame's group. Invalid frames (slot -1:
padding or dropped) are not encoded. Per-date maps are scattered back to [B, T, C, h, w],
aggregated over T per pyramid level, then fed to the UperNet head (segmentation) or to a linear /
MLP head on the pooled embedding (classification).

Aggregators (all respect the valid-frame mask):
- 'ltae': one LTAE2d per level (independent weights, output channels = level channels). Date
  encoding: 'normal' (sinusoidal code, T=1000, of days since the dataset's `reference_date`),
  'doy' (same code of the day of year) or None.
- 'linear': one nn.Linear(n_frames, 1) shared by all levels; invalid frames are zeroed and shorter
  sequences are zero-padded to n_frames.
- 'mean': mean over valid frames.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seamm.constants import DAYS_PER_YEAR, SENSORS
from seamm.decoders.neck import Feature2Pyramid
from seamm.decoders.probes import make_cls_head
from seamm.decoders.upernet import EncoderDecoder, UperNetHead, spatial_size
from seamm.models.ltae import LTAE2d


POSITIONAL_ENCODINGS = (None, "normal", "doy")


def reference_epoch_days(reference_date: str) -> int:
    return int((np.datetime64(str(reference_date), "D") - np.datetime64("1970-01-01", "D")).astype(int))


class TemporalAggregator(nn.Module):
    """Aggregates a list of per-level tensors [B, T, C, h, w] over T -> [B, C, h, w]."""

    def __init__(self, kind: str, channels: list[int], n_frames: int | None = None, n_head: int = 16,
                 d_k: int = 4, d_model: int | None = None, dropout: float = 0.2,
                 positional_encoding: str | None = None):
        super().__init__()
        self.kind = kind
        self.n_frames = n_frames
        self.positional_encoding = positional_encoding
        if kind == "ltae":
            if positional_encoding not in POSITIONAL_ENCODINGS:
                raise ValueError(f"positional_encoding must be one of {POSITIONAL_ENCODINGS}")
            mods = []
            for c in channels:
                dm = int(d_model) if d_model else int(c)
                if c % n_head or dm % n_head:
                    raise ValueError(f"LTAE needs channels ({c}) and d_model ({dm}) divisible by n_head ({n_head})")
                mods.append(LTAE2d(in_channels=int(c), n_head=n_head, d_k=d_k, mlp=[dm, int(c)], dropout=dropout,
                                   d_model=dm, T=1000, return_att=False,
                                   positional_encoding="normal" if positional_encoding else None))
            self.ltae = nn.ModuleList(mods)
        elif kind == "linear":
            if not n_frames:
                raise ValueError("aggregator='linear' needs n_frames")
            self.linear = nn.Linear(int(n_frames), 1)
        elif kind != "mean":
            raise ValueError(f"aggregator must be 'ltae', 'linear' or 'mean', got {kind}")

    def forward(self, feats: list, valid: torch.Tensor, days: torch.Tensor | None = None) -> list:
        """days [B, T]: time position of each frame (ignored without a positional encoding)."""
        out = []
        for i, f in enumerate(feats):
            B, T = f.shape[:2]
            vm = valid.to(f.dtype).view(B, T, 1, 1, 1)
            if self.kind == "mean":
                out.append((f * vm).sum(1) / vm.sum(1).clamp_min(1))
            elif self.kind == "linear":
                if T > self.n_frames:
                    raise ValueError(f"{T} frames for a linear aggregator built for {self.n_frames}")
                f = F.pad(f * vm, (0, 0, 0, 0, 0, 0, 0, self.n_frames - T))
                out.append(self.linear(f.permute(0, 2, 3, 4, 1)).squeeze(-1))
            else:
                bp = {"time_linear": days} if self.positional_encoding else None
                out.append(self.ltae[i](f.permute(0, 2, 1, 3, 4), batch_positions=bp, pad_mask=~valid))
        return out


def _ordered_sensors(frames: dict) -> list[str]:
    return [s for s in SENSORS if s in frames] + sorted(s for s in frames if s not in SENSORS)


def _select(x: dict, sensors: list[str], b: torch.Tensor, t: dict) -> dict:
    """Single-frame inputs: rows (b[n], t[s][n]) of each sensor; frames [N, C, 1, H, W]."""
    sub = {
        "frames": {s: x["frames"][s][b, :, t[s]].unsqueeze(2) for s in sensors},
        "slot": {s: x["slot"][s][b, t[s]].unsqueeze(1) for s in sensors},
        "doy": {s: x["doy"][s][b, t[s]].unsqueeze(1) for s in sensors},
        "lat": x["lat"][b],
        "lon": x["lon"][b],
    }
    if x.get("band_mask"):
        sub["band_mask"] = {s: x["band_mask"][s][b] for s in sensors if s in x["band_mask"]}
    return sub


def split_dates(x: dict, sensor_mode: str = "paired", time_key: str = "doy"):
    """Returns (calls, T, valid [B, T], time [B, T]); each call is (sub_x, b_idx, t_idx): the
    single-frame input of the valid dates and their positions in the [B, T] grid. `time` is
    x[time_key] ("doy", or "days" since 1970-01-01) on that grid, 0 where invalid.

    paired: date t holds frame t of every sensor (all sensors must have the same T); a date is
            valid when any sensor has a slot there.
    separate: every (sensor, frame) is its own date; dates are ordered sensor-major.
    """
    sensors = _ordered_sensors(x["frames"])
    B = x["lat"].shape[0]
    if sensor_mode == "paired":
        Ts = {s: x["frames"][s].shape[2] for s in sensors}
        if len(set(Ts.values())) != 1:
            raise ValueError(f"sensor_mode='paired' needs the same number of frames per sensor, got {Ts}")
        T = Ts[sensors[0]]
        per_sensor = [x["slot"][s] >= 0 for s in sensors]
        valid = torch.stack(per_sensor).any(0)
        doy = torch.zeros(B, T, device=valid.device)
        for s, v in zip(reversed(sensors), reversed(per_sensor)):  # first sensor wins
            doy = torch.where(v, x[time_key][s].float(), doy)
        b, t = valid.nonzero(as_tuple=True)
        calls = [(_select(x, sensors, b, {s: t for s in sensors}), b, t)] if b.numel() else []
        return calls, T, valid, doy
    if sensor_mode == "separate":
        calls, valids, doys, offset = [], [], [], 0
        for s in sensors:
            v = x["slot"][s] >= 0
            b, t = v.nonzero(as_tuple=True)
            if b.numel():
                calls.append((_select(x, [s], b, {s: t}), b, t + offset))
            valids.append(v)
            doys.append(torch.where(v, x[time_key][s].float(), torch.zeros_like(x[time_key][s].float())))
            offset += v.shape[1]
        return calls, offset, torch.cat(valids, 1), torch.cat(doys, 1)
    raise ValueError(f"sensor_mode must be 'paired' or 'separate', got {sensor_mode}")


def _chunks(sub_x: dict, size: int):
    n = sub_x["lat"].shape[0]
    for i in range(0, n, size):
        sl = slice(i, i + size)
        chunk = {
            "frames": {s: v[sl] for s, v in sub_x["frames"].items()},
            "slot": {s: v[sl] for s, v in sub_x["slot"].items()},
            "doy": {s: v[sl] for s, v in sub_x["doy"].items()},
            "lat": sub_x["lat"][sl],
            "lon": sub_x["lon"][sl],
        }
        if sub_x.get("band_mask"):
            chunk["band_mask"] = {s: v[sl] for s, v in sub_x["band_mask"].items()}
        yield chunk


class PerDateDecoder(EncoderDecoder):
    """head: 'upernet' (segmentation, logits [B, K, H, W]) or 'linear' | 'mlp' (classification on
    the aggregated pooled embedding, logits [B, K])."""

    def __init__(self, encoder: nn.Module, num_classes: int, head: str = "upernet", aggregator: str = "ltae",
                 n_frames: int | None = None, finetune: bool = False, sensor_mode: str = "paired",
                 channels: int = 512, pool_scales=(1, 2, 3, 6), dropout: float = 0.0,
                 ltae_n_head: int = 16, ltae_d_k: int = 4, ltae_d_model: int | None = None,
                 ltae_dropout: float = 0.2, positional_encoding: str | None = None,
                 cls_hidden: int = 512, cls_n_hidden: int = 2, cls_dropout: float = 0.15,
                 encode_chunk: int | None = None, downstream_modules=("slot_pool",),
                 reference_date: str | None = None):
        super().__init__(encoder, finetune, None, downstream_modules)
        if aggregator == "ltae" and positional_encoding == "normal" and not reference_date:
            raise ValueError("positional_encoding='normal' encodes days since the dataset's reference_date: "
                             "set dataset.reference_date (or use positional_encoding=doy / null)")
        self.positional_encoding = positional_encoding if aggregator == "ltae" else None
        self.reference_days = reference_epoch_days(reference_date) if reference_date else 0
        self.head_kind = head
        self.dense = head == "upernet"
        self.sensor_mode = sensor_mode
        self.encode_chunk = encode_chunk
        self.num_classes = num_classes
        dims = list(encoder.output_dims) if self.dense else [int(encoder.width)]
        self.aggregator = TemporalAggregator(aggregator, dims, n_frames, ltae_n_head, ltae_d_k, ltae_d_model,
                                             ltae_dropout, positional_encoding)
        if self.dense:
            self.neck = Feature2Pyramid(dims, getattr(encoder, "neck_scales", None))
            self.head = UperNetHead(dims, channels, num_classes, pool_scales, dropout)
        else:
            self.head = make_cls_head(head, dims[0], num_classes, cls_hidden, cls_n_hidden, cls_dropout)

    def _encode(self, sub_x: dict) -> list:
        out = "features" if self.dense else "pooled"
        parts = [sub_x] if not self.encode_chunk else list(_chunks(sub_x, self.encode_chunk))
        res = []
        for p in parts:
            r = self.encode(p, out=out)
            res.append(list(r) if self.dense else [r[0][..., None, None]])
        return [torch.cat(level, 0) for level in zip(*res)] if len(res) > 1 else res[0]

    def temporal_features(self, x: dict) -> list:
        """Aggregated per-level features [B, C_l, h_l, w_l] (or [[B, width, 1, 1]] for classification)."""
        normal = self.positional_encoding == "normal"
        calls, T, valid, time = split_dates(x, self.sensor_mode, "days" if normal else "doy")
        if not calls:
            raise ValueError("no valid frame in the batch")
        B = valid.shape[0]
        grids = None
        for sub_x, b, t in calls:
            feats = self._encode(sub_x)
            if grids is None:
                grids = [f.new_zeros((B, T) + tuple(f.shape[1:])) for f in feats]
            for g, f in zip(grids, feats):
                g[b, t] = f.to(g.dtype)
        if normal:
            time = torch.where(valid, time - self.reference_days, torch.zeros_like(time))
        else:
            time = time * DAYS_PER_YEAR
        return self.aggregator(grids, valid, time)

    def forward(self, x: dict, output_size=None) -> torch.Tensor:
        feats = self.temporal_features(x)
        if not self.dense:
            return self.head(feats[0].flatten(1))
        logits = self.head(self.neck(feats))
        size = tuple(output_size) if output_size is not None else spatial_size(x)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
