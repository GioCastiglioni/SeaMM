"""Batch collation for SITS samples (docs/ARCHITECTURE.md, 1.3)."""

from __future__ import annotations

import torch

from seamm.constants import BAND_MASK, NORM_MEAN, NORM_STD, PER_SAMPLE_KEYS, SENSORS
from seamm.data.seasons import doy_from_epoch_days

# Fill value of padded frames per per-frame metadata key (0 for any other key).
PAD_VALUES = {"slot": -1, "doy": 0, "epoch_days": 0, "cloud_frac": 0}


def _stack_any(values: list):
    """Stack tensors of equal shape (numbers become a tensor); otherwise keep a list."""
    if all(isinstance(v, torch.Tensor) for v in values):
        if len({tuple(v.shape) for v in values}) == 1:
            return torch.stack(values)
        return values
    if all(isinstance(v, dict) for v in values):
        keys = [k for k in values[0] if all(k in v for v in values)]
        return {k: _stack_any([v[k] for v in values]) for k in keys}
    if all(isinstance(v, (int, float, bool)) for v in values):
        return torch.tensor(values)
    return values


def _sensor_order(batch: list[dict]) -> list[str]:
    seen = []
    for sample in batch:
        for s in sample["image"]:
            if s not in seen:
                seen.append(s)
    return sorted(seen, key=lambda s: (SENSORS.index(s) if s in SENSORS else len(SENSORS), seen.index(s)))


def _collate_sensor(batch: list[dict], sensor: str):
    B = len(batch)
    ref = next(b["image"][sensor] for b in batch if sensor in b["image"])
    C, H, W = ref.shape[0], ref.shape[2], ref.shape[3]
    lengths = [b["image"][sensor].shape[1] if sensor in b["image"] else 0 for b in batch]
    T = max(lengths)
    frames = ref.new_zeros((B, C, T, H, W))
    valid = torch.zeros(B, T, dtype=torch.bool)
    metas = [b.get("metadata", {}).get(sensor, {}) if sensor in b["image"] else {} for b in batch]
    metas = [m if isinstance(m, dict) else {} for m in metas]
    for m in metas:
        if "doy" not in m and "epoch_days" in m:
            m["doy"] = doy_from_epoch_days(torch.as_tensor(m["epoch_days"], dtype=torch.long))
    per_frame, other = {}, {}
    for m, n in zip(metas, lengths):
        for k, v in m.items():
            if k in PER_SAMPLE_KEYS:
                continue
            if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == n and n > 0:
                per_frame.setdefault(k, v)
            else:
                other.setdefault(k, None)
    out_meta = {}
    for k, proto in per_frame.items():
        out_meta[k] = torch.full((B, T) + tuple(proto.shape[1:]), PAD_VALUES.get(k, 0), dtype=proto.dtype)
    for i, (b, n) in enumerate(zip(batch, lengths)):
        if n == 0:
            continue
        x = b["image"][sensor]
        if x.shape[0] != C or tuple(x.shape[2:]) != (H, W):
            raise ValueError(f"{sensor}: sample {i} has shape {tuple(x.shape)}, expected C={C}, H, W={H, W}")
        frames[i, :, :n] = x
        valid[i, :n] = True
        for k in per_frame:
            v = metas[i].get(k)
            if v is None:
                continue
            if v.shape[0] != n:
                raise ValueError(f"metadata[{sensor!r}][{k!r}] of sample {i} has {v.shape[0]} entries for {n} frames")
            out_meta[k][i, :n] = v
    for k in other:
        if k in out_meta:
            continue
        vals = [m.get(k) for m in metas]
        if all(v is not None for v in vals):
            out_meta[k] = _stack_any(vals)
    out_meta["valid"] = valid
    if any(BAND_MASK in m for m in metas):
        # per-sample, not per-frame: a sample without a mask has every band present
        masks = [torch.as_tensor(m[BAND_MASK], dtype=torch.bool) if BAND_MASK in m
                 else torch.ones(C, dtype=torch.bool) for m in metas]
        if any(tuple(b.shape) != (C,) for b in masks):
            raise ValueError(f"metadata[{sensor!r}]['{BAND_MASK}'] must have {C} entries (one per band)")
        out_meta[BAND_MASK] = torch.stack(masks)
    for key, neutral in ((NORM_MEAN, 0.0), (NORM_STD, 1.0)):
        # deferred normalisation statistics -> [B, C]; a sample without them has only zero padding here
        if any(key in m for m in metas):
            stats = [torch.as_tensor(m[key], dtype=torch.float32) if key in m else torch.full((C,), neutral)
                     for m in metas]
            if any(tuple(v.shape) != (C,) for v in stats):
                raise ValueError(f"metadata[{sensor!r}]['{key}'] must have {C} entries (one per band)")
            out_meta[key] = torch.stack(stats)
    return frames, out_meta


def collate_sits(batch: list[dict], sensors: list[str] | None = None) -> dict:
    """Pad T per sensor to the batch maximum (section 1.3).

    Adds metadata[sensor]['valid'] (BoolTensor[B, T]); padded frames are zero with slot -1, doy 0,
    epoch_days 0. band_mask stacks to [B, C] (all True when a sample has none); lat_deg / lon_deg to [B].
    Other keys are stacked when possible, else listed.
    """
    if not batch:
        raise ValueError("empty batch")
    sensors = list(sensors) if sensors is not None else _sensor_order(batch)
    image, metadata = {}, {}
    for s in sensors:
        if not any(s in b["image"] for b in batch):
            continue
        image[s], meta_s = _collate_sensor(batch, s)
        # a static layer (e.g. 'dem') has no metadata entry in any sample and gets none here
        if any(isinstance(b.get("metadata", {}).get(s), dict) for b in batch):
            metadata[s] = meta_s
    out = {"image": image}

    metas = [b.get("metadata", {}) for b in batch]
    keys = []
    for m in metas:
        keys += [k for k in m if k not in keys and k not in metadata and k not in image and k not in SENSORS]
    for k in keys:
        vals = [m.get(k) for m in metas]
        if k in ("lat_deg", "lon_deg"):
            if any(v is None for v in vals):
                raise KeyError(f"metadata[{k!r}] missing in some samples")
            metadata[k] = torch.stack([torch.as_tensor(v, dtype=torch.float32).reshape(()) for v in vals])
        elif all(v is not None for v in vals):
            metadata[k] = _stack_any(vals)
    out["metadata"] = metadata

    has_target = ["target" in b for b in batch]
    if any(has_target):
        if not all(has_target):
            raise KeyError("some samples have a target and others do not")
        out["target"] = torch.stack([torch.as_tensor(b["target"]) for b in batch])

    for k in batch[0]:
        if k not in ("image", "metadata", "target"):
            out[k] = _stack_any([b.get(k) for b in batch])
    return out
