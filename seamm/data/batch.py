"""Conversion from a collated batch (docs/ARCHITECTURE.md, 1.3) to the model input dict."""

import torch

from seamm.constants import BAND_MASK, NORM_MEAN, NORM_STD


def _to(t, device, non_blocking=True):
    return t.to(device, non_blocking=non_blocking) if isinstance(t, torch.Tensor) else t


def to_model_input(batch: dict, device: torch.device | str | None = None) -> dict:
    """Build `x = {frames, slot, doy, days, band_mask, lat, lon}` from a collated batch.

    `x["days"][sensor]` is FloatTensor[B, T] of epoch days (zeros when absent). `x["band_mask"][sensor]`
    is BoolTensor[B, C], all True when the batch has no mask. A sensor without "slot" gets -1 everywhere,
    so a model that needs seasons fails loudly. Frames are returned as float32 on `device`: int16 /
    float16 batches are moved at their native width and converted there, and when `metadata[sensor]` has
    `norm_mean` / `norm_std` ([B, C], NormalizeMeanStd(on_device=True)) they are normalised and the
    padded frames zeroed.
    """
    image, meta = batch["image"], batch["metadata"]
    device = device if device is not None else next(iter(image.values())).device
    x = {"frames": {}, "slot": {}, "doy": {}, "days": {}, BAND_MASK: {}}
    for sensor, frames in image.items():
        if frames.dim() == 4:  # [B, C, H, W] -> single frame
            frames = frames.unsqueeze(2)
        B, C, T = frames.shape[:3]
        m = meta.get(sensor, {}) if isinstance(meta.get(sensor, None), dict) else {}
        slot = m.get("slot", torch.full((B, T), -1, dtype=torch.long))
        doy = m.get("doy", torch.zeros(B, T))
        valid = m.get("valid", None)
        if valid is not None:
            slot = torch.where(_to(valid, slot.device).bool(), slot, torch.full_like(slot, -1))
        frames = _to(frames, device).float()
        mean, std = m.get(NORM_MEAN), m.get(NORM_STD)
        if mean is not None and std is not None:
            mean, std = (_to(torch.as_tensor(v).float(), device).view(B, C, 1, 1, 1) for v in (mean, std))
            frames = (frames - mean) / std
            if valid is not None:
                frames = frames.masked_fill(~_to(valid.bool(), device)[:, None, :, None, None], 0.0)
        x["frames"][sensor] = frames
        x["slot"][sensor] = _to(slot.long(), device)
        x["doy"][sensor] = _to(doy.float(), device)
        x["days"][sensor] = _to(torch.as_tensor(m.get("epoch_days", torch.zeros(B, T))).float().reshape(B, T), device)
        bm = m.get(BAND_MASK, None)
        bm = torch.ones(B, C, dtype=torch.bool) if bm is None else torch.as_tensor(bm).bool()
        x[BAND_MASK][sensor] = _to(bm, device)
    B = next(iter(x["frames"].values())).shape[0]
    x["lat"] = _to(torch.as_tensor(meta.get("lat_deg", torch.zeros(B))).float().reshape(B), device)
    x["lon"] = _to(torch.as_tensor(meta.get("lon_deg", torch.zeros(B))).float().reshape(B), device)
    return x


def batch_size_of(x: dict) -> int:
    return next(iter(x["frames"].values())).shape[0]
