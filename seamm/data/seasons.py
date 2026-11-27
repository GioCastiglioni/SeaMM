"""Season slots from acquisition dates (docs/ARCHITECTURE.md, 1.2).

Pure functions on numpy arrays; the ones that take or return per-frame vectors also accept torch
tensors and give back tensors. Days are 0-based calendar days of the year (Jan 1 = 0); circular
distances use a year of `DAYS_PER_YEAR` days. Slots follow `seamm.constants.SEASONS`
(summer, autumn, winter, spring).
"""

from __future__ import annotations

import numpy as np
import torch

from seamm.constants import DAYS_PER_YEAR, N_SLOTS, SEASONS

HALF_YEAR = DAYS_PER_YEAR / 2

# Northern-hemisphere season centres as "MM-DD".
SCHEMES = {
    "meteorological": {"summer": "07-16", "autumn": "10-16", "winter": "01-15", "spring": "04-15"},
    "ssl4eo_reference": {"summer": "06-21", "autumn": "09-22", "winter": "12-21", "spring": "03-20"},
}


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _like(y: np.ndarray, ref, dtype: torch.dtype):
    return torch.as_tensor(np.ascontiguousarray(y), dtype=dtype) if isinstance(ref, torch.Tensor) else y


def day_of_year0(epoch_days) -> np.ndarray:
    """Calendar day of year, 0-based (Jan 1 = 0, Dec 31 of a leap year = 365), as int64."""
    d = _np(epoch_days).astype(np.int64).astype("datetime64[D]")
    return (d - d.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64)


def doy_from_epoch_days(epoch_days):
    """(day_of_year - 1) / 365.25 in [0, 1). Float32 tensor for tensor input, float64 array otherwise."""
    doy = day_of_year0(epoch_days) / DAYS_PER_YEAR
    return _like(doy, epoch_days, torch.float32)


def epoch_days_from_datetime64(t) -> np.ndarray:
    """Days since 1970-01-01 (floored) of datetime64 values of any unit."""
    return np.asarray(t).astype("datetime64[D]").astype(np.int64)


def _center_day(value) -> float:
    if isinstance(value, str):
        month, day = (int(v) for v in value.split("-"))
        return float(day_of_year0(epoch_days_from_datetime64(np.datetime64(f"2021-{month:02d}-{day:02d}"))))
    return float(value)


def season_centers(scheme: str = "meteorological", centers=None) -> np.ndarray:
    """Northern-hemisphere centres in days, slot order [summer, autumn, winter, spring].

    `centers` overrides the scheme: a mapping season -> "MM-DD" or day number, or a list in slot order.
    """
    if centers is None:
        if scheme not in SCHEMES:
            raise ValueError(f"unknown season scheme {scheme!r}; choose from {sorted(SCHEMES)}")
        centers = SCHEMES[scheme]
    if isinstance(centers, dict):
        missing = [s for s in SEASONS if s not in centers]
        if missing:
            raise ValueError(f"season centres miss {missing}")
        centers = [centers[s] for s in SEASONS]
    if len(centers) != N_SLOTS:
        raise ValueError(f"expected {N_SLOTS} season centres, got {len(centers)}")
    return np.array([_center_day(c) for c in centers], dtype=np.float64)


def _expand_lat(lat_deg, ndim: int) -> np.ndarray:
    south = _np(lat_deg) < 0
    return south.reshape(south.shape + (1,) * (ndim - south.ndim))


def hemisphere_shift(days, lat_deg, hemisphere_aware: bool = True) -> np.ndarray:
    """Shift days by half a year where `lat_deg < 0`. `lat_deg` is scalar or `days.shape[:-1]`."""
    days = _np(days).astype(np.float64)
    if not hemisphere_aware or lat_deg is None:
        return days
    return np.where(_expand_lat(lat_deg, days.ndim), (days + HALF_YEAR) % DAYS_PER_YEAR, days)


def season_days(epoch_days, lat_deg=None, hemisphere_aware: bool = True) -> np.ndarray:
    """Hemisphere-shifted day of year (float64), the quantity compared with the northern centres."""
    return hemisphere_shift(day_of_year0(epoch_days), lat_deg, hemisphere_aware)


def circular_day_distance(a, b, period: float = DAYS_PER_YEAR) -> np.ndarray:
    d = np.abs(_np(a).astype(np.float64) - _np(b).astype(np.float64)) % period
    return np.minimum(d, period - d)


def assign_nearest(days, centers) -> tuple[np.ndarray, np.ndarray]:
    """Slot of the nearest centre for each frame: (slot int64 [..., T], distance [..., T])."""
    dist = circular_day_distance(_np(days)[..., None], np.asarray(centers))
    slot = dist.argmin(-1)
    return slot.astype(np.int64), np.take_along_axis(dist, slot[..., None], -1)[..., 0]


_SHIFTS = (np.arange(N_SLOTS)[:, None] + np.arange(N_SLOTS)[None, :]) % N_SLOTS  # [shift k, frame i]


def assign_cyclic(days, centers) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one slots for 4 chronological frames: slot_i = (k + i) mod 4 with the k of least
    total circular distance. Returns (slot [..., 4], distance [..., 4], k [...])."""
    days = _np(days)
    if days.shape[-1] != N_SLOTS:
        raise ValueError(f"cyclic assignment needs exactly {N_SLOTS} frames, got {days.shape[-1]}")
    dist = circular_day_distance(days[..., None], np.asarray(centers))  # [..., frame, slot]
    per_shift = dist[..., np.arange(N_SLOTS)[None, :], _SHIFTS]       # [..., k, frame]
    k = per_shift.sum(-1).argmin(-1)
    slot = _SHIFTS[k]
    d = np.take_along_axis(per_shift, k[..., None, None], -2)[..., 0, :]
    return slot.astype(np.int64), d, k.astype(np.int64)


def assign_anchor(epoch_days, ref_epoch_days, ref_slot, max_days: float) -> np.ndarray:
    """Slot of the reference frame nearest in absolute time, or -1 when it is farther than `max_days`
    (or there is no reference frame). Inputs are 1-D (one sample)."""
    t = _np(epoch_days).astype(np.int64).reshape(-1)
    ref_t = _np(ref_epoch_days).astype(np.int64).reshape(-1)
    ref_slot = _np(ref_slot).astype(np.int64).reshape(-1)
    if ref_t.size == 0 or t.size == 0:
        return np.full(t.shape, -1, dtype=np.int64)
    gap = np.abs(t[:, None] - ref_t[None, :])
    j = gap.argmin(-1)
    return np.where(gap[np.arange(t.size), j] <= max_days, ref_slot[j], -1).astype(np.int64)


def slot_center_distance(days, slot, centers) -> np.ndarray:
    """Circular distance of each frame to the centre of its slot; NaN where slot is -1."""
    slot = _np(slot).astype(np.int64)
    c = np.asarray(centers)[np.clip(slot, 0, N_SLOTS - 1)]
    return np.where(slot >= 0, circular_day_distance(days, c), np.nan)


def circular_mean_doy(doy, axis: int = -1) -> np.ndarray:
    """Circular mean of doy fractions in [0, 1)."""
    ang = 2 * np.pi * _np(doy).astype(np.float64)
    m = np.arctan2(np.sin(ang).mean(axis), np.cos(ang).mean(axis)) / (2 * np.pi)
    return np.mod(m, 1.0)


def slot_center_doy(slot, lat_deg=None, scheme: str = "meteorological", hemisphere_aware: bool = True,
                    centers=None) -> np.ndarray:
    """Calendar doy fraction (unshifted, so southern summer is in January) of each slot centre; 0 for -1."""
    slot = _np(slot).astype(np.int64)
    days = season_centers(scheme, centers)[np.clip(slot, 0, N_SLOTS - 1)]
    days = hemisphere_shift(days, lat_deg, hemisphere_aware)  # shifting by half a year is its own inverse
    return np.where(slot >= 0, days / DAYS_PER_YEAR, 0.0)


def assign_seasons(epoch_days, lat_deg=None, mode: str = "nearest", scheme: str = "meteorological",
                   hemisphere_aware: bool = True, centers=None,
                   max_center_distance_days: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised assignment over [..., T] dates: (slot, distance to slot centre)."""
    c = season_centers(scheme, centers)
    days = season_days(epoch_days, lat_deg, hemisphere_aware)
    if mode == "nearest":
        slot, dist = assign_nearest(days, c)
    elif mode == "cyclic":
        slot, dist, _ = assign_cyclic(days, c)
    else:
        raise ValueError(f"unknown assignment mode {mode!r}")
    if max_center_distance_days is not None:
        slot = np.where(dist > max_center_distance_days, -1, slot)
    return slot, dist
