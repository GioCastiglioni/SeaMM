"""Season composites precomputed by tools/composite_cache.py, read in place of a raw series dataset.

Cache layout per split under cache_root: <split>_<sensor>.npy float32 [N, C, 4, H, W] (slot order V, O, I, P),
<split>_slot_<sensor>.npy int8 [N, 4] (-1 = empty season), <split>_days_<sensor>.npy int64 [N, 4] (epoch days
of each composite, as the raw path dates it), <split>_target.npy, <split>_meta.npz (lat, lon).
"""

import inspect
import os

import numpy as np
import torch

from seamm.data.datasets.base import SITSDataset, epoch_days_array

_BASE_ARGS = set(inspect.signature(SITSDataset.__init__).parameters) - {"self"}


class SeasonComposites(SITSDataset):
    """One frame per non-empty season and sensor; only the season-composite protocol can use it.
    slot_center: four ISO dates (V, O, I, P) dating the composites of caches built without day files."""

    available_sensors = ("optical", "sar", "sar_desc")
    default_sensors = ("optical", "sar")

    def __init__(self, cache_root: str, slot_center: list[str] | None = None, **kwargs):
        super().__init__(**{k: v for k, v in kwargs.items() if k in _BASE_ARGS})  # source-reader options ignored
        prefix = os.path.join(str(cache_root), self.split)
        if not os.path.exists(prefix + "_target.npy"):
            raise FileNotFoundError(f"{self.dataset_name}: no composite cache at {prefix}_*.npy; build it with "
                                    f"tools/composite_cache.py (scripts/composite_cache.sbatch)")
        self.arrays = {s: np.load(f"{prefix}_{s}.npy", mmap_mode="r") for s in self.sensors}
        self.slots = {s: np.load(f"{prefix}_slot_{s}.npy") for s in self.sensors}
        self.days = {}
        for s in self.sensors:
            path = f"{prefix}_days_{s}.npy"
            if os.path.exists(path):
                self.days[s] = np.load(path)
            elif slot_center:
                centers = epoch_days_array([int(str(d).replace("-", "")) for d in slot_center])
                self.days[s] = np.broadcast_to(centers, self.slots[s].shape)
            else:
                raise ValueError(f"{self.dataset_name}: the cache has no {os.path.basename(path)}; set slot_center")
        self.target = np.load(prefix + "_target.npy", mmap_mode="r")
        meta = np.load(prefix + "_meta.npz")
        self.lat, self.lon = meta["lat"], meta["lon"]

    def __len__(self) -> int:
        return len(self.target)

    def __getitem__(self, i: int) -> dict:
        image, days = {}, {}
        for s in self.sensors:
            keep = np.flatnonzero(self.slots[s][i] >= 0)
            image[s] = torch.from_numpy(np.ascontiguousarray(self.arrays[s][i][:, keep], dtype=np.float32))
            days[s] = np.asarray(self.days[s][i][keep], dtype=np.int64)
        target = torch.from_numpy(np.asarray(self.target[i], dtype=np.int64))
        return self.make_sample(image, target, float(self.lat[i]), float(self.lon[i]), days)
