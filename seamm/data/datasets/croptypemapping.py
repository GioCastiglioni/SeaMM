"""CropTypeMapping (Rustowicz et al. 2019, SustainBench): S2 and S1 series over Ghana / South Sudan, 4 classes.

Layout under root_path/<country>/ (country = 'ghana' or 'southsudan'; tools/download_croptype.py):
    list_eval_partition.csv            id, partition (0 train, 1 val, 2 test)
    npy/<country>_<id:06d>.npz         's2' [10, 64, 64, T2], 's1' [>=2, 64, 64, T1] (VV, VH first)
    s2/s2_<country>_<id:06d>.json      {"dates": ["YYYY-MM-DD", ...]}, one per stored frame
    s1/s1_<country>_<id:06d>.json      {"dates": [...], "orbits": ["asc" | "desc", ...]}
    truth/<country>_<id:06d>.npz       'truth' [64, 64], classes 1..4 -> 0..3, everything else -> -1

Frames and dates are sorted together by date; a corrupt npz falls through to the next sample with
wrap-around. lat/lon is a country constant (the release has no per-patch location): Ghana (7.95, -1.03),
South Sudan (7.00, 30.00), enough to pick the hemisphere.
"""

import json
import os
import warnings
import zipfile

import numpy as np
import torch

from seamm.constants import OPTICAL, SAR
from seamm.data.datasets.base import SITSDataset, epoch_days_array

COUNTRY_LATLON = {"ghana": (7.95, -1.03), "southsudan": (7.00, 30.00)}
PARTITION = {"train": 0, "val": 1, "test": 2}
LABEL_MAP = {1: 0, 2: 1, 3: 2, 4: 3}


def map_labels(label: np.ndarray) -> np.ndarray:
    """Keep the four main crops (1..4 -> 0..3); everything else becomes -1 (ignore_index)."""
    out = np.full(label.shape, -1, dtype=np.int64)
    for k, v in LABEL_MAP.items():
        out[label == k] = v
    return out


class CropTypeMapping(SITSDataset):
    download_hint = "Download it with tools/download_croptype.py (scripts/download_croptype.sbatch)"

    available_sensors = (OPTICAL, SAR, "sar_desc")
    ORBIT_SENSORS = {"merge": {SAR: None}, "separate": {SAR: "asc", "sar_desc": "desc"},
                     "asc": {SAR: "asc"}, "desc": {SAR: "desc"}}

    def __init__(self, country: str = "ghana", sar_orbit_mode: str = "merge", merge_same_dates: bool = True,
                 **kwargs):
        """sar_orbit_mode: merge (both orbits in `sar`) | separate (`sar` ascending, `sar_desc` descending)
        | asc | desc (one orbit in `sar`). merge_same_dates: frames that share a date (overlapping tiles, often
        partly empty) become one frame (see `merge_same_dates`)."""
        self.merge_same_dates = bool(merge_same_dates)
        if sar_orbit_mode not in self.ORBIT_SENSORS:
            raise ValueError(f"sar_orbit_mode must be one of {sorted(self.ORBIT_SENSORS)}, got {sar_orbit_mode!r}")
        self.sar_orbit_mode = sar_orbit_mode
        super().__init__(**kwargs)
        if country not in COUNTRY_LATLON:
            raise ValueError(f"country must be one of {sorted(COUNTRY_LATLON)}, got {country!r}")
        self.country = country
        self.check_root(os.path.join(country, "list_eval_partition.csv"))
        import pandas as pd

        df = pd.read_csv(os.path.join(self.root_path, country, "list_eval_partition.csv"))
        self.ids = [f"{int(i):06d}" for i in df["id"].values[df["partition"].values == PARTITION[self.split]]]
        self.lat, self.lon = COUNTRY_LATLON[country]

    def __len__(self) -> int:
        return len(self.ids)

    def _path(self, folder: str, name: str) -> str:
        return os.path.join(self.root_path, self.country, folder, name)

    def _meta(self, kind: str, loc: str) -> dict:
        with open(self._path(kind, f"{kind}_{self.country}_{loc}.json")) as f:
            return json.load(f)

    def _load(self, idx: int) -> dict:
        loc = self.ids[idx]
        arrays = np.load(self._path("npy", f"{self.country}_{loc}.npz"))
        image, dates = {}, {}
        if OPTICAL in self.sensors:
            days = epoch_days_array(self._meta("s2", loc)["dates"])
            image[OPTICAL], dates[OPTICAL] = self.take_frames(*self._dedup(np.moveaxis(arrays["s2"], -1, 0), days))
        wanted = {s: o for s, o in self.ORBIT_SENSORS[self.sar_orbit_mode].items() if s in self.sensors}
        if wanted:
            meta = self._meta("s1", loc)
            days, orbits = epoch_days_array(meta["dates"]), np.asarray(meta.get("orbits", []))
            s1 = np.moveaxis(arrays["s1"][:2], -1, 0)  # [T, 2 (VV, VH), H, W]
            for sensor, orbit in wanted.items():
                keep = np.ones(len(days), bool) if orbit is None else orbits == orbit
                if keep.any():  # a sample without frames of that orbit has no such sensor
                    image[sensor], dates[sensor] = self.take_frames(*self._dedup(s1[keep], days[keep]))
        truth = np.load(self._path("truth", f"{self.country}_{loc}.npz"))["truth"]
        target = torch.from_numpy(map_labels(truth))
        return self.make_sample(image, target, self.lat, self.lon, dates)

    def _dedup(self, series, days):
        return merge_same_dates(np.asarray(series), days) if self.merge_same_dates else (series, days)

    def __getitem__(self, idx: int) -> dict:
        for k in range(len(self)):
            j = (idx + k) % len(self)
            try:
                return self._load(j)
            except zipfile.BadZipFile:
                warnings.warn(f"{self.dataset_name}: corrupt npz for id {self.ids[j]}, using the next sample")
        raise RuntimeError(f"{self.dataset_name}: every npz file is unreadable")


def merge_same_dates(series: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[T, C, H, W] frames and their dates -> one frame per date, sorted by date: the most complete frame of
    the date (most pixels with a non-zero band), its empty pixels (zero in every band) filled from the other
    frames of that date, most complete first."""
    days = np.asarray(days)
    uniq, inverse = np.unique(days, return_inverse=True)
    if len(uniq) == len(days):
        return series, days
    out = np.empty((len(uniq),) + series.shape[1:], dtype=series.dtype)
    for u in range(len(uniq)):
        idx = np.flatnonzero(inverse == u)
        frames = series[idx]
        filled = (frames != 0).any(1)  # [k, H, W]
        order = np.argsort(-filled.reshape(len(idx), -1).sum(1), kind="stable")
        merged, have = frames[order[0]].copy(), filled[order[0]].copy()
        for o in order[1:]:
            add = filled[o] & ~have
            merged[:, add] = frames[o][:, add]
            have |= add
        out[u] = merged
    return out, uniq
