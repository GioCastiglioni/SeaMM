"""CropChile: Sentinel-2 series over Chilean orchards and horticulture, 32 macro classes (or fine labels).

Layout under root_path:
    metadata/metadata_final.geojson        id, tile, split (fold 1..5), dates_s2, lat, lon (patch centre)
    data/S2_<tile>_<id:05d>.npy            [T, 12, 128, 128] uint16, T = 8..53
    labels_macro/macro_<base>.npy          [128, 128] macro classes;  labels/label_<base>.npy: fine
    elevation|landform|mTPI/<name>_<base>.npy   [1, 128, 128] static terrain layers

The metadata date list does not match the stored frames for 6,984 of 20,297 patches (34 %), so those
have no trustworthy per-frame date. `date_mismatch="drop"` (default) removes them; `"stretch"` keeps
them and gives frame j the date at the same relative position of the list.
The static terrain layers are exposed as the dateless sensor 'dem' ([3, 1, H, W]) when 'dem' is in
`sensors`.
"""

import os
import re

import numpy as np
import torch

from seamm.constants import OPTICAL
from seamm.data.datasets.base import SITSDataset, epoch_days_array, read_geojson

DEM = "dem"
DEM_LAYERS = ("elevation", "landform", "mTPI")
DATE_MISMATCH = ("drop", "stretch")

FOLDS = {
    1: {"train": [1, 2, 3], "val": [4], "test": [5]},
    2: {"train": [2, 3, 4], "val": [5], "test": [1]},
    3: {"train": [3, 4, 5], "val": [1], "test": [2]},
    4: {"train": [4, 5, 1], "val": [2], "test": [3]},
    5: {"train": [5, 1, 2], "val": [3], "test": [4]},
}

_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def parse_chile_dates(value) -> np.ndarray:
    """dates_s2 as stored ("['2024-09-19' '2024-09-24' ...]" string or list) -> epoch days."""
    if value is None:
        return np.zeros(0, dtype=np.int64)
    if isinstance(value, str):
        value = _ISO.findall(value)
    return epoch_days_array(value)


def stretch_dates(days: np.ndarray, n_frames: int) -> np.ndarray:
    """Give each of `n_frames` frames the date at the same relative position in `days`."""
    return days[np.linspace(0, len(days) - 1, n_frames).round().astype(np.int64)]


class CropChileDataset(SITSDataset):
    """CropChile segmentation. `label_type` is 'macro' (32 classes) or 'fine'."""

    available_sensors = (OPTICAL, DEM)
    default_sensors = (OPTICAL,)
    static_sensors = (DEM,)
    download_hint = (
        "No public download helper: copy the CropChile folder (metadata/, data/, labels_macro/, ...) to root_path"
    )

    def __init__(self, fold_config: int = 1, label_type: str = "macro", date_mismatch: str = "drop", **kwargs):
        super().__init__(fold_config=fold_config, **kwargs)
        if int(fold_config) not in FOLDS:
            raise ValueError(f"fold_config must be in {sorted(FOLDS)}, got {fold_config}")
        if label_type not in ("macro", "fine"):
            raise ValueError(f"label_type must be 'macro' or 'fine', got {label_type!r}")
        if date_mismatch not in DATE_MISMATCH:
            raise ValueError(f"date_mismatch must be one of {DATE_MISMATCH}, got {date_mismatch!r}")
        self.label_type = label_type
        self.date_mismatch = date_mismatch
        self.check_root(os.path.join("metadata", "metadata_final.geojson"))

        rows, _ = read_geojson(os.path.join(self.root_path, "metadata", "metadata_final.geojson"))
        folds = FOLDS[int(fold_config)][self.split]
        patches = []
        for r in rows:
            if int(r["split"]) not in folds:
                continue
            days = parse_chile_dates(r.get("dates_s2"))
            if len(days):
                patches.append(dict(base=f"{r['tile']}_{int(r['id']):05d}", lat=float(r["lat"]), lon=float(r["lon"]), days=days))
        self.n_without_dates = sum(int(r["split"]) in folds for r in rows) - len(patches)
        self.n_misaligned = 0
        if date_mismatch == "drop":
            aligned = [p for p in patches if len(np.load(self._s2_path(p["base"]), mmap_mode="r")) == len(p["days"])]
            self.n_misaligned = len(patches) - len(aligned)
            patches = aligned
        self.patches = patches

    def _s2_path(self, base: str) -> str:
        return os.path.join(self.root_path, "data", f"S2_{base}.npy")

    def _load(self, folder: str, prefix: str, base: str) -> np.ndarray:
        path = os.path.join(self.root_path, folder, f"{prefix}_{base}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{self.dataset_name}: missing {path}")
        return np.load(path, allow_pickle=False)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, i: int) -> dict:
        p = self.patches[i]
        series = np.load(self._s2_path(p["base"]), mmap_mode="r")
        if series.ndim == 3:
            series = series[None]
        days = p["days"]
        if len(days) != len(series):  # only reachable with date_mismatch="stretch"
            days = stretch_dates(days, len(series))
        image, dates = {}, {}
        image[OPTICAL], dates[OPTICAL] = self.take_frames(series, days)
        if DEM in self.sensors:
            layers = [self._load(name, name, p["base"]).astype(np.float32).reshape(-1, *series.shape[-2:]) for name in DEM_LAYERS]
            image[DEM] = torch.from_numpy(np.concatenate(layers, 0)).unsqueeze(1)
        if self.label_type == "macro":
            label = self._load("labels_macro", "macro", p["base"])
        else:
            label = self._load("labels", "label", p["base"])
        target = torch.from_numpy(label.astype(np.int64))
        return self.make_sample(image, target, p["lat"], p["lon"], dates)
