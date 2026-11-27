"""PASTIS-HD (Garnot et al. 2021/2022; Hugging Face IGNF/PASTIS-HD): S2 + S1 series, 20-class segmentation.

Layout under root_path:
    metadata.geojson                       ID_PATCH, TILE, Fold, dates-S2 / dates-S1A / dates-S1D
    DATA_S2/S2_<id>.npy                    [T, 10, 128, 128]  (B2..B8, B8A, B11, B12)
    DATA_S1A/S1A_<id>.npy, DATA_S1D/...    [T, 3, 128, 128]   (VV, VH, VV-VH in dB)
    ANNOTATIONS/TARGET_<id>.npy            [3, 128, 128]; channel 0 is the semantic map

Each sensor keeps its own dates and all frames are returned sorted by date; lat/lon is the patch centroid.
"""

import json
import os

import numpy as np
import torch

from seamm.constants import OPTICAL, SAR
from seamm.data.datasets.base import (
    SITSDataset,
    epoch_days_array,
    geometry_centroid,
    read_geojson,
    to_lat_lon,
)

SAR_DESC = "sar_desc"

# fold_config N -> 3 train folds, 1 val, 1 test.
FOLDS = {
    1: {"train": [1, 2, 3], "val": [4], "test": [5]},
    2: {"train": [2, 3, 4], "val": [5], "test": [1]},
    3: {"train": [3, 4, 5], "val": [1], "test": [2]},
    4: {"train": [4, 5, 1], "val": [2], "test": [3]},
    5: {"train": [5, 1, 2], "val": [3], "test": [4]},
}

# image key -> (folder/file prefix, metadata column with its dates)
SOURCES = {OPTICAL: ("S2", "dates-S2"), SAR: ("S1A", "dates-S1A"), SAR_DESC: ("S1D", "dates-S1D")}


def parse_pastis_dates(value) -> np.ndarray:
    """{'0': 20180924, '1': ...} (or its JSON string) -> epoch days in frame-index order."""
    if isinstance(value, str):
        value = json.loads(value)
    return epoch_days_array([value[k] for k in sorted(value, key=int)])


class Pastis(SITSDataset):
    """PASTIS-HD. `sensors` defaults to ['optical', 'sar'] (S1 ascending); add 'sar_desc' for the
    descending orbit. The SPOT image is not loaded."""

    available_sensors = (OPTICAL, SAR, SAR_DESC)
    default_sensors = (OPTICAL, SAR)
    download_hint = (
        "Download it with seamm.data.datasets.pastis.Pastis.download(root_path) (Hugging Face IGNF/PASTIS-HD)"
    )

    def __init__(self, fold_config: int = 1, **kwargs):
        super().__init__(fold_config=fold_config, **kwargs)
        if int(fold_config) not in FOLDS:
            raise ValueError(f"fold_config must be in {sorted(FOLDS)}, got {fold_config}")
        self.check_root("metadata.geojson")
        rows, crs = read_geojson(os.path.join(self.root_path, "metadata.geojson"))
        rows = [r for f in FOLDS[int(fold_config)][self.split] for r in rows if int(r["Fold"]) == f]
        xy = np.array([geometry_centroid(r["_geometry"]) for r in rows]).reshape(-1, 2)
        lat, lon = to_lat_lon(xy[:, 0], xy[:, 1], crs)
        self.patches = [
            dict(
                id=int(r["ID_PATCH"]),
                lat=float(lat[k]),
                lon=float(lon[k]),
                dates={s: parse_pastis_dates(r[SOURCES[s][1]]) for s in self.sensors},
            )
            for k, r in enumerate(rows)
        ]

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, i: int) -> dict:
        p = self.patches[i]
        image, dates = {}, {}
        for sensor in self.sensors:
            prefix = SOURCES[sensor][0]
            path = os.path.join(self.root_path, f"DATA_{prefix}", f"{prefix}_{p['id']}.npy")
            image[sensor], dates[sensor] = self.take_frames(np.load(path, mmap_mode="r"), p["dates"][sensor])
        target = np.load(os.path.join(self.root_path, "ANNOTATIONS", f"TARGET_{p['id']}.npy"), mmap_mode="r")
        target = torch.from_numpy(np.asarray(target[0], dtype=np.int64))
        return self.make_sample(image, target, p["lat"], p["lon"], dates)

    @staticmethod
    def download(root_path: str, include_spot: bool = False) -> None:
        """Fetch PASTIS-HD from Hugging Face into root_path (tens of GB: run it on a transfer node)."""
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="IGNF/PASTIS-HD",
            repo_type="dataset",
            local_dir=root_path,
            ignore_patterns=None if include_spot else ["DATA_SPOT/*"],
        )
