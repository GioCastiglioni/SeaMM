"""BigEarthNet v2 (reBEN), Sentinel-2 only: one date, 19-label multilabel classification.

Layout under root_path:
    metadata_final.parquet         patch_id, split (train/validation/test), date, labels_encoded (19
                                   multi-hot), lat, lon (per patch)
    npy_patches/<patch_id>.npy     [12, 120, 120] (B1..B9, B8A, B11, B12; no B10)

Target: FloatTensor[19] multi-hot.
"""

import os

import numpy as np
import torch

from seamm.constants import OPTICAL
from seamm.data.datasets.base import SITSDataset, epoch_days

SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}


class BigearthNetFull(SITSDataset):
    download_hint = (
        "No helper: point root_path to the processed reBEN folder (metadata_final.parquet + npy_patches/)"
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.check_root("metadata_final.parquet")
        import pandas as pd

        df = pd.read_parquet(os.path.join(self.root_path, "metadata_final.parquet"))
        df = df[df["split"] == SPLIT_NAMES[self.split]]
        self.samples = [
            dict(id=str(pid), days=epoch_days(date), lat=float(lat), lon=float(lon), labels=np.asarray(lab, dtype=np.float32))
            for pid, date, lat, lon, lab in zip(df["patch_id"], df["date"], df["lat"], df["lon"], df["labels_encoded"])
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        arr = np.load(os.path.join(self.root_path, "npy_patches", f"{s['id']}.npy"), allow_pickle=False)
        if arr.ndim == 3:
            arr = arr[:, None]
        optical = torch.from_numpy(arr.astype(np.float32))
        target = torch.from_numpy(s["labels"].copy())
        return self.make_sample({OPTICAL: optical}, target, s["lat"], s["lon"], {OPTICAL: [s["days"]]})
