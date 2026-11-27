"""CropTypeMapping (Rustowicz et al. 2019, SustainBench): S2 series over Ghana / South Sudan, 4 classes.

Layout under root_path/<country>/ (country = 'ghana' or 'southsudan'):
    list_eval_partition.csv            id, partition (0 train, 1 val, 2 test)
    npy/<country>_<id:06d>.npz         's2' [C, 64, 64, T] (also 's1' and 'planet', not loaded)
    s2/s2_<country>_<id:06d>.json      {"dates": ["YYYY-MM-DD", ...]}, one per stored frame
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

from seamm.constants import OPTICAL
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
    download_hint = (
        "Download it with seamm.data.datasets.croptypemapping.CropTypeMapping.download(root_path, download_url)"
    )

    def __init__(self, country: str = "ghana", **kwargs):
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

    def _load(self, idx: int) -> dict:
        loc = self.ids[idx]
        s2 = np.load(self._path("npy", f"{self.country}_{loc}.npz"))["s2"]  # [C, H, W, T]
        with open(self._path("s2", f"s2_{self.country}_{loc}.json")) as f:
            days = epoch_days_array(json.load(f)["dates"])
        image, dates = {}, {}
        image[OPTICAL], dates[OPTICAL] = self.take_frames(np.moveaxis(s2, -1, 0), days)
        truth = np.load(self._path("truth", f"{self.country}_{loc}.npz"))["truth"]
        target = torch.from_numpy(map_labels(truth))
        return self.make_sample(image, target, self.lat, self.lon, dates)

    def __getitem__(self, idx: int) -> dict:
        for k in range(len(self)):
            j = (idx + k) % len(self)
            try:
                return self._load(j)
            except zipfile.BadZipFile:
                warnings.warn(f"{self.dataset_name}: corrupt npz for id {self.ids[j]}, using the next sample")
        raise RuntimeError(f"{self.dataset_name}: every npz file is unreadable")

    @staticmethod
    def download(root_path: str, download_url: str) -> None:
        """Fetch the SustainBench Google Drive folder into root_path and unpack it (needs gdown)."""
        import shutil
        import tarfile

        import gdown

        os.makedirs(root_path, exist_ok=True)
        gdown.download_folder(url=download_url, output=root_path, quiet=False, use_cookies=False)
        archive = os.path.join(root_path, "archive.tar.gz")
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=root_path)
        os.remove(archive)
        inner = os.path.join(root_path, "africa_crop_type_mapping_v1.0")
        for item in os.listdir(inner):
            shutil.move(os.path.join(inner, item), os.path.join(root_path, item))
        os.rmdir(inner)
