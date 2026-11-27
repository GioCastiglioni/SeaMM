"""HLS Burn Scars (Hugging Face ibm-nasa-geospatial/hls_burn_scars): one HLS date, burn-scar segmentation.

Layout under root_path:
    training/*_merged.tif + *mask.tif     train and val (fixed 90/10 random split, seed 23)
    validation/*_merged.tif + *mask.tif   test
Names look like subsetted_512x512_HLS.S30.T10SDH.2020248.v1.4_merged.tif: tile T10SDH, date 2020-248
(%Y%j). Image [512, 512, 6] reflectance (B2, B3, B4, B8A, B11, B12) -> [6, 1, 512, 512].

lat/lon: centre of the tile's MGRS 100 km square. Fill values +-9999 become 0. Target: 0 not burned,
1 burn scar, -1 no data.
"""

import os
import re
import time
from glob import glob

import numpy as np
import torch

from seamm.constants import OPTICAL
from seamm.data.datasets.base import SITSDataset, epoch_days, mgrs_square_center

FOLDERS = {"train": "training", "val": "training", "test": "validation"}
_SUFFIX = re.compile(r"[._](merged|mask)\.tif$")


def train_val_indices(n: int, val_fraction: float = 0.1, seed: int = 23) -> tuple[np.ndarray, np.ndarray]:
    """Same split as sklearn's train_test_split(np.arange(n), test_size=0.1, random_state=23)."""
    n_val = int(np.ceil(val_fraction * n))
    perm = np.random.RandomState(seed).permutation(n)
    return perm[n_val:], perm[:n_val]


def parse_hls_name(file_name: str) -> tuple[str, int]:
    """(tile, epoch_days) from an HLS chip file name."""
    parts = os.path.basename(file_name).split(".")
    return parts[2], epoch_days(parts[3], fmt="%Y%j")


class HLSBurnScars(SITSDataset):
    download_hint = (
        "Download it with seamm.data.datasets.hlsburnscars.HLSBurnScars.download(root_path, download_url)"
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        folder = FOLDERS[self.split]
        self.check_root(folder)
        images = sorted(glob(os.path.join(self.root_path, folder, "*merged.tif")))
        masks = sorted(glob(os.path.join(self.root_path, folder, "*mask.tif")))
        if [_SUFFIX.sub("", os.path.basename(f)) for f in images] != [_SUFFIX.sub("", os.path.basename(f)) for f in masks]:
            raise ValueError(f"{self.dataset_name}: images and masks in {folder}/ do not pair up")
        if self.split != "test":
            train, val = train_val_indices(len(images))
            keep = train if self.split == "train" else val
            images, masks = [images[i] for i in keep], [masks[i] for i in keep]
        self.samples = []
        for img, mask in zip(images, masks):
            tile, days = parse_hls_name(img)
            lat, lon = mgrs_square_center(tile)
            self.samples.append(dict(image=img, mask=mask, days=days, lat=lat, lon=lon))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        import tifffile

        s = self.samples[i]
        image = tifffile.imread(s["image"]).astype(np.float32)  # [H, W, C]
        image[np.abs(image) == 9999] = 0
        optical = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(1).contiguous()
        target = torch.from_numpy(tifffile.imread(s["mask"]).astype(np.int64))
        return self.make_sample({OPTICAL: optical}, target, s["lat"], s["lon"], {OPTICAL: [s["days"]]})

    @staticmethod
    def download(root_path: str, download_url: str) -> None:
        """Download the tar.gz from Hugging Face into root_path and extract it."""
        import tarfile
        import urllib.request

        os.makedirs(root_path, exist_ok=True)
        tmp = os.path.join(root_path, f"temp_{hex(int(time.time()))}_hls_burn_scars.tar.gz")
        urllib.request.urlretrieve(download_url, tmp)
        with tarfile.open(tmp, "r") as tar:
            tar.extractall(root_path)
        os.remove(tmp)
