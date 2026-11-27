"""Sen1Floods11 (Bonafilia et al. 2020), hand-labelled chips: one S2 and one S1 date, water segmentation.

Layout under root_path/v1.1/:
    splits/flood_handlabeled/flood_{train,valid,test}_data.csv   "<loc>_<id>_S1Hand.tif,<loc>_<id>_LabelHand.tif"
    Sen1Floods11_Metadata.geojson      one feature per event: location, s1_date, s2_date, event polygon
    data/flood_events/HandLabeled/{S1Hand,S2Hand,LabelHand}/*.tif   S2: 13 bands; S1: VV, VH (dB)

Dates and location are per flood event (all chips of an event share them); lat/lon is the centroid of
the event polygon. Dates are parsed strictly year-first. S1 NaNs become 0. Target: 0 not water,
1 water, -1 no data.
"""

import os

import numpy as np
import torch

from seamm.constants import OPTICAL, SAR
from seamm.data.datasets.base import SITSDataset, epoch_days, geometry_centroid, read_geojson, to_lat_lon

SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}
LOCATION_ALIASES = {"Mekong": "Cambodia"}


def chip_location(file_name: str) -> str:
    loc = os.path.basename(file_name).split("_")[0]
    return LOCATION_ALIASES.get(loc, loc)


def read_tif(path: str) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        return src.read()  # [C, H, W]


class Sen1Floods11(SITSDataset):
    available_sensors = (OPTICAL, SAR)
    default_sensors = (OPTICAL, SAR)
    download_hint = (
        "Download it with seamm.data.datasets.sen1floods11.Sen1Floods11.download(root_path) "
        "(public GCS bucket gs://sen1floods11)"
    )

    def __init__(self, gcs_bucket: str = "sen1floods11", **kwargs):
        super().__init__(**kwargs)
        self.gcs_bucket = gcs_bucket
        split_csv = os.path.join("v1.1", "splits", "flood_handlabeled", f"flood_{SPLIT_NAMES[self.split]}_data.csv")
        meta_file = os.path.join("v1.1", "Sen1Floods11_Metadata.geojson")
        self.check_root(split_csv, meta_file)

        rows, crs = read_geojson(os.path.join(self.root_path, meta_file))
        self.events = {}
        for r in rows:
            if r["location"] in self.events:
                continue
            x, y = geometry_centroid(r["_geometry"])
            lat, lon = to_lat_lon([x], [y], crs)
            self.events[r["location"]] = dict(
                optical=epoch_days(r["s2_date"]), sar=epoch_days(r["s1_date"]), lat=float(lat[0]), lon=float(lon[0])
            )

        data_root = os.path.join(self.root_path, "v1.1", "data", "flood_events", "HandLabeled")
        self.samples = []
        with open(os.path.join(self.root_path, split_csv)) as f:
            for line in f:
                if not line.strip():
                    continue
                s1_name, label_name = (v.strip() for v in line.split(",")[:2])
                loc = chip_location(s1_name)
                if loc not in self.events:
                    raise KeyError(f"{self.dataset_name}: no metadata row for location {loc!r} ({s1_name})")
                self.samples.append(
                    dict(
                        sar=os.path.join(data_root, "S1Hand", s1_name),
                        optical=os.path.join(data_root, "S2Hand", s1_name.replace("S1Hand", "S2Hand")),
                        label=os.path.join(data_root, "LabelHand", label_name),
                        event=loc,
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        ev = self.events[s["event"]]
        image, dates = {}, {}
        for sensor in self.sensors:
            arr = read_tif(s[sensor]).astype(np.float32)
            if sensor == SAR:
                arr = np.nan_to_num(arr)
            image[sensor] = torch.from_numpy(arr).unsqueeze(1)
            dates[sensor] = [ev[sensor]]
        target = torch.from_numpy(read_tif(s["label"])[0].astype(np.int64))
        return self.make_sample(image, target, ev["lat"], ev["lon"], dates)

    @staticmethod
    def download(root_path: str, gcs_bucket: str = "sen1floods11") -> None:
        """Copy the public bucket into root_path (needs google-cloud-storage).
        Equivalent: gsutil -m rsync -r gs://sen1floods11 <root_path>."""
        import concurrent.futures

        from google.cloud.storage import Client

        bucket = Client.create_anonymous_client().bucket(gcs_bucket)
        blobs = [b for b in bucket.list_blobs() if not b.name.endswith("/")]

        def fetch(blob):
            path = os.path.join(root_path, blob.name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            blob.download_to_filename(path)

        with concurrent.futures.ThreadPoolExecutor() as ex:
            list(ex.map(fetch, blobs))
