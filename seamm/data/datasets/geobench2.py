"""GEO-Bench-2 datasets read from their `.tortilla` files, with the official train/validation/test splits.
Values are returned raw, in the stored units:

    PASTIS  s2 int16 [T, 10, 128, 128]; s1a / s1d float16 [T, 3, 128, 128] in dB (VV, VH, VV-VH); the class
            map is channel 0 of `semantic` (0..19, 19 = void). Both orbits form one `sar` sensor [VV, VH],
            frames merged by date.
    BEN-v2  s1 float32 [2, 120, 120] in dB, stored as [VH, VV] and returned as [VV, VH]; s2 uint16
            [12, 120, 120]; one date shared by both sensors.
    So2Sat  s1 float32 [2, 32, 32] (zero-mean, not dB); s2 float32 [10, 32, 32] reflectance in [0, 1]. No date
            or location: use a fixed-slot season assignment.
    CloudSEN12  s2l2a uint16 [14, 512, 512]: B1..B12 (with B8A) then AOT and WVP, which are dropped; no S1; one
            date; location from the footprint centroid.
    KuroSiwo  post_event float32 [2, 224, 224] linear backscatter (VV, VH), returned in dB with the pixels flagged
            by `invalid_data` set to the image mean; the pre-event images and the DEM are not read. Mask 0 no
            water, 1 permanent water, 2 flood, 3 no data (-> ignore_index); the date is the flood date."""

from __future__ import annotations

import os

import numpy as np
import torch

from seamm.constants import OPTICAL, SAR
from seamm.data.datasets.base import SITSDataset, epoch_days_array
from seamm.data.tortilla import SPLIT, Tortilla, read_gtiff, read_hdf5

S2_FILL = -10000

SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}
SECONDS_PER_DAY = 86400


class GeoBench2Dataset(SITSDataset):
    """Shared part: opens the tortilla parts (`files`, relative to root_path), keeps the split's rows."""

    available_sensors = (OPTICAL, SAR)
    default_sensors = (OPTICAL, SAR)
    files: tuple[str, ...] = ()
    hf_name: str = ""

    def __init__(self, files: list[str] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.files = tuple(files) if files is not None else tuple(self.files)
        self.check_root(*self.files)
        self.tortilla = Tortilla([os.path.join(self.root_path, f) for f in self.files])
        meta = self.tortilla.metadata
        self.rows = np.flatnonzero((meta[SPLIT] == SPLIT_NAMES[self.split]).to_numpy())
        self.table = meta.iloc[self.rows].reset_index(drop=True)
        self._class_index = {c: k for k, c in enumerate(self.classes)}

    @property
    def download_hint(self) -> str:
        return (f"Download it with: python tools/download_geobench2.py {self.hf_name} --dest <dir> "
                f"(Hugging Face aialliance/{self.hf_name}) and point root_path to <dir>/{self.hf_name}")

    def class_index(self, name: str) -> int:
        try:
            return self._class_index[str(name)]
        except KeyError:
            raise ValueError(f"{self.dataset_name}: label {name!r} is not in the configured classes") from None

    def items(self, i: int) -> dict[str, int]:
        """tortilla:id -> inner position of the items of sample i."""
        inner = self.tortilla.inner(self.rows[i])
        return {str(k): n for n, k in enumerate(inner["tortilla:id"])}

    def read(self, i: int, item: str):
        pos = self.items(i)
        if item not in pos:
            raise KeyError(f"{self.dataset_name}: sample {i} has no item {item!r} (items: {list(pos)})")
        return self.tortilla.read_bytes(self.rows[i], pos[item])

    def __len__(self) -> int:
        return len(self.rows)


class GB2Pastis(GeoBench2Dataset):
    """PASTIS (GEO-Bench-2 `aialliance/pastis`, 3 parts): S2 + S1 (both orbits) series, 20-class
    semantic segmentation (19 = void, the ignore_index). Splits are spread over the parts."""

    files = ("geobench_pastis.0000.part.tortilla", "geobench_pastis.0001.part.tortilla",
             "geobench_pastis.0002.part.tortilla")
    hf_name = "pastis"
    sar_orbits = ("s1a", "s1d")
    sar_channels = [0, 1]  # VV, VH; channel 2 (VV-VH) dropped

    available_sensors = (OPTICAL, SAR, "sar_desc")
    ORBIT_MODES = ("merge", "separate", "asc", "desc")

    def __init__(self, sar_orbit_stats: dict | None = None, sar_orbit_mode: str = "merge", **kwargs):
        """sar_orbit_stats: {orbit: {mean: [VV, VH], std: [VV, VH]}}: z-score each orbit (GEO-Bench-2
        normalises the orbits separately); the config's sar mean/std are then 0 / 1.
        sar_orbit_mode: merge (both orbits in `sar`, by date) | separate (`sar` ascending, `sar_desc`
        descending) | asc | desc (one orbit in `sar`)."""
        if sar_orbit_mode not in self.ORBIT_MODES:
            raise ValueError(f"sar_orbit_mode must be one of {self.ORBIT_MODES}, got {sar_orbit_mode!r}")
        self.sar_orbit_mode = sar_orbit_mode
        super().__init__(**kwargs)
        self.sar_orbit_stats = None
        if sar_orbit_stats:
            self.sar_orbit_stats = {o: (np.asarray(v["mean"], np.float32)[:, None, None],
                                        np.asarray(v["std"], np.float32)[:, None, None])
                                    for o, v in sar_orbit_stats.items()}

    def __getitem__(self, i: int) -> dict:
        inner = self.tortilla.inner(self.rows[i])
        pos = {str(k): n for n, k in enumerate(inner["tortilla:id"])}
        dates = {str(k): d for k, d in zip(inner["tortilla:id"], inner["dates"])}
        image, days = {}, {}
        if OPTICAL in self.sensors:
            s2 = read_hdf5(self.tortilla.read_bytes(self.rows[i], pos["s2"]))
            d2 = epoch_days_array(dates["s2"])
            # Frames that are entirely S2_FILL (no acquisition, ~0.5%) are dropped.
            keep = ~(s2 == S2_FILL).reshape(len(s2), -1).all(1)
            if not keep.all() and keep.any():
                s2, d2 = s2[keep], np.asarray(d2)[keep]
            image[OPTICAL], days[OPTICAL] = self.take_frames(s2, d2)
        orbits = {"merge": {SAR: ("s1a", "s1d")}, "separate": {SAR: ("s1a",), "sar_desc": ("s1d",)},
                  "asc": {SAR: ("s1a",)}, "desc": {SAR: ("s1d",)}}[self.sar_orbit_mode]
        for sensor, names in orbits.items():
            if sensor not in self.sensors:
                continue
            series, d = [], []
            for orbit in names:
                arr = read_hdf5(self.tortilla.read_bytes(self.rows[i], pos[orbit]))[:, self.sar_channels]
                if self.sar_orbit_stats is not None:
                    mean, std = self.sar_orbit_stats[orbit]
                    arr = (arr.astype(np.float32) - mean) / std
                series.append(arr)
                d.append(epoch_days_array(dates[orbit]))
            image[sensor], days[sensor] = self.take_frames(np.concatenate(series), np.concatenate(d))
        sem = read_hdf5(self.tortilla.read_bytes(self.rows[i], pos["semantic"]))
        target = torch.from_numpy(np.asarray(sem[0], dtype=np.int64))
        r = self.table.iloc[i]
        return self.make_sample(image, target, r["lat"], r["lon"], days)


class GB2BENv2(GeoBench2Dataset):
    """BigEarthNet v2 (GEO-Bench-2 `aialliance/benv2`, 20k/4k/4k subset): S2 + S1 at one date,
    19-label multilabel (FloatTensor[19] multi-hot)."""

    files = ("geobench_benv2.tortilla",)
    hf_name = "benv2"
    sar_channels = [1, 0]  # stored [VH, VV] -> [VV, VH]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.targets = np.zeros((len(self.table), self.num_classes), dtype=np.float32)
        for k, labels in enumerate(self.table["labels"]):
            self.targets[k, [self.class_index(n) for n in labels]] = 1.0
        self.days = (self.table["stac:time_start"].to_numpy(np.float64) // SECONDS_PER_DAY).astype(np.int64)

    def __getitem__(self, i: int) -> dict:
        image, days = {}, {}
        if OPTICAL in self.sensors:
            image[OPTICAL] = torch.from_numpy(read_gtiff(self.read(i, "s2")).astype(np.float32)).unsqueeze(1)
            days[OPTICAL] = [self.days[i]]
        if SAR in self.sensors:
            s1 = read_gtiff(self.read(i, "s1"))[self.sar_channels]
            image[SAR] = torch.from_numpy(s1.astype(np.float32)).unsqueeze(1)
            days[SAR] = [self.days[i]]
        r = self.table.iloc[i]
        return self.make_sample(image, torch.from_numpy(self.targets[i].copy()), r["lat"], r["lon"], days)


class GB2So2Sat(GeoBench2Dataset):
    """So2Sat LCZ42 (GEO-Bench-2 `aialliance/so2sat`): S2 + S1, one undated frame, 17-class
    classification (LongTensor scalar). No date or location exists: epoch_days 0, lat/lon 0.0."""

    files = ("geobench_so2sat.tortilla",)
    hf_name = "so2sat"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.targets = np.asarray([self.class_index(n) for n in self.table["labels"]], dtype=np.int64)

    def __getitem__(self, i: int) -> dict:
        image, days = {}, {}
        for sensor, item in ((OPTICAL, "s2"), (SAR, "s1")):
            if sensor in self.sensors:
                image[sensor] = torch.from_numpy(read_gtiff(self.read(i, item)).astype(np.float32)).unsqueeze(1)
                days[sensor] = [0]
        return self.make_sample(image, torch.tensor(self.targets[i]), 0.0, 0.0, days)


def centroid_lat_lon(wkt: str) -> tuple[float, float]:
    """(lat, lon) of a "POINT (lon lat)" WKT string."""
    lon, lat = (float(v) for v in str(wkt).split("(", 1)[1].rstrip(") ").split())
    return lat, lon


class GB2SingleDateSegmentation(GeoBench2Dataset):
    """One sensor at one date, a class map per pixel: `image_item` -> `sensor`, `target_item` -> target."""

    sensor = OPTICAL
    image_item = target_item = ""
    image_channels = slice(None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.days = (self.table["stac:time_start"].to_numpy(np.float64) // SECONDS_PER_DAY).astype(np.int64)
        self.lat_lon = self.locations()

    def locations(self) -> np.ndarray:
        return self.table[["lat", "lon"]].to_numpy(np.float64)

    def read_image(self, i: int) -> np.ndarray:
        return read_gtiff(self.read(i, self.image_item))[self.image_channels].astype(np.float32)

    def read_target(self, i: int) -> np.ndarray:
        return read_gtiff(self.read(i, self.target_item)).astype(np.int64)

    def __getitem__(self, i: int) -> dict:
        image = torch.from_numpy(self.read_image(i)).unsqueeze(1)
        target = torch.from_numpy(self.read_target(i)).reshape(image.shape[-2:])
        lat, lon = self.lat_lon[i]
        return self.make_sample({self.sensor: image}, target, lat, lon, {self.sensor: [self.days[i]]})


class GB2CloudSEN12(GB2SingleDateSegmentation):
    """CloudSEN12+ (GEO-Bench-2 `aialliance/cloudsen12`): one S2 L2A image, 4-class cloud segmentation."""

    files = ("geobench_cloudsen12.tortilla",)
    hf_name = "cloudsen12"
    available_sensors = default_sensors = (OPTICAL,)
    sensor, image_item, target_item = OPTICAL, "s2l2a", "target"
    image_channels = slice(0, 12)  # B1..B12; the stored AOT and WVP layers are not reflectance bands

    def locations(self) -> np.ndarray:
        return np.asarray([centroid_lat_lon(w) for w in self.table["stac:centroid"]], dtype=np.float64)


class GB2KuroSiwo(GB2SingleDateSegmentation):
    """Kuro Siwo (GEO-Bench-2 `aialliance/kuro_siwo`): flood mapping from the post-event S1 image alone."""

    files = ("geobench_kuro_siwo.tortilla",)
    hf_name = "kuro_siwo"
    available_sensors = default_sensors = (SAR,)
    sensor, image_item, target_item = SAR, "post_event", "mask"
    no_data = 3

    def locations(self) -> np.ndarray:
        return np.asarray([centroid_lat_lon(w) for w in self.table["stac:centroid"]], dtype=np.float64)

    def read_image(self, i: int) -> np.ndarray:
        linear = read_gtiff(self.read(i, self.image_item)).astype(np.float64)
        valid = (read_gtiff(self.read(i, "invalid_data"))[0] > 0) & (linear > 0).all(0)
        db = np.zeros(linear.shape, dtype=np.float32)
        for c in range(len(linear)):
            v = 10 * np.log10(linear[c][valid])
            db[c] = v.mean() if v.size else 0.0
            db[c][valid] = v
        return db

    def read_target(self, i: int) -> np.ndarray:
        mask = super().read_target(i)
        return np.where(mask == self.no_data, self.ignore_index, mask)
