"""Shared pieces of the downstream datasets (sample contract: docs/ARCHITECTURE.md, 1.1).

Every dataset returns raw values (normalisation is a preprocessing op), all frames of each sensor in
chronological order, and per-sensor `epoch_days` (days since 1970-01-01). Day of year is never
computed here: `seamm.data.seasons.doy_from_epoch_days` derives it downstream.
"""

import datetime as dt
import json
import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from seamm.constants import OPTICAL

SPLITS = ("train", "val", "test")
EPOCH = dt.date(1970, 1, 1)

_YMD_SEP = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:$|[T ])")
_YMD_COMPACT = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def to_date(value, fmt: str | None = None) -> dt.date:
    """Parse a date. Without `fmt`, only year-first forms are accepted (YYYY-MM-DD, YYYY/MM/DD,
    optionally followed by a time, or YYYYMMDD as str or int), so day and month cannot be swapped."""
    if fmt is not None:
        return dt.datetime.strptime(str(value).strip(), fmt).date()
    if isinstance(value, dt.datetime):  # also pandas.Timestamp
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("missing date (NaT)")
        return dt.date.fromisoformat(str(value.astype("datetime64[D]")))
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        value = str(int(value))
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        s = value.strip()
        m = _YMD_SEP.match(s) or _YMD_COMPACT.match(s)
        if m:
            y, mo, d = (int(g) for g in m.groups())
            return dt.date(y, mo, d)
    raise ValueError(f"unsupported date {value!r}: expected YYYY-MM-DD, YYYY/MM/DD or YYYYMMDD")


def epoch_days(value, fmt: str | None = None) -> int:
    """Days since 1970-01-01 (see `to_date` for the accepted inputs)."""
    return (to_date(value, fmt) - EPOCH).days


def epoch_days_array(values, fmt: str | None = None) -> np.ndarray:
    return np.asarray([epoch_days(v, fmt) for v in values], dtype=np.int64)


def geometry_centroid(geometry: dict) -> tuple[float, float]:
    """(x, y) centroid of a GeoJSON geometry in its own coordinates.

    Polygons use the area-weighted planar formula (holes subtract); other geometries, or degenerate
    polygons, fall back to the mean of their vertices.
    """
    gtype, coords = geometry["type"], geometry["coordinates"]
    polygons = [coords] if gtype == "Polygon" else coords if gtype == "MultiPolygon" else None
    if polygons is not None:
        area = cx = cy = 0.0
        for poly in polygons:
            for k, ring in enumerate(poly):
                a, x, y = _ring_moments(np.asarray(ring, dtype=np.float64)[:, :2])
                sign = 1.0 if k == 0 else -1.0  # exterior ring first, then holes
                area += sign * abs(a)
                cx += sign * abs(a) * x
                cy += sign * abs(a) * y
        if area > 0:
            return cx / area, cy / area
    pts = np.asarray(list(_iter_points(coords)), dtype=np.float64)
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def _ring_moments(ring: np.ndarray) -> tuple[float, float, float]:
    x, y = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2.0
    if a == 0:
        return 0.0, float(x.mean()), float(y.mean())
    return float(a), float(((x + x1) * cross).sum() / (6 * a)), float(((y + y1) * cross).sum() / (6 * a))


def _iter_points(coords):
    if len(coords) and isinstance(coords[0], (int, float)):
        yield coords[:2]
        return
    for c in coords:
        yield from _iter_points(c)


def mgrs_square_center(tile: str) -> tuple[float, float]:
    """(lat, lon) of the centre of the 100 km MGRS square of a tile id like 'T31TFJ' or '31tfj'.

    Sentinel-2/HLS tiles (109.8 km) share the square's north-west corner, so the true tile centre is
    about 5 km further south-east; a point of the tile can be up to ~85 km away from this one.
    """
    import mgrs

    t = tile.upper()
    t = t[1:] if t.startswith("T") else t
    return tuple(float(v) for v in mgrs.MGRS().toLatLon(t + "5000050000"))


def read_geojson(path: str) -> tuple[list[dict], str | None]:
    """(feature properties, CRS name) of a GeoJSON file; each row keeps its geometry under '_geometry'."""
    with open(path) as f:
        data = json.load(f)
    crs = (data.get("crs") or {}).get("properties", {}).get("name")
    return [{**feat["properties"], "_geometry": feat.get("geometry")} for feat in data["features"]], crs


_WGS84_NAMES = (None, "EPSG:4326", "urn:ogc:def:crs:OGC:1.3:CRS84", "urn:ogc:def:crs:EPSG::4326", "CRS84")


def to_lat_lon(x, y, crs: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Reproject planar (x, y) in `crs` to (lat, lon) degrees; GeoJSON without CRS is lon/lat."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if crs in _WGS84_NAMES:
        return y, x
    from pyproj import Transformer

    # lists, not arrays: pyproj takes size-1 arrays down a deprecated scalar path
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x.ravel().tolist(), y.ravel().tolist())
    return np.asarray(lat, dtype=np.float64).reshape(x.shape), np.asarray(lon, dtype=np.float64).reshape(x.shape)


def _plain(value):
    """DictConfig/ListConfig -> plain containers (Hydra passes OmegaConf nodes to constructors)."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
    except ImportError:  # pragma: no cover
        return value
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


class SITSDataset(Dataset):
    """Base class of the downstream datasets.

    Subclasses set `available_sensors` / `default_sensors` (image keys) and `download_hint`, call
    `check_root()` before touching the disk, and build samples with `take_frames` + `make_sample`.
    `static_sensors` are image keys without acquisition dates (shape [C, 1, H, W], no metadata entry).
    `max_frames` caps T per sensor: a sorted random subset in train, evenly spaced in val/test.
    """

    available_sensors: tuple[str, ...] = (OPTICAL,)
    default_sensors: tuple[str, ...] = (OPTICAL,)
    static_sensors: tuple[str, ...] = ()
    download_hint: str = "No download helper exists for this dataset."

    def __init__(
        self,
        split: str,
        root_path: str,
        dataset_name: str,
        classes: list,
        num_classes: int,
        ignore_index: int,
        img_size: int,
        bands: dict,
        distribution: list,
        data_mean: dict,
        data_std: dict,
        data_min: dict | None = None,
        data_max: dict | None = None,
        multi_modal: bool = False,
        support_test: bool = True,
        fold_config: int | None = None,
        download_url: str | None = None,
        max_frames: int | None = None,
        sensors: list[str] | None = None,
        reference_date: str | None = None,
    ):
        # ISO date; the L-TAE "normal" encoding of the per-date protocol counts days since it.
        self.reference_date = reference_date
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.split = split
        self.root_path = str(root_path)
        self.dataset_name = dataset_name
        self.classes = list(_plain(classes))
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.img_size = int(img_size)
        self.bands = _plain(bands)
        self.distribution = list(_plain(distribution))
        self.data_mean = _plain(data_mean)
        self.data_std = _plain(data_std)
        self.data_min = _plain(data_min)
        self.data_max = _plain(data_max)
        self.multi_modal = bool(multi_modal)
        self.support_test = bool(support_test)
        self.fold_config = fold_config
        self.download_url = download_url
        if max_frames is not None and int(max_frames) < 1:
            raise ValueError(f"max_frames must be >= 1 or None, got {max_frames}")
        self.max_frames = None if max_frames is None else int(max_frames)
        sensors = list(_plain(sensors)) if sensors is not None else list(self.default_sensors)
        unknown = [s for s in sensors if s not in self.available_sensors]
        if unknown or not sensors:
            raise ValueError(f"{dataset_name}: sensors {sensors} not a non-empty subset of {self.available_sensors}")
        self.sensors = sensors

    def check_root(self, *required: str) -> None:
        """Raise FileNotFoundError if root_path (or a required file below it) is missing; never downloads."""
        if not os.path.isdir(self.root_path):
            raise FileNotFoundError(
                f"{self.dataset_name}: root_path {self.root_path!r} does not exist. {self.download_hint} "
                "(datasets are never downloaded automatically)."
            )
        for rel in required:
            path = os.path.join(self.root_path, rel)
            if not os.path.exists(path):
                raise FileNotFoundError(f"{self.dataset_name}: required file {path!r} is missing. {self.download_hint}")

    def select_frames(self, n: int) -> np.ndarray:
        """Sorted positions of the frames to keep out of `n` chronologically ordered frames."""
        k = self.max_frames
        if k is None or n <= k:
            return np.arange(n)
        if self.split == "train":
            return np.sort(torch.randperm(n)[:k].numpy())
        return np.linspace(0, n - 1, k).round().astype(np.int64)

    def take_frames(self, series, dates) -> tuple[torch.Tensor, np.ndarray]:
        """Sort a [T, C, H, W] series (array or memmap) by date, apply the frame cap and return
        (FloatTensor[C, T', H, W], epoch_days[T']). Only the selected frames are read."""
        dates = np.asarray(dates, dtype=np.int64)
        if len(series) != len(dates):
            raise ValueError(f"{self.dataset_name}: {len(series)} frames but {len(dates)} dates")
        order = np.argsort(dates, kind="stable")
        idx = order[self.select_frames(len(order))]
        frames = np.asarray(series[idx], dtype=np.float32)
        return torch.from_numpy(frames).permute(1, 0, 2, 3).contiguous(), dates[idx]

    def make_sample(self, image: dict, target, lat: float, lon: float, dates: dict) -> dict:
        """Assemble the contract sample; checks that every dated sensor has one date per frame."""
        out_img, meta = {}, {
            "lat_deg": torch.tensor(float(lat), dtype=torch.float32),
            "lon_deg": torch.tensor(float(lon), dtype=torch.float32),
        }
        for sensor, frames in image.items():
            frames = torch.as_tensor(frames, dtype=torch.float32)
            if frames.dim() != 4:
                raise ValueError(f"{self.dataset_name}: image[{sensor!r}] must be [C, T, H, W], got {tuple(frames.shape)}")
            out_img[sensor] = frames
            if sensor in self.static_sensors:
                continue
            d = torch.as_tensor(np.asarray(dates[sensor], dtype=np.int64)).reshape(-1)
            if d.numel() != frames.shape[1]:
                raise ValueError(f"{self.dataset_name}: {sensor} has T={frames.shape[1]} but {d.numel()} dates")
            meta[sensor] = {"epoch_days": d}
        return {"image": out_img, "target": target, "metadata": meta}

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> dict:
        raise NotImplementedError

    @staticmethod
    def download(*args, **kwargs) -> None:
        raise NotImplementedError("this dataset has no download helper")


class GeoBenchSegmentation(SITSDataset):
    """Single-date GEO-Bench segmentation task, processed layout:

        root_path/metadata_formatted.geojson   (ID_PATCH, split_geobench, date, lat, lon)
        root_path/DATA_S2/S2_<ID>.npy           [C+1, H, W]; the last channel (cloud probability) is dropped
        root_path/ANNOTATIONS/ParcelIDs_<ID>.npy [H, W] class map

    lat/lon come from the metadata (per patch).
    """

    split_names = {"train": "train", "val": "valid", "test": "test"}
    download_hint = (
        "No helper: build the processed layout from GEO-Bench and point root_path to it"
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.check_root("metadata_formatted.geojson")
        rows, _ = read_geojson(os.path.join(self.root_path, "metadata_formatted.geojson"))
        rows = [r for r in rows if r["split_geobench"] == self.split_names[self.split]]
        self.samples = [
            dict(id=str(r["ID_PATCH"]), days=epoch_days(r["date"]), lat=float(r["lat"]), lon=float(r["lon"]))
            for r in rows
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        arr = np.load(os.path.join(self.root_path, "DATA_S2", f"S2_{s['id']}.npy"), allow_pickle=False)
        if arr.ndim != 3:
            raise ValueError(f"{self.dataset_name}: expected [C, H, W] for S2_{s['id']}.npy, got {arr.shape}")
        optical = torch.from_numpy(arr[:-1].astype(np.float32)).unsqueeze(1)
        target = torch.from_numpy(
            np.load(os.path.join(self.root_path, "ANNOTATIONS", f"ParcelIDs_{s['id']}.npy"), allow_pickle=False)
        ).long()
        return self.make_sample({OPTICAL: optical}, target, s["lat"], s["lon"], {OPTICAL: [s["days"]]})
