"""SSL4EO-S12 v1.1 streamed from webdataset shards (Hugging Face or a local mirror).

Layout: `{root}/{split}/{S2L2A,S1GRD}/ssl4eos12_shard_XXXXXX.tar`; each tar member
`<key>.zarr.zip` is a consolidated zarr v2 store with `bands` (time, band, y, x) (S2L2A int16, S1GRD
float16 in dB), `band`, `time` (ns since 1970), `center_lat`, `center_lon` and, for S2, `cloud_mask`
(SEnSeI-v2 classes; 3 thin and 4 thick cloud). Samples follow docs/ARCHITECTURE.md 1.1, with all 4
frames per sensor in date order. Pretraining samples carry no target.

S1/S2 members are joined by key (mismatches are counted and logged), the training stream is seeded per
(seed, epoch, rank, worker), and validation gives every rank the same number of samples.
"""

from __future__ import annotations

import collections
import functools
import io
import logging
import random
import re

import fsspec
import numpy as np
import torch
import webdataset as wds
import zarr
from torch.utils.data import IterableDataset
from webdataset import tariterators
from webdataset.utils import make_seed, pytorch_worker_info

from seamm.constants import OPTICAL, SAR, SSL4EO_BANDS
from seamm.data.remote import open_stream
from seamm.data.seasons import doy_from_epoch_days, epoch_days_from_datetime64

log = logging.getLogger(__name__)

HF_URL = "https://huggingface.co/datasets/embed2scale/SSL4EO-S12-v1.1/resolve/main"
SENSOR_DIRS = {OPTICAL: "S2L2A", SAR: "S1GRD"}
SHARD_NAME = "ssl4eos12_shard_{:06d}.tar"
CLOUD_CLASSES = (3, 4)
N_SAMPLES = {"train": 243968, "val": 2176}
N_SHARDS = {"train": 477, "val": 5}
_META_KEYS = ("__key__", "__url__", "__local_path__", "__shard__", "__index__")


class ShardKeyMismatch(ValueError):
    """A member of one sensor's tar has no partner with the same key in another sensor's tar."""


class CountingHandler:
    """webdataset exception handler: counts problems by kind, logs the first `max_logged` of each kind
    and then every power of two, and continues (mode "warn") or re-raises (mode "raise")."""

    def __init__(self, name: str = "ssl4eo", mode: str = "warn", max_logged: int = 20):
        if mode not in ("warn", "raise"):
            raise ValueError(f"handler mode must be warn or raise, got {mode!r}")
        self.name, self.mode, self.max_logged = name, mode, max_logged
        self.counts: collections.Counter = collections.Counter()

    def __call__(self, exn: Exception) -> bool:
        if self.mode == "raise":
            raise exn
        kind = type(exn).__name__
        self.counts[kind] += 1
        n = self.counts[kind]
        if n <= self.max_logged or n & (n - 1) == 0:
            log.warning("[%s] skipped (%s #%d): %s", self.name, kind, n, exn)
        return True


HTTP_OPENERS = ("python", "curl")


def _open_url(url: str, http: str = "python"):
    """Open a shard (local path or URL); tests replace it to serve tars from memory.
    http=python: seamm.data.remote (resumes dropped connections, sends $HF_TOKEN to huggingface.co);
    http=curl: webdataset's curl pipe (anonymous; a dropped connection loses the rest of the shard)."""
    if http == "python" and url.startswith(("http://", "https://")):
        return open_stream(url)
    return wds.gopen(url)


def _iter_tar(url: str, handler, http: str = "python"):
    stream = _open_url(url, http=http)
    try:
        files = tariterators.tar_file_expander([{"url": url, "stream": stream}], handler=handler)
        yield from tariterators.group_by_keys(files, handler=handler)
    finally:
        if hasattr(stream, "close"):
            stream.close()


def _merge_by_key(iters: dict, shard: str, handler, lookahead: int):
    """Join per-sensor sample streams on __key__; unmatched members go to the handler."""
    sensors = list(iters)
    pending = {s: collections.OrderedDict() for s in sensors}
    active = list(sensors)
    while active:
        for s in list(active):
            try:
                smp = next(iters[s])
            except StopIteration:
                active.remove(s)
                continue
            key = smp["__key__"]
            pending[s][key] = smp
            if all(key in pending[o] for o in sensors):
                yield key, {o: pending[o].pop(key) for o in sensors}
            for o in sensors:
                while len(pending[o]) > lookahead:
                    k, _ = pending[o].popitem(last=False)
                    if not handler(ShardKeyMismatch(f"{shard}: {o} member {k!r} has no partner")):
                        return
    for o in sensors:
        for k in pending[o]:
            if not handler(ShardKeyMismatch(f"{shard}: {o} member {k!r} has no partner")):
                return


def _zip_sensor_shards(groups, sensors: list[str], handler, lookahead: int = 16, http: str = "python"):
    """For each shard group {url: name, urls: {sensor: url}, index: i}, yield one dict per key with
    the raw members of every sensor, plus __shard__ (i) and __index__ (position inside the shard)."""
    for group in groups:
        try:
            iters = {s: _iter_tar(group["urls"][s], handler, http) for s in sensors}
            for pos, (key, members) in enumerate(_merge_by_key(iters, group["url"], handler, lookahead)):
                out = {"__key__": key, "__url__": group["url"], "__shard__": group["index"], "__index__": pos}
                out.update(members)
                yield out
        except Exception as exn:  # a broken shard: the handler logs it and the stream moves on
            exn.args = exn.args + (group.get("url"),)
            if handler(exn):
                continue
            break


def _zarr_member(members: dict) -> bytes:
    for k, v in members.items():
        if k not in _META_KEYS and (k == "zarr.zip" or k.endswith(".zarr.zip")):
            return v
    raise ValueError(f"no .zarr.zip member among {[k for k in members if k not in _META_KEYS]}")


def open_zarr_bytes(raw: bytes):
    mapper = fsspec.filesystem("zip", fo=io.BytesIO(raw), block_size=None).get_mapper("")
    try:
        return zarr.open_consolidated(mapper, mode="r")
    except KeyError:
        return zarr.open_group(mapper, mode="r")


def canonical_band(name) -> str:
    """'B01' -> 'B1', 'B8A' -> 'B8A', 'vv' -> 'VV'."""
    name = (name.decode() if isinstance(name, bytes) else str(name)).strip().upper()
    m = re.fullmatch(r"B0(\d)", name)
    return f"B{m.group(1)}" if m else name


_TIME_UNITS = {"nanoseconds": "ns", "microseconds": "us", "milliseconds": "ms", "seconds": "s",
               "minutes": "m", "hours": "h", "days": "D"}


def read_epoch_days(arr) -> np.ndarray:
    """Days since 1970-01-01 from a zarr time array (datetime64, or numbers with CF 'units';
    without units the values are taken as ns since 1970, as in SSL4EO v1.1)."""
    v = np.asarray(arr[...]).reshape(-1)
    if np.issubdtype(v.dtype, np.datetime64):
        return epoch_days_from_datetime64(v)
    units = arr.attrs.get("units") if hasattr(arr, "attrs") else None
    if units is None:
        return epoch_days_from_datetime64(v.astype(np.int64).astype("datetime64[ns]"))
    m = re.fullmatch(r"\s*(\w+)\s+since\s+(.+?)\s*", str(units))
    if m is None or m.group(1).lower() not in _TIME_UNITS:
        raise ValueError(f"unsupported time units {units!r}")
    unit = _TIME_UNITS[m.group(1).lower()]
    ref = np.datetime64(m.group(2).replace(" ", "T").rstrip("Z"), "ns")
    return epoch_days_from_datetime64(ref + v.astype(np.int64).astype(f"timedelta64[{unit}]"))


_NATIVE_DTYPES = (np.dtype(np.int16), np.dtype(np.float16))


def read_sensor(z, bands: list[str], with_cloud: bool, keep_dtype: bool = False):
    """(x [C, T, H, W] in `bands` order and date order, epoch_days int64 [T], cloud_frac [T] | None).

    x is float32, or with keep_dtype the stored dtype when it is int16 (S2L2A) or float16 (S1GRD), which
    both hold every value exactly; other stored dtypes are converted to float32."""
    arr = z["bands"]
    dims = arr.attrs.get("_ARRAY_DIMENSIONS")
    if dims is not None and list(dims) != ["time", "band", "y", "x"]:
        raise ValueError(f"unexpected bands dims {dims}")
    data = np.asarray(arr[...])
    names = [canonical_band(b) for b in np.asarray(z["band"][...]).reshape(-1)]
    if data.ndim != 4 or data.shape[1] != len(names):
        raise ValueError(f"bands has shape {data.shape} for {len(names)} band names (expected time, band, y, x)")
    missing = [b for b in bands if b not in names]
    if missing:
        raise ValueError(f"bands {missing} not in the store ({names})")
    t = read_epoch_days(z["time"])
    if t.shape[0] != data.shape[0]:
        raise ValueError(f"{t.shape[0]} dates for {data.shape[0]} frames")
    order = np.argsort(t, kind="stable")
    out_dtype = data.dtype if keep_dtype and data.dtype in _NATIVE_DTYPES else np.float32
    x = data[np.ix_(order, [names.index(b) for b in bands])]
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(1, 0, 2, 3), dtype=out_dtype))
    cloud = None
    if with_cloud and "cloud_mask" in z:
        cm = np.asarray(z["cloud_mask"][...])
        if cm.shape[0] != data.shape[0]:
            raise ValueError(f"cloud_mask has {cm.shape[0]} frames for {data.shape[0]}")
        cloud = torch.from_numpy(np.isin(cm[order], CLOUD_CLASSES).mean(axis=(1, 2)).astype(np.float32))
    return x, torch.from_numpy(t[order].astype(np.int64)), cloud


def open_stores(sample: dict, sensors: list[str]) -> dict:
    """Raw joined members -> {sensor: zarr group}."""
    return {s: open_zarr_bytes(_zarr_member(sample[s])) for s in sensors}


def build_sample(stores: dict, sensors: list[str], bands: dict, cloud_frac: bool = True,
                 keep_dtype: bool = False) -> dict:
    """Zarr-like stores of every sensor -> sample dict of docs/ARCHITECTURE.md 1.1 (keep_dtype: see `read_sensor`)."""
    image, meta = {}, {}
    lat = lon = None
    for s in sensors:
        z = stores[s]
        x, epoch_days, cloud = read_sensor(z, bands[s], cloud_frac and s == OPTICAL, keep_dtype)
        image[s] = x
        meta[s] = {"epoch_days": epoch_days, "doy": doy_from_epoch_days(epoch_days)}
        if cloud is not None:
            meta[s]["cloud_frac"] = cloud
        if lat is None:
            lat = float(np.asarray(z["center_lat"][...]).reshape(-1)[0])
            lon = float(np.asarray(z["center_lon"][...]).reshape(-1)[0])
    meta["lat_deg"] = torch.tensor(lat, dtype=torch.float32)
    meta["lon_deg"] = torch.tensor(lon, dtype=torch.float32)
    return {"image": image, "metadata": meta}


def decode_sample(sample: dict, sensors: list[str], bands: dict, cloud_frac: bool = True,
                  keep_dtype: bool = False) -> dict:
    """Raw joined members -> sample dict of docs/ARCHITECTURE.md 1.1 (keep_dtype: see `read_sensor`)."""
    return build_sample(open_stores(sample, sensors), sensors, bands, cloud_frac, keep_dtype)


def _split_count(total: int, parts: int, i: int) -> int:
    return total // parts + (1 if i < total % parts else 0)


class SSL4EOWeb(IterableDataset):
    """SSL4EO-S12 v1.1 as an IterableDataset; `len()` is the number of samples per rank and epoch.

    train: shards drawn with replacement (`resampled=True`, wds.ResampledShards seeded per
    (seed, epoch, rank, worker)) or a per-epoch shuffled pass split by node and worker
    (`resampled=False`); a shuffle buffer over raw members (about 5 MB each); each rank yields exactly
    floor(N_train / world_size) samples per epoch (split over its workers, via with_epoch).
    val: the shard list in order; sample g = shard * shard_size + position goes to rank g % world_size,
    and only g < world_size * floor(N_val / world_size) is used, so every rank gets the same count.
    Call `set_epoch(e)` before each epoch so non-persistent workers draw new shards.
    keep_dtype=True leaves the images as int16 (S2L2A) / float16 (S1GRD) instead of float32; pair it with
    NormalizeMeanStd(on_device=True) so the conversion and normalisation happen on the GPU.
    """

    def __init__(self, split: str = "train", root_path: str | None = None, download_url: str = HF_URL,
                 sensors=(OPTICAL, SAR), bands: dict | None = None, n_samples: dict | None = None,
                 n_shards: dict | None = None, shard_size: int = 512, shuffle_buffer: int = 200,
                 shuffle_initial: int = 50, seed: int = 0, resampled: bool | None = None,
                 cloud_frac: bool = True, handler: str = "warn", key_lookahead: int = 16,
                 img_size: int = 264, data_mean: dict | None = None, data_std: dict | None = None,
                 ignore_index: int = -1, num_classes: int = 0, dataset_name: str = "ssl4eo_web",
                 keep_dtype: bool = False, http_opener: str = "python"):
        n_samples = {**N_SAMPLES, **(n_samples or {})}
        n_shards = {**N_SHARDS, **(n_shards or {})}
        if split not in n_samples or split not in n_shards:
            raise ValueError(f"SSL4EO v1.1 has no {split!r} split (available: {sorted(n_samples)})")
        self.split = split
        self.sensors = [s for s in (OPTICAL, SAR) if s in sensors]
        if not self.sensors or len(self.sensors) != len(list(sensors)):
            raise ValueError(f"sensors must be a non-empty subset of {list(SENSOR_DIRS)}, got {sensors}")
        bands = bands or SSL4EO_BANDS
        self.bands = {s: list(bands[s]) for s in self.sensors}
        self.base = str(root_path if root_path else download_url).rstrip("/")
        self.n_total, self.n_shards, self.shard_size = int(n_samples[split]), int(n_shards[split]), int(shard_size)
        self.shuffle_buffer, self.shuffle_initial = int(shuffle_buffer), int(shuffle_initial)
        self.seed = int(seed)
        self.resampled = (split == "train") if resampled is None else bool(resampled)
        self.cloud_frac, self.key_lookahead, self.keep_dtype = cloud_frac, int(key_lookahead), bool(keep_dtype)
        self.handler_mode = handler
        if http_opener not in HTTP_OPENERS:
            raise ValueError(f"http_opener must be one of {HTTP_OPENERS}, got {http_opener!r}")
        self.http_opener = http_opener
        self.img_size, self.data_mean, self.data_std = img_size, data_mean, data_std
        self.ignore_index, self.num_classes, self.dataset_name = ignore_index, num_classes, dataset_name
        self.transform = None
        self._epoch: int | None = None
        self._iterations = 0
        self._handler: CountingHandler | None = None

    def set_transform(self, fn) -> None:
        """Per-sample function appended after decoding (the Preprocessor)."""
        self.transform = fn

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    @property
    def handler(self) -> CountingHandler:
        if self._handler is None:
            self._handler = CountingHandler(f"ssl4eo/{self.split}", self.handler_mode)
        return self._handler

    def __len__(self) -> int:
        return self.n_total // pytorch_worker_info()[1]

    def batches_per_epoch(self, batch_size: int, num_workers: int = 0, drop_last: bool = True) -> int:
        """Batches one rank's DataLoader yields per epoch (each worker batches its own share)."""
        n, w = len(self), max(int(num_workers), 1)
        counts = [_split_count(n, w, i) for i in range(w)]
        return sum(c // batch_size if drop_last else -(-c // batch_size) for c in counts)

    def shard_names(self) -> list[str]:
        return [SHARD_NAME.format(i) for i in range(1, self.n_shards + 1)]

    def sensor_url(self, sensor: str, name: str) -> str:
        return f"{self.base}/{self.split}/{SENSOR_DIRS[sensor]}/{name}"

    def _expand(self, src):
        index = {n: i for i, n in enumerate(self.shard_names())}
        for item in src:
            name = item["url"]
            yield {"url": name, "index": index[name], "urls": {s: self.sensor_url(s, name) for s in self.sensors}}

    def _owned_val(self, src, rank: int, world: int):
        limit = world * (self.n_total // world)
        for smp in src:
            if smp["__index__"] >= self.shard_size:
                raise ValueError(f"shard {smp['__url__']} has more than shard_size={self.shard_size} samples")
            g = smp["__shard__"] * self.shard_size + smp["__index__"]
            if g % world == rank and g < limit:
                yield smp

    def _stages(self, epoch: int, rank: int, world: int, worker: int) -> list:
        names = self.shard_names()
        zip_stage = functools.partial(_zip_sensor_shards, sensors=self.sensors, handler=self.handler,
                                      lookahead=self.key_lookahead, http=self.http_opener)
        if self.split == "train" and self.resampled:
            stages = [wds.ResampledShards(names, seed=make_seed(self.seed, epoch), deterministic=True)]
        elif self.split == "train":
            stages = [wds.SimpleShardList(names, seed=make_seed(self.seed, epoch)), wds.split_by_node,
                      wds.split_by_worker]
        else:
            stages = [wds.SimpleShardList(names), wds.split_by_worker]
        stages += [self._expand, zip_stage]
        if self.split == "train":
            rng = random.Random(make_seed(self.seed, epoch, rank, worker, 1))
            stages.append(wds.shuffle(self.shuffle_buffer, initial=self.shuffle_initial, rng=rng))
        else:
            stages.append(functools.partial(self._owned_val, rank=rank, world=world))
        decode = functools.partial(decode_sample, sensors=self.sensors, bands=self.bands, cloud_frac=self.cloud_frac,
                                   keep_dtype=self.keep_dtype)
        stages.append(wds.map(decode, handler=self.handler))
        if self.transform is not None:
            stages.append(wds.map(self.transform))
        return stages

    def __iter__(self):
        rank, world, worker, n_workers = pytorch_worker_info()
        epoch = self._epoch if self._epoch is not None else self._iterations
        self._iterations += 1
        pipeline = wds.DataPipeline(*self._stages(epoch, rank, world, worker))
        if self.split == "train":
            pipeline = pipeline.with_epoch(_split_count(len(self), n_workers, worker))
        return iter(pipeline)
