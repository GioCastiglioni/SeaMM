"""Per-sample preprocessing.

`Preprocessor` runs `ops -> extra_ops -> post_ops`: per-band ops, then the seasonal ops of a
`temporal/` config, then spatial ops (cheaper once T is reduced). `op.setup(meta) -> meta` is called in
that order, so every op sees the bands, statistics and sizes left by the previous ones. Build it with
`_recursive_=False`, otherwise Hydra also instantiates `dataset_cfg` and `encoder_cfg`:

    instantiate(cfg.preprocessing.train, dataset_cfg=cfg.dataset, encoder_cfg=cfg.model,
                seasons_cfg=cfg.seasons, extra_ops=cfg.temporal.ops, _recursive_=False)

Images are `[C, T, H, W]` per sensor; ops that drop or reorder frames go through `select_frames`.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from seamm.constants import BAND_MASK, N_SLOTS, NORM_MEAN, NORM_STD, OPTICAL, PER_SAMPLE_KEYS, SAR
from seamm.data import seasons as S

_STATS = ("data_mean", "data_std", "data_min", "data_max")
# Per sensor and band, the factor that maps the current values back to the dataset's raw units
# (set by a CPU NormalizeMeanStd: raw = value * scale + mean).
VALUE_SCALE = "value_scale"


def _plain(cfg):
    if isinstance(cfg, (DictConfig, ListConfig)):
        return OmegaConf.to_container(cfg, resolve=True)
    return cfg


def _lat(sample) -> float | None:
    lat = sample.get("metadata", {}).get("lat_deg")
    return None if lat is None else float(lat)


def is_sar(sensor: str) -> bool:
    """SAR-like sensor keys ("sar", "sar_desc", ...)."""
    return sensor == SAR or sensor.startswith(SAR)


def dated_sensors(sample: dict) -> list[str]:
    """Sensors with a metadata entry; static sensors (e.g. a DEM) have none and pass through season ops."""
    meta = sample.get("metadata", {})
    return [s for s in sample["image"] if isinstance(meta.get(s), dict)]


def ensure_doy(sample: dict) -> dict:
    """Add metadata[sensor]['doy'] from 'epoch_days' where a dataset left it out."""
    for s in dated_sensors(sample):
        m = sample["metadata"][s]
        if "doy" not in m and "epoch_days" in m:
            m["doy"] = S.doy_from_epoch_days(torch.as_tensor(m["epoch_days"], dtype=torch.long))
    return sample


def drop_sensor(sample: dict, sensor: str) -> dict:
    sample["image"].pop(sensor, None)
    if isinstance(sample.get("metadata"), dict):
        sample["metadata"].pop(sensor, None)
    return sample


def select_frames(sample: dict, sensor: str, idx) -> dict:
    """Keep frames `idx` of `sensor` and slice every per-frame metadata tensor of that sensor alike."""
    x = sample["image"][sensor]
    T = x.shape[1]
    idx = torch.as_tensor(idx, dtype=torch.long).reshape(-1)
    sample["image"][sensor] = x.index_select(1, idx)
    m = sample.get("metadata", {}).get(sensor)
    if isinstance(m, dict):
        for k, v in list(m.items()):
            if k not in PER_SAMPLE_KEYS and isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == T:
                m[k] = v.index_select(0, idx)
    return sample


def build_meta(dataset_cfg: dict, encoder_cfg: dict | None = None, split: str = "train",
               seasons_cfg: dict | None = None) -> dict:
    """Initial meta: dataset bands and statistics, encoder bands and input size, split, seasons."""
    dataset_cfg = _plain(dataset_cfg) or {}
    encoder_cfg = _plain(encoder_cfg) or {}
    bands = dataset_cfg.get("bands") or {}
    sensors = dataset_cfg.get("sensors") or list(bands)
    data_bands = {s: list(bands[s]) for s in sensors if s in bands}
    meta = {
        "split": split,
        "train": split == "train",
        "dataset_img_size": dataset_cfg.get("img_size"),
        "data_img_size": dataset_cfg.get("img_size"),
        "encoder_input_size": encoder_cfg.get("input_size", dataset_cfg.get("img_size")),
        "data_bands": data_bands,
        "encoder_bands": {s: list(b) for s, b in (encoder_cfg.get("input_bands") or data_bands).items()},
        "ignore_index": dataset_cfg.get("ignore_index", -1),
        "seasons": dict(_plain(seasons_cfg) or {}),
    }
    for key in _STATS:
        stats = dataset_cfg.get(key) or {}
        meta[key] = {s: [float(v) for v in stats[s]] for s in data_bands if s in stats}
        for s, v in meta[key].items():
            if len(v) != len(data_bands[s]):
                raise ValueError(f"{key}[{s}] has {len(v)} values for {len(data_bands[s])} bands")
    return meta


class Op:
    """A preprocessing op. `setup(meta) -> meta` runs once (from the Preprocessor), `__call__` per sample."""

    def setup(self, meta: dict) -> dict:
        return meta

    def __call__(self, sample: dict) -> dict:
        raise NotImplementedError


def _build_op(cfg):
    if isinstance(cfg, (dict, DictConfig)):
        if "_target_" not in cfg:
            raise ValueError(f"preprocessing op config without _target_: {cfg}")
        return instantiate(cfg, _convert_="all")
    if callable(cfg):
        return cfg
    raise TypeError(f"cannot build a preprocessing op from {type(cfg)}")


class Preprocessor:
    """Chain of ops applied to one sample: `ops`, then `extra_ops` (a `temporal/` list), then `post_ops`.

    Fills metadata[sensor]['doy'] from 'epoch_days' first when a dataset left it out.
    """

    def __init__(self, ops=None, dataset_cfg=None, encoder_cfg=None, split: str = "train",
                 seasons_cfg=None, extra_ops=None, post_ops=None):
        self.meta_in = build_meta(dataset_cfg or {}, encoder_cfg, split, seasons_cfg)
        meta = copy.deepcopy(self.meta_in)
        self.ops = []
        for cfg in list(ops or []) + list(extra_ops or []) + list(post_ops or []):
            op = _build_op(cfg)
            if hasattr(op, "setup"):
                meta = op.setup(meta)
            self.ops.append(op)
        self.meta = meta

    @staticmethod
    def check(sample: dict) -> None:
        image = sample.get("image")
        if not isinstance(image, dict) or not image:
            raise ValueError("sample['image'] must be a non-empty dict of sensors")
        for s, x in image.items():
            if not isinstance(x, torch.Tensor) or x.dim() != 4:
                raise ValueError(f"image[{s!r}] must be a [C, T, H, W] tensor, got {getattr(x, 'shape', type(x))}")

    def __call__(self, sample: dict) -> dict:
        self.check(sample)
        ensure_doy(sample)
        for op in self.ops:
            sample = op(sample)
        return sample

    def __repr__(self) -> str:
        return f"Preprocessor(split={self.meta_in['split']}, ops={[type(o).__name__ for o in self.ops]})"


def _restrict_meta(meta: dict, layout: dict[str, list[int]], fill_value: float | None = None) -> dict:
    """Re-index bands and statistics: layout[sensor][j] = source band index, or -1 for a padded band."""
    for key in ("data_bands",) + _STATS:
        for s in list(meta.get(key, {})):
            if s not in layout:
                meta[key].pop(s)
    for s, idx in layout.items():
        src = meta["data_bands"][s]
        if fill_value is None:
            meta["data_bands"][s] = [src[i] for i in idx]
        else:
            meta["data_bands"][s] = list(meta["encoder_bands"][s])
        pad = {"data_mean": fill_value, "data_std": 1.0, "data_min": fill_value,
               "data_max": None if fill_value is None else fill_value + 1.0}
        for key in _STATS:
            if s in meta.get(key, {}):
                v = meta[key][s]
                meta[key][s] = [v[i] if i >= 0 else pad[key] for i in idx]
    return meta


class BandFilter(Op):
    """Keep the encoder's bands that exist in the data, in encoder order; drop sensors the encoder lacks."""

    def setup(self, meta):
        enc, data = meta["encoder_bands"], meta["data_bands"]
        layout = {s: [data[s].index(b) for b in enc[s] if b in data[s]] for s in data if s in enc}
        self.layout = {s: i for s, i in layout.items() if i}
        if not self.layout:
            raise ValueError(f"no encoder band in the data: encoder {enc}, data {data}")
        self.index = {s: torch.tensor(i, dtype=torch.long) for s, i in self.layout.items()}
        return _restrict_meta(meta, self.layout)

    def __call__(self, sample):
        for s in list(sample["image"]):
            if s not in self.index:
                drop_sensor(sample, s)
            else:
                sample["image"][s] = sample["image"][s].index_select(0, self.index[s])
                m = sample.get("metadata", {}).get(s)
                if isinstance(m, dict):
                    for k in (NORM_MEAN, NORM_STD):
                        if k in m:
                            m[k] = m[k].index_select(0, self.index[s])
        return sample


class BandPadding(Op):
    """Output exactly the encoder's bands; missing bands are `fill_value`, with mean = fill_value and
    std = 1 so a later NormalizeMeanStd maps them to 0. metadata[sensor]["band_mask"] (BoolTensor[C],
    True = band present) tells the model an absent band from a zero one."""

    def __init__(self, fill_value: float = 0.0):
        self.fill_value = float(fill_value)

    def setup(self, meta):
        enc, data = meta["encoder_bands"], meta["data_bands"]
        self.layout = {s: [data[s].index(b) if b in data[s] else -1 for b in enc[s]] for s in enc if s in data}
        if not any(i >= 0 for idx in self.layout.values() for i in idx):
            raise ValueError(f"no encoder band in the data: encoder {enc}, data {data}")
        return _restrict_meta(meta, self.layout, fill_value=self.fill_value)

    def __call__(self, sample):
        for s in list(sample["image"]):
            if s not in self.layout:
                drop_sensor(sample, s)
                continue
            x, idx = sample["image"][s], torch.tensor(self.layout[s])
            if not x.is_floating_point() and self.fill_value != int(self.fill_value):
                x = x.float()
            out = x.new_full((len(idx),) + tuple(x.shape[1:]), self.fill_value)
            have = idx >= 0
            out[have] = x.index_select(0, idx[have])
            sample["image"][s] = out
            m = sample.get("metadata", {}).get(s)
            if isinstance(m, dict):
                m[BAND_MASK] = have.clone()
                # deferred statistics: padded bands get mean 0 / std 1, so they stay at fill_value
                for k, pad in ((NORM_MEAN, 0.0), (NORM_STD, 1.0)):
                    if k in m:
                        new = m[k].new_full((len(idx),), pad)
                        new[have] = m[k].index_select(0, idx[have])
                        m[k] = new
        return sample


class NormalizeMeanStd(Op):
    """(x - mean) / std per sensor and band, from the dataset statistics (or explicit ones).

    on_device=True defers the arithmetic: pixels keep their dtype and the statistics go to
    metadata[sensor]["norm_mean" / "norm_std"] (float32 [C]); `to_model_input` applies them on the device.
    A sensor without a metadata entry is normalised on the CPU. `meta` keeps the raw-data statistics."""

    def __init__(self, mean: dict | None = None, std: dict | None = None, on_device: bool = False):
        self._mean, self._std = mean, std
        self.on_device = bool(on_device)

    def _tensors(self, mean: dict, std: dict, bands: dict | None):
        self.mean, self.std = {}, {}
        for s in mean:
            if s not in std:
                raise ValueError(f"mean given for {s!r} but no std")
            m, sd = torch.tensor(mean[s], dtype=torch.float32), torch.tensor(std[s], dtype=torch.float32)
            if bands is not None and s in bands and len(m) != len(bands[s]):
                raise ValueError(f"{len(m)} means for {len(bands[s])} bands of {s!r}")
            self.mean[s], self.std[s] = m.view(-1, 1, 1, 1), sd.view(-1, 1, 1, 1)

    def setup(self, meta):
        mean = self._mean if self._mean is not None else meta["data_mean"]
        std = self._std if self._std is not None else meta["data_std"]
        self._tensors(mean, std, meta.get("data_bands"))
        if self.on_device:
            return meta
        for s in list(self.mean):
            m, sd = self.mean[s].flatten().tolist(), self.std[s].flatten().tolist()
            for key in ("data_min", "data_max"):
                if s in meta.get(key, {}):
                    meta[key][s] = [(v - a) / b for v, a, b in zip(meta[key][s], m, sd)]
            meta.setdefault("data_mean", {})[s] = [0.0] * len(m)
            meta.setdefault("data_std", {})[s] = [1.0] * len(m)
            prev = meta.get(VALUE_SCALE, {}).get(s) or [1.0] * len(sd)
            meta.setdefault(VALUE_SCALE, {})[s] = [a * b for a, b in zip(prev, sd)]
        return meta

    def __call__(self, sample):
        if not hasattr(self, "mean"):
            self._tensors(self._mean or {}, self._std or {}, None)
        meta = sample.get("metadata", {})
        for s, x in sample["image"].items():
            if s not in self.mean and not isinstance(meta.get(s), dict):
                continue  # static layer without statistics (e.g. 'dem') is left as it is
            if s not in self.mean:
                raise KeyError(f"no normalisation statistics for sensor {s!r}")
            if self.on_device and isinstance(meta.get(s), dict):
                meta[s][NORM_MEAN] = self.mean[s].flatten().clone()
                meta[s][NORM_STD] = self.std[s].flatten().clone()
                continue
            sample["image"][s] = (x.float() - self.mean[s]) / self.std[s]
        return sample


def _size2(size) -> tuple[int, int]:
    if isinstance(size, int):
        return size, size
    size = list(size)
    return (int(size[0]), int(size[0])) if len(size) == 1 else (int(size[0]), int(size[1]))


def _spatial_size(sample: dict, with_target: bool) -> tuple[int, int]:
    sizes = {tuple(x.shape[-2:]) for x in sample["image"].values()}
    target = sample.get("target")
    if with_target and isinstance(target, torch.Tensor) and target.dim() == 2:
        sizes.add(tuple(target.shape))
    if len(sizes) != 1:
        raise ValueError(f"sensors (and target) must share H, W to be cropped together, got {sizes}")
    return sizes.pop()


class _SpatialOp(Op):
    with_target = False

    def __init__(self, size=None):
        self._size = size
        self.size = None if size is None else _size2(size)
        self.pad_values: dict[str, torch.Tensor] = {}
        self.ignore_index = -1

    def setup(self, meta):
        self.size = _size2(self._size if self._size is not None else meta["encoder_input_size"])
        self.pad_values = {s: torch.tensor(v, dtype=torch.float32) for s, v in meta.get("data_mean", {}).items()}
        self.ignore_index = meta.get("ignore_index", -1)
        meta["data_img_size"] = self.size[0]
        return meta

    def _require_size(self):
        if self.size is None:
            raise ValueError(f"{type(self).__name__}: size unknown; pass size or build it through a Preprocessor")
        return self.size


class _Crop(_SpatialOp):
    random = False

    def __init__(self, size=None, pad_if_needed: bool = False):
        super().__init__(size)
        self.pad_if_needed = pad_if_needed

    def _pad(self, sample, H, W, th, tw):
        ph, pw = max(th - H, 0), max(tw - W, 0)
        top, left = ph // 2, pw // 2
        for s, x in sample["image"].items():
            C, T = x.shape[:2]
            v = self.pad_values.get(s, torch.zeros(C))
            v = (v.round() if not x.is_floating_point() else v).to(x.dtype)
            out = v.view(-1, 1, 1, 1).expand(C, T, H + ph, W + pw).clone()
            out[:, :, top:top + H, left:left + W] = x
            sample["image"][s] = out
        target = sample.get("target")
        if self.with_target and isinstance(target, torch.Tensor) and target.dim() == 2:
            out = target.new_full((H + ph, W + pw), self.ignore_index)
            out[top:top + H, left:left + W] = target
            sample["target"] = out
        return H + ph, W + pw

    def __call__(self, sample):
        th, tw = self._require_size()
        H, W = _spatial_size(sample, self.with_target)
        if H < th or W < tw:
            if not self.pad_if_needed:
                raise ValueError(f"crop {(th, tw)} larger than the image {(H, W)} (set pad_if_needed)")
            H, W = self._pad(sample, H, W, th, tw)
        if self.random:
            i = int(torch.randint(0, H - th + 1, (1,)))
            j = int(torch.randint(0, W - tw + 1, (1,)))
        else:
            i, j = (H - th) // 2, (W - tw) // 2
        for s, x in sample["image"].items():
            sample["image"][s] = x[..., i:i + th, j:j + tw].contiguous()
        target = sample.get("target")
        if self.with_target and isinstance(target, torch.Tensor) and target.dim() == 2:
            sample["target"] = target[i:i + th, j:j + tw].contiguous()
        return sample


class RandomCropNoTarget(_Crop):
    """One random window (default: the encoder input size) shared by all sensors and frames."""
    random = True


class CenterCropNoTarget(_Crop):
    random = False


class RandomCrop(_Crop):
    """Random window applied to the images and to a 2-D target (padding uses ignore_index)."""
    random, with_target = True, True


class CenterCrop(_Crop):
    random, with_target = False, True


class Resize(_SpatialOp):
    """Bilinear resize of every image; nearest for integer 2-D targets, bilinear for float ones."""
    with_target = True

    def __init__(self, size=None, resize_target: bool = True, antialias: bool = True):
        super().__init__(size)
        self.resize_target, self.antialias = resize_target, antialias

    def __call__(self, sample):
        h, w = self._require_size()
        for s, x in sample["image"].items():
            if tuple(x.shape[-2:]) == (h, w):
                continue
            C, T = x.shape[:2]
            y = F.interpolate(x.float().reshape(1, C * T, *x.shape[-2:]), size=(h, w), mode="bilinear",
                              align_corners=False, antialias=self.antialias)
            sample["image"][s] = y.reshape(C, T, h, w)
        target = sample.get("target")
        if self.resize_target and isinstance(target, torch.Tensor) and target.dim() == 2 \
                and tuple(target.shape) != (h, w):
            t = target[None, None].float()
            if target.is_floating_point():
                t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
                sample["target"] = t[0, 0].to(target.dtype)
            else:
                sample["target"] = F.interpolate(t, size=(h, w), mode="nearest-exact")[0, 0].round().to(target.dtype)
        return sample


class ResizeToEncoder(Resize):
    def __init__(self, resize_target: bool = True, antialias: bool = True):
        super().__init__(None, resize_target, antialias)


def _first(*values):
    return next(v for v in values if v is not None)


class _SeasonOp(Op):
    """Holds the season scheme: explicit arguments win, then meta['seasons'], then the defaults."""

    def __init__(self, scheme=None, hemisphere_aware=None, centers=None):
        self._season_args = dict(scheme=scheme, hemisphere_aware=hemisphere_aware, centers=centers)
        self._resolve({})

    def _resolve(self, seasons: dict):
        a = self._season_args
        self.scheme = _first(a["scheme"], seasons.get("scheme"), "meteorological")
        self.hemisphere_aware = bool(_first(a["hemisphere_aware"], seasons.get("hemisphere_aware"), True))
        self.centers = a["centers"] if a["centers"] is not None else seasons.get("centers")
        self.center_days = S.season_centers(self.scheme, self.centers)

    def setup(self, meta):
        self._resolve(meta.get("seasons") or {})
        meta["seasons"] = {"scheme": self.scheme, "hemisphere_aware": self.hemisphere_aware,
                           "centers": self.centers}
        return meta

    def _sample_lat(self, sample):
        lat = _lat(sample)
        if lat is None and self.hemisphere_aware:
            raise KeyError("metadata['lat_deg'] is required for hemisphere-aware seasons")
        return lat


class AssignSeasons(_SeasonOp):
    """Adds metadata[sensor]['slot'] (LongTensor[T]) from the acquisition dates.

    mode: "cyclic" (4 chronological frames, one-to-one), "nearest", or "fixed" (every frame gets
    `fixed_slot`; no dates needed). sar_mode: "anchor" (slot of the nearest optical frame within
    anchor_max_days, else nearest centre), "nearest" or "cyclic". cyclic_fallback: "error" or "nearest"
    when T != 4.
    """

    MODES = ("cyclic", "nearest")

    def __init__(self, mode: str = "cyclic", sar_mode: str = "anchor", anchor_max_days: float = 45.0,
                 max_center_distance_days: float | None = None, scheme: str | None = None,
                 hemisphere_aware: bool | None = None, centers=None, cyclic_fallback: str = "error",
                 fixed_slot: int = 0):
        if mode not in self.MODES + ("fixed",) or sar_mode not in self.MODES + ("anchor",):
            raise ValueError(f"bad mode {mode!r} / sar_mode {sar_mode!r}")
        if cyclic_fallback not in ("error", "nearest"):
            raise ValueError(f"bad cyclic_fallback {cyclic_fallback!r}")
        if not 0 <= int(fixed_slot) < N_SLOTS:
            raise ValueError(f"fixed_slot must be in [0, {N_SLOTS}), got {fixed_slot}")
        self.fixed_slot = int(fixed_slot)
        self.mode, self.sar_mode = mode, sar_mode
        self.anchor_max_days = float(anchor_max_days)
        self.max_center_distance_days = max_center_distance_days
        self.cyclic_fallback = cyclic_fallback
        super().__init__(scheme, hemisphere_aware, centers)

    def _assign(self, mode: str, days: np.ndarray) -> np.ndarray:
        if mode == "cyclic":
            if days.shape[-1] == N_SLOTS:
                return S.assign_cyclic(days, self.center_days)[0]
            if self.cyclic_fallback == "error":
                raise ValueError(f"cyclic season assignment needs {N_SLOTS} frames, got {days.shape[-1]} "
                                 "(use mode=nearest or cyclic_fallback=nearest)")
        return S.assign_nearest(days, self.center_days)[0]

    def __call__(self, sample):
        if self.mode == "fixed":
            meta = sample.setdefault("metadata", {})
            for s, x in sample["image"].items():
                if isinstance(meta.get(s), dict):
                    meta[s]["slot"] = torch.full((x.shape[1],), self.fixed_slot, dtype=torch.long)
            return sample
        ensure_doy(sample)
        meta = sample["metadata"]
        lat = self._sample_lat(sample)
        raw = {}
        for s in sorted(dated_sensors(sample), key=is_sar):  # SAR last, to anchor on optical
            m = meta[s]
            if "epoch_days" not in m:
                raise KeyError(f"metadata[{s!r}]['epoch_days'] is required to assign seasons")
            t = S._np(m["epoch_days"]).astype(np.int64).reshape(-1)
            days = S.season_days(t, lat, self.hemisphere_aware)
            if is_sar(s) and self.sar_mode == "anchor" and OPTICAL in raw:
                slot = S.assign_anchor(t, meta[OPTICAL]["epoch_days"], raw[OPTICAL], self.anchor_max_days)
                miss = slot < 0
                if miss.any():
                    slot[miss] = S.assign_nearest(days[miss], self.center_days)[0]
            else:
                slot = self._assign(self.sar_mode if is_sar(s) and self.sar_mode != "anchor" else self.mode, days)
            raw[s] = slot
            if self.max_center_distance_days is not None:
                dist = S.slot_center_distance(days, slot, self.center_days)
                slot = np.where(dist > self.max_center_distance_days, -1, slot)
            m["slot"] = torch.as_tensor(slot, dtype=torch.long)
        return sample


def _medoid(x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Per-pixel medoid over dim 1 of x [C, T, H, W] (Flood 2013): the observation with least summed
    Euclidean distance (in the units given by `scale`) to the others, so every composite pixel is one
    real acquisition."""
    C, T, H, W = x.shape
    z = x.float() if scale is None else x.float() * scale.view(C, 1, 1, 1)
    z = z.permute(2, 3, 1, 0).reshape(H * W, T, C)
    best = torch.cdist(z, z).sum(-1).argmin(-1)  # [H*W]
    pix = x.permute(2, 3, 1, 0).reshape(H * W, T, C)[torch.arange(H * W), best]
    return pix.reshape(H, W, C).permute(2, 0, 1).contiguous()


def _geomedian(x: torch.Tensor, scale: torch.Tensor | None = None, eps: float = 1e-4,
               maxiters: int = 1000) -> torch.Tensor:
    """Per-pixel geometric median over dim 1 of x [C, T, H, W] (Roberts, Mueller & McIntyre 2017, IEEE
    TGRS 55(11)): the m minimising sum_t ||x_t - m|| over the bands, by the modified Weiszfeld iteration
    of hdstats `nangeomedian`, from the mean until the update is below `eps` or `maxiters`. Distances and
    `eps` are in the units given by `scale`."""
    C, T, H, W = x.shape
    s = torch.ones(C) if scale is None else scale.float()
    X = (x.double() * s.double().view(C, 1, 1, 1)).permute(2, 3, 1, 0).reshape(H * W, T, C)
    y = X.mean(1)
    active = torch.ones(H * W, dtype=torch.bool)
    for _ in range(int(maxiters)):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        Xa, ya = X[idx], y[idx]
        D = (Xa - ya[:, None]).norm(dim=-1)                       # [n, T]
        zero = D == 0
        Dinv = torch.where(zero, torch.zeros_like(D), 1.0 / D.clamp_min(1e-300))
        Dinvs = Dinv.sum(1, keepdim=True)
        Tm = (Dinv[..., None] * Xa).sum(1) / Dinvs.clamp_min(1e-300)  # Weiszfeld step
        nz = zero.sum(1, keepdim=True).to(X.dtype)                 # observations equal to the estimate
        r = ((Tm - ya) * Dinvs).norm(dim=-1, keepdim=True)
        rinv = torch.where(r > 0, nz / r.clamp_min(1e-300), torch.zeros_like(r))
        y1 = torch.where(nz == 0, Tm, (1 - rinv).clamp_min(0) * Tm + rinv.clamp_max(1) * ya)
        y1 = torch.where(nz == T, ya, y1)                          # every observation equal: done
        moved = (ya - y1).norm(dim=-1)
        y[idx] = y1
        active[idx[moved < eps]] = False
    out = (y / s.double().view(1, C)).to(torch.float32)
    return out.reshape(H, W, C).permute(2, 0, 1).contiguous()


def _median(x: torch.Tensor) -> torch.Tensor:
    """Median over dim 1, averaging the two middle values for an even count."""
    v = x.sort(dim=1).values
    n = v.shape[1]
    return 0.5 * (v[:, (n - 1) // 2] + v[:, n // 2])


class SeasonalComposite(_SeasonOp):
    """One frame per slot for every sensor: T becomes 4 in slot order, slot = [0, 1, 2, 3] or -1 for
    an empty slot (zero frame, doy = slot centre, epoch_days = 0, cloud_frac = 0).

    reducers: per sensor, one of median (per-band), geomedian (Roberts et al. 2017), medoid (Flood 2013),
    mean, least_cloudy (needs cloud_frac), first. geomedian and medoid measure distances in raw units
    times `unit_scale[sensor]` (e.g. 1e-4 for S2 reflectance), also after a CPU NormalizeMeanStd. The doy
    of a composite is the circular mean of its frames, epoch_days the rounded mean date.
    """

    REDUCERS = ("median", "geomedian", "medoid", "mean", "least_cloudy", "first")

    def __init__(self, reducers: dict | None = None, default_reducer: str = "mean", scheme=None,
                 hemisphere_aware=None, centers=None, unit_scale: dict | None = None,
                 geomedian_eps: float = 1e-4, geomedian_maxiters: int = 1000):
        self.reducers = {OPTICAL: "median", SAR: "mean", **(reducers or {})}
        self.default_reducer = default_reducer
        for r in list(self.reducers.values()) + [default_reducer]:
            if r not in self.REDUCERS:
                raise ValueError(f"unknown reducer {r!r}")
        super().__init__(scheme, hemisphere_aware, centers)
        self.unit_scale = {k: float(v) for k, v in (unit_scale or {}).items()}
        self.geomedian_eps, self.geomedian_maxiters = float(geomedian_eps), int(geomedian_maxiters)
        self.value_scale = {}

    def setup(self, meta):
        meta = super().setup(meta) if hasattr(super(), "setup") else meta
        self.value_scale = {s: torch.tensor(v, dtype=torch.float32) for s, v in (meta.get(VALUE_SCALE) or {}).items()}
        return meta

    def _distance_scale(self, sensor: str, C: int) -> torch.Tensor | None:
        vs, us = self.value_scale.get(sensor), self.unit_scale.get(sensor)
        if vs is None and us is None:
            return None
        return (vs if vs is not None else torch.ones(C)) * (us if us is not None else 1.0)

    def _reduce(self, x: torch.Tensor, reducer: str, cloud: torch.Tensor | None, sensor: str = "") -> torch.Tensor:
        if x.shape[1] == 1 or reducer == "first":
            return x[:, 0]
        if reducer == "least_cloudy":
            return x[:, int(cloud.argmin())] if cloud is not None else x[:, 0]
        if reducer in ("medoid", "geomedian"):
            scale = self._distance_scale(sensor, x.shape[0])
            if reducer == "medoid":
                return _medoid(x, scale)
            y = _geomedian(x, scale, self.geomedian_eps, self.geomedian_maxiters)
            return y.to(x.dtype) if x.is_floating_point() else y.round().to(x.dtype)
        if x.dtype == torch.float32:
            return _median(x) if reducer == "median" else x.mean(1)
        # int16 / float16 input: reduce in float32, return the input dtype (rounded for integers)
        y = _median(x.float()) if reducer == "median" else x.float().mean(1)
        return (y if x.is_floating_point() else y.round()).to(x.dtype)

    def __call__(self, sample):
        lat = self._sample_lat(sample)
        center_doy = S.slot_center_doy(np.arange(N_SLOTS), lat, self.scheme, self.hemisphere_aware, self.centers)
        for s in dated_sensors(sample):
            x, m = sample["image"][s], sample["metadata"][s]
            if "slot" not in m:
                raise KeyError(f"SeasonalComposite needs metadata[{s!r}]['slot']: run AssignSeasons first")
            T, slot = x.shape[1], m["slot"]
            reducer = self.reducers.get(s, self.reducers[SAR] if is_sar(s) else self.default_reducer)
            epoch = m.get("epoch_days")
            doy = m.get("doy", S.doy_from_epoch_days(epoch) if epoch is not None else None)
            cloud = m.get("cloud_frac")
            extra = {k: v for k, v in m.items() if isinstance(v, torch.Tensor) and v.dim() >= 1
                     and v.shape[0] == T
                     and k not in ("slot", "doy", "epoch_days", "cloud_frac") + PER_SAMPLE_KEYS}
            frames, new = [], {"slot": [], "doy": [], "epoch_days": [], "cloud_frac": [], **{k: [] for k in extra}}
            for k in range(N_SLOTS):
                idx = (slot == k).nonzero().flatten()
                if idx.numel() == 0:
                    if NORM_MEAN in m:  # deferred normalisation: the empty frame must normalise to 0
                        fill = m[NORM_MEAN].to(x.device).view(-1, 1, 1)
                        fill = (fill if x.is_floating_point() else fill.round()).to(x.dtype)
                        frames.append(fill.expand((x.shape[0],) + tuple(x.shape[2:])).clone())
                    else:
                        frames.append(x.new_zeros((x.shape[0],) + tuple(x.shape[2:])))
                    new["slot"].append(-1)
                    new["doy"].append(float(center_doy[k]))
                    new["epoch_days"].append(0)
                    new["cloud_frac"].append(0.0)
                    for key, v in extra.items():
                        new[key].append(torch.zeros_like(v[0]))
                    continue
                c = cloud[idx] if cloud is not None else None
                frames.append(self._reduce(x[:, idx], reducer, c, s))
                new["slot"].append(k)
                new["doy"].append(float(S.circular_mean_doy(doy[idx])) if doy is not None else float(center_doy[k]))
                new["epoch_days"].append(int(round(float(epoch[idx].double().mean()))) if epoch is not None else 0)
                new["cloud_frac"].append(float(c.float().mean()) if c is not None else 0.0)
                for key, v in extra.items():
                    new[key].append(v[idx].float().mean(0).to(v.dtype) if v.is_floating_point() else v[idx[0]])
            sample["image"][s] = torch.stack(frames, 1)
            m["slot"] = torch.tensor(new["slot"], dtype=torch.long)
            m["doy"] = torch.tensor(new["doy"], dtype=torch.float32)
            if epoch is not None:
                m["epoch_days"] = torch.tensor(new["epoch_days"], dtype=torch.long)
            if cloud is not None:
                m["cloud_frac"] = torch.tensor(new["cloud_frac"], dtype=torch.float32)
            for key in extra:
                m[key] = torch.stack(new[key])
        return sample


def _evenly(n: int, k: int, endpoints: bool) -> torch.Tensor:
    """k sorted positions out of n (k < n): linspace with both ends (middle for k = 1) if `endpoints`,
    else the centres of k equal bins."""
    if endpoints and k > 1:
        pos = torch.floor(torch.linspace(0, n - 1, k, dtype=torch.float64) + 0.5)
    else:
        pos = torch.floor((torch.arange(k, dtype=torch.float64) + 0.5) * n / k)
    return pos.long()


def _choose(n: int, k: int, mode: str, endpoints: bool) -> torch.Tensor:
    if k >= n:
        return torch.arange(n)
    if mode == "random":
        return torch.randperm(n)[:k].sort().values
    if mode == "evenly":
        return _evenly(n, k, endpoints)
    if mode == "first":
        return torch.arange(k)
    if mode == "last":
        return torch.arange(n - k, n)
    raise ValueError(f"unknown frame selection mode {mode!r}")


class FrameSelect(Op):
    """Keep at most `max_per_slot` frames per slot (needs AssignSeasons), in chronological order.

    train / eval: random | evenly (centres of equal bins) | first | last, chosen by the Preprocessor's
    split. Frames with slot -1 are dropped unless drop_unassigned=False.
    """

    def __init__(self, max_per_slot: int = 1, train: str = "random", eval: str = "evenly",
                 drop_unassigned: bool = True):
        self.max_per_slot = int(max_per_slot)
        self.train_mode, self.eval_mode = train, eval
        self.mode = eval
        self.drop_unassigned = drop_unassigned

    def setup(self, meta):
        self.mode = self.train_mode if meta.get("train", meta.get("split") == "train") else self.eval_mode
        return meta

    def __call__(self, sample):
        for s in dated_sensors(sample):
            m = sample["metadata"][s]
            if "slot" not in m:
                raise KeyError(f"FrameSelect needs metadata[{s!r}]['slot']: run AssignSeasons first")
            slot = m["slot"]
            keep = []
            for k in range(N_SLOTS):
                idx = (slot == k).nonzero().flatten()
                keep.append(idx[_choose(idx.numel(), self.max_per_slot, self.mode, endpoints=False)])
            if not self.drop_unassigned:
                keep.append((slot < 0).nonzero().flatten())
            select_frames(sample, s, torch.cat(keep).sort().values)
        return sample


class SeasonCoveringSelect(Op):
    """Keep `n` frames of `sensor` (needs AssignSeasons) with every season of the series at least once: the
    middle frame (in time) of each season present, then the remaining frames evenly spaced (first and last
    included) over the rest of the series. Deterministic in every split; shorter series are left as they are."""

    def __init__(self, n: int = 6, sensor: str = OPTICAL):
        self.n, self.sensor = int(n), sensor

    def __call__(self, sample):
        m = sample.get("metadata", {}).get(self.sensor)
        if self.sensor not in sample["image"] or not isinstance(m, dict):
            return sample
        if "slot" not in m:
            raise KeyError(f"SeasonCoveringSelect needs metadata[{self.sensor!r}]['slot']: run AssignSeasons first")
        slot = m["slot"]
        if slot.numel() <= self.n:
            return sample
        chosen = []
        for k in range(N_SLOTS):
            idx = (slot == k).nonzero().flatten()
            if idx.numel():
                chosen.append(int(idx[(idx.numel() - 1) // 2]))
        chosen = chosen[:self.n]
        rest = [t for t in range(slot.numel()) if t not in chosen]
        r = self.n - len(chosen)
        if r == 1:
            chosen.append(rest[(len(rest) - 1) // 2])
        elif r > 1:
            chosen += [rest[int(p)] for p in np.round(np.linspace(0, len(rest) - 1, r))]
        select_frames(sample, self.sensor, torch.tensor(sorted(chosen)))
        return sample


class TemporalSubsample(Op):
    """Keep `n` frames per sensor (PANGAEA-style); shorter series are left as they are.
    mode: evenly (first and last included; the middle one for n = 1) | random | first | last |
    chunk_median (MAESTRO's rule: the series, minus a leading offset and the remainder, is cut into `n`
    contiguous chunks of T // n frames and each chunk keeps the frame closest, in mean absolute difference,
    to its pixel-wise median frame; the offset is random in [0, T % n] for train and centred otherwise)."""

    MODES = ("evenly", "random", "first", "last", "chunk_median")

    def __init__(self, n: int, mode: str = "evenly", sensors: list[str] | None = None):
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.n, self.mode, self.sensors = int(n), mode, sensors
        self.train = False

    def setup(self, meta):
        self.train = bool(meta.get("train", meta.get("split") == "train"))
        return meta

    def _chunk_median(self, x: torch.Tensor, T: int) -> torch.Tensor:
        """x [C, T, H, W] -> indices [n] of the chunk medoids."""
        k, rem = T // self.n, T % self.n
        offset = int(torch.randint(0, rem + 1, ())) if self.train else rem // 2
        x = x[:, offset:offset + self.n * k].float()
        keep = []
        for i in range(self.n):
            chunk = x[:, i * k:(i + 1) * k]
            med = torch.nanquantile(chunk, 0.5, dim=1, keepdim=True)
            diff = torch.nan_to_num((chunk - med).abs().nanmean(dim=(0, 2, 3)), nan=float("inf"))
            keep.append(offset + i * k + int(diff.argmin()))
        return torch.tensor(keep, dtype=torch.long)

    def __call__(self, sample):
        for s in list(sample["image"]):
            if self.sensors is not None and s not in self.sensors:
                continue
            T = sample["image"][s].shape[1]
            if T > self.n:
                if self.mode == "chunk_median":
                    idx = self._chunk_median(sample["image"][s], T)
                else:
                    idx = _choose(T, self.n, self.mode, endpoints=True)
                select_frames(sample, s, idx)
        return sample


class PairNearestDates(Op):
    """Give every frame of `anchor` the nearest-in-time frame of each other dated sensor, so all
    sensors share the anchor's T and dates can be encoded jointly (a frame may be used twice)."""

    def __init__(self, anchor: str = "optical"):
        self.anchor = anchor

    def __call__(self, sample):
        meta = sample.get("metadata", {})
        if self.anchor not in sample["image"]:
            return sample
        days = meta[self.anchor]["epoch_days"].long()
        for s in list(sample["image"]):
            m = meta.get(s)
            if s == self.anchor or not isinstance(m, dict) or "epoch_days" not in m or m["epoch_days"].numel() == 0:
                continue
            gap = (days[:, None] - m["epoch_days"].long()[None, :]).abs()
            select_frames(sample, s, gap.argmin(1))
        return sample


__all__ = [
    "Preprocessor", "Op", "build_meta", "select_frames", "drop_sensor", "BandFilter", "BandPadding",
    "SeasonCoveringSelect",
    "NormalizeMeanStd", "RandomCropNoTarget", "CenterCropNoTarget", "RandomCrop", "CenterCrop", "Resize",
    "ResizeToEncoder", "AssignSeasons", "SeasonalComposite", "FrameSelect", "TemporalSubsample",
    "PairNearestDates",
]
