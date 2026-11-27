"""Deterministic synthetic SITS dataset following the sample contract (docs/ARCHITECTURE.md, 1.1).

Every pixel has a seasonal amplitude `a(x, y)`: one band per sensor (`signal_band`) follows
`mean + std * a * cos(2 pi (d - d_summer) / 365.25)` with `d` the hemisphere-shifted day of year, so
summer minus winter of that band is about `2 * std * a`. Targets are thresholds of `a`, so a model
that compares seasons can learn them. Sample `i` depends only on (seed, split, i).
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import Dataset

from seamm.constants import DAYS_PER_YEAR, OPTICAL, SAR, SSL4EO_BANDS, SSL4EO_MEAN, SSL4EO_STD
from seamm.data import seasons as S

TASKS = ("pretrain", "segmentation", "classification", "multilabel")
_SPLIT_ID = {"train": 0, "val": 1, "test": 2}
_EPOCH_2020 = 18262  # 2020-01-01


class SyntheticSITS(Dataset):
    def __init__(self, split: str = "train", length: int | dict = 64, sensors=(OPTICAL, SAR),
                 bands: dict | None = None, data_mean: dict | None = None, data_std: dict | None = None,
                 frames: int | list | dict = 4, img_size: int = 32, task: str = "pretrain",
                 num_classes: int = 2, seed: int = 0, lat_range: tuple = (0.0, 70.0),
                 random_hemisphere: bool = True, span_days: int = 365, signal_band: dict | None = None,
                 signal_strength: float = 1.5, noise: float = 0.3, cloud_frac: bool = True,
                 ignore_index: int = -1, dataset_name: str = "synthetic", classes: list | None = None,
                 reference_date: str | None = None):
        self.reference_date = reference_date
        length, sensors, bands, data_mean, data_std, frames, lat_range, signal_band, classes = (
            OmegaConf.to_container(v, resolve=True) if isinstance(v, (DictConfig, ListConfig)) else v
            for v in (length, sensors, bands, data_mean, data_std, frames, lat_range, signal_band, classes))
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        self.split, self.task, self.seed = split, task, int(seed)
        self.length = int(length[split] if isinstance(length, dict) else length)
        self.sensors = list(sensors)
        bands = bands or SSL4EO_BANDS
        self.bands = {s: list(bands[s]) for s in self.sensors}
        self.mean = {s: np.asarray((data_mean or SSL4EO_MEAN)[s], dtype=np.float32) for s in self.sensors}
        self.std = {s: np.asarray((data_std or SSL4EO_STD)[s], dtype=np.float32) for s in self.sensors}
        for s in self.sensors:
            if not (len(self.bands[s]) == len(self.mean[s]) == len(self.std[s])):
                raise ValueError(f"bands, data_mean and data_std of {s!r} differ in length")
        self.frames = {s: (frames[s] if isinstance(frames, dict) else frames) for s in self.sensors}
        default_signal = {OPTICAL: "B8", SAR: "VV"}
        signal_band = signal_band or {}
        self.signal_idx = {}
        for s in self.sensors:
            name = signal_band.get(s, default_signal.get(s, self.bands[s][0]))
            self.signal_idx[s] = self.bands[s].index(name) if name in self.bands[s] else 0
        self.img_size, self.num_classes = int(img_size), int(num_classes)
        self.lat_range, self.random_hemisphere = tuple(lat_range), random_hemisphere
        self.span_days, self.signal_strength, self.noise = int(span_days), float(signal_strength), float(noise)
        self.cloud_frac, self.ignore_index = cloud_frac, ignore_index
        self.dataset_name, self.classes = dataset_name, classes
        k = max(self.num_classes, 2)
        self._thresholds = np.array([NormalDist().inv_cdf(i / k) for i in range(1, k)])
        self._summer = S.season_centers("meteorological")[0]
        self.transform = None

    def set_transform(self, fn) -> None:
        self.transform = fn

    def __len__(self) -> int:
        return self.length

    def _n_frames(self, rng, spec) -> int:
        if isinstance(spec, (list, tuple)):
            return int(rng.integers(int(spec[0]), int(spec[1]) + 1))
        return int(spec)

    def _smooth_field(self, rng, cells: int = 4) -> torch.Tensor:
        z = torch.from_numpy(rng.standard_normal((1, 1, cells, cells)).astype(np.float32))
        f = F.interpolate(z, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)[0, 0]
        return (f - f.mean()) / f.std().clamp_min(1e-6)

    def __getitem__(self, idx: int) -> dict:
        if not 0 <= idx < self.length:
            raise IndexError(idx)
        rng = np.random.default_rng([self.seed, _SPLIT_ID.get(self.split, 3), int(idx)])
        lat = float(rng.uniform(*self.lat_range))
        if self.random_hemisphere and rng.random() < 0.5:
            lat = -lat
        lon = float(rng.uniform(-180.0, 180.0))
        start = _EPOCH_2020 + int(rng.integers(0, 366))

        a0 = float(rng.standard_normal())
        field = self._smooth_field(rng)
        amp = (a0 + field) / np.sqrt(2.0)  # ~N(0, 1) per pixel
        label_amp = None
        if self.task == "multilabel":
            label_amp = rng.standard_normal(self.num_classes).astype(np.float32)

        sample = {"image": {}, "metadata": {"lat_deg": torch.tensor(lat, dtype=torch.float32),
                                           "lon_deg": torch.tensor(lon, dtype=torch.float32)}}
        opt_days = None
        for s in self.sensors:
            T = self._n_frames(rng, self.frames[s])
            if s == SAR and opt_days is not None and len(opt_days) == T:
                days = np.sort(opt_days + rng.integers(-12, 13, size=T))
            else:
                # one date per equal bin of the span, so the frames are spread like SSL4EO's
                days = start + ((np.arange(T) + rng.uniform(0.1, 0.9, size=T)) * self.span_days / T).astype(np.int64)
            if s == OPTICAL:
                opt_days = days
            epoch_days = torch.as_tensor(days, dtype=torch.long)
            phase = np.cos(2 * np.pi * (S.season_days(days, lat) - self._summer) / DAYS_PER_YEAR).astype(np.float32)
            C, H = len(self.bands[s]), self.img_size
            x = torch.from_numpy(rng.standard_normal((C, T, H, H)).astype(np.float32)) * self.noise
            x += torch.from_numpy(rng.standard_normal((C, 1, 1, 1)).astype(np.float32)) * 0.3
            strength = self.signal_strength * (1.0 if s == OPTICAL else 0.5)
            x[self.signal_idx[s]] += strength * amp[None] * torch.from_numpy(phase)[:, None, None]
            if label_amp is not None:
                for k, a in enumerate(label_amp):
                    x[k % C] += 0.5 * strength * float(a) * torch.from_numpy(phase)[:, None, None]
            m, sd = torch.from_numpy(self.mean[s]), torch.from_numpy(self.std[s])
            sample["image"][s] = x * sd.view(-1, 1, 1, 1) + m.view(-1, 1, 1, 1)
            meta = {"epoch_days": epoch_days, "doy": S.doy_from_epoch_days(epoch_days)}
            if self.cloud_frac and s == OPTICAL:
                meta["cloud_frac"] = torch.from_numpy(rng.uniform(0.0, 0.3, size=T).astype(np.float32))
            sample["metadata"][s] = meta

        if self.task == "segmentation":
            sample["target"] = torch.from_numpy(np.digitize(amp.numpy(), self._thresholds)).long()
        elif self.task == "classification":
            sample["target"] = torch.tensor(int(np.digitize(a0, self._thresholds)), dtype=torch.long)
        elif self.task == "multilabel":
            sample["target"] = torch.from_numpy((label_amp > 0).astype(np.float32))
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
