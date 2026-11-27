"""Batched two-view augmentation for season-slot inputs (docs/ARCHITECTURE.md, 3.1).

Geometry (RandomResizedCrop, flips, rot90) is drawn per sample and shared by every frame and
sensor of that sample within a view, so seasons and sensors stay co-registered. Photometric noise
is drawn per frame. The geometry of each view is returned so a dense term can match locations:
boxes are normalised xyxy on the input image; flips and the rotation are applied after the crop,
in the order hflip, vflip, rot90 (counter-clockwise, `torch.rot90` on dims (-2, -1)).
"""

import math

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchvision.ops import roi_align

from seamm.constants import BAND_MASK, N_SLOTS, OPTICAL, SAR, SENSORS
from seamm.methods.base import derive_seed

_VIEW_SALT = 0x56494557  # "VIEW"
_NOISE_SALT = 0x4E4F4953  # "NOIS"
_BAND_SALT = 0x42414E44  # "BAND"


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (DictConfig, ListConfig)) else v


def _uniform(lo: float, hi: float, shape, g: torch.Generator) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=g)


def _apply_where(x: torch.Tensor, sel: torch.Tensor, fn) -> torch.Tensor:
    """x[sel] = fn(x[sel]), writing into x (callers pass a tensor they own)."""
    idx = torch.nonzero(sel).flatten()
    if idx.numel():
        x[idx] = fn(x[idx])
    return x


def apply_flips_rot(x: torch.Tensor, geom: dict, inplace: bool = False) -> torch.Tensor:
    """Apply the view's flips and rotation to [B, ..., H, W] (H == W when rotating)."""
    x = x if inplace else x.clone()
    x = _apply_where(x, geom["hflip"].to(x.device), lambda t: t.flip(-1))
    x = _apply_where(x, geom["vflip"].to(x.device), lambda t: t.flip(-2))
    k = geom["rot90"].to(x.device)
    for r in (1, 2, 3):
        x = _apply_where(x, k == r, lambda t, r=r: torch.rot90(t, r, dims=(-2, -1)))
    return x


def undo_flips_rot(x: torch.Tensor, geom: dict) -> torch.Tensor:
    """Inverse of `apply_flips_rot`: maps a view-aligned grid back to the crop frame."""
    x = x.clone()
    k = geom["rot90"].to(x.device)
    for r in (1, 2, 3):
        x = _apply_where(x, k == r, lambda t, r=r: torch.rot90(t, -r, dims=(-2, -1)))
    x = _apply_where(x, geom["vflip"].to(x.device), lambda t: t.flip(-2))
    x = _apply_where(x, geom["hflip"].to(x.device), lambda t: t.flip(-1))
    return x


class SeasonalViews:
    """Two co-registered augmented views of a model-input dict.

    size: output side in pixels (None: the size passed at call time, i.e. model.input_size, else
    the input size). scale / ratio: RandomResizedCrop area fraction and aspect-ratio range.
    Photometric parameters are in normalised units: optical frames get, with probability
    `jitter_p`, x <- (x - mean) * c + mean + b with c ~ U(1 -/+ contrast), b ~ U(-/+ brightness)
    (mean over the frame's pixels, per band), then gaussian noise; sar frames get gaussian noise.
    sensor_dropout: a float p drops, with probability p, one randomly chosen sensor of each slot
    where two or more sensors are present. A dict {sensor: p} drops each sensor of such a slot
    independently with its own probability (e.g. {"sar": 0.3} drops only S1); if every present
    sensor of a slot is drawn, one of them is kept at random. Dropped frames get slot -1.
    """

    def __init__(self, size: int | None = None, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3),
                 hflip: float = 0.5, vflip: float = 0.5, rot90: bool = True,
                 jitter_p: float = 0.8, brightness: float = 0.2, contrast: float = 0.2,
                 optical_noise_std: float = 0.05, sar_noise_std: float = 0.1,
                 sensor_dropout: float | dict = 0.0, sampling_ratio: int = -1, n_views: int = 2,
                 band_subsets: dict | None = None):
        scale, ratio = tuple(_plain(scale)), tuple(_plain(ratio))
        if not (0 < scale[0] <= scale[1] <= 1):
            raise ValueError(f"scale must satisfy 0 < lo <= hi <= 1, got {scale}")
        if not (0 < ratio[0] <= ratio[1]):
            raise ValueError(f"ratio must satisfy 0 < lo <= hi, got {ratio}")
        self.size = None if size is None else int(size)
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self.hflip, self.vflip, self.rot90 = float(hflip), float(vflip), bool(rot90)
        self.jitter_p, self.brightness, self.contrast = float(jitter_p), float(brightness), float(contrast)
        self.noise_std = {OPTICAL: float(optical_noise_std), SAR: float(sar_noise_std)}
        sensor_dropout = _plain(sensor_dropout)
        if isinstance(sensor_dropout, dict):
            self.sensor_dropout = {str(k): float(v) for k, v in sensor_dropout.items()}
            if any(not 0.0 <= v <= 1.0 for v in self.sensor_dropout.values()):
                raise ValueError(f"sensor_dropout probabilities must lie in [0, 1], got {sensor_dropout}")
        else:
            self.sensor_dropout = float(sensor_dropout)
        self.sampling_ratio = int(sampling_ratio)
        self.n_views = int(n_views)
        bs = dict(_plain(band_subsets) or {})
        self.band_p = float(bs.get("p", 0.0))
        self.band_random_frac = float(bs.get("random_frac", 0.5))
        self.band_same_across_seasons = bool(bs.get("same_across_seasons", True))
        self.band_catalogue = [[str(b) for b in e] for e in (bs.get("catalogue") or [])]
        if not 0.0 <= self.band_p <= 1.0 or not 0.0 <= self.band_random_frac <= 1.0:
            raise ValueError(f"band_subsets p and random_frac must lie in [0, 1], got {bs}")

    def __repr__(self) -> str:
        return (f"SeasonalViews(size={self.size}, scale={self.scale}, ratio={self.ratio}, "
                f"hflip={self.hflip}, vflip={self.vflip}, rot90={self.rot90}, "
                f"sensor_dropout={self.sensor_dropout}, band_subsets_p={self.band_p})")

    def sample_boxes(self, B: int, H: int, W: int, g: torch.Generator) -> torch.Tensor:
        """RandomResizedCrop boxes (torchvision's 10-trial rule, continuous), normalised xyxy [B, 4]."""
        n_try = 10
        area = _uniform(*self.scale, (B, n_try), g) * (H * W)
        log_r = _uniform(math.log(self.ratio[0]), math.log(self.ratio[1]), (B, n_try), g)
        ar = torch.exp(log_r)
        w, h = torch.sqrt(area * ar), torch.sqrt(area / ar)
        ok = (w <= W) & (h <= H)
        first = ok.float().argmax(1)
        rows = torch.arange(B)
        w, h = w[rows, first], h[rows, first]
        in_ratio = W / H
        if in_ratio < self.ratio[0]:
            fw, fh = float(W), W / self.ratio[0]
        elif in_ratio > self.ratio[1]:
            fw, fh = H * self.ratio[1], float(H)
        else:
            fw, fh = float(W), float(H)
        found = ok.any(1)
        w = torch.where(found, w, torch.full_like(w, fw))
        h = torch.where(found, h, torch.full_like(h, fh))
        u = torch.rand(B, 2, generator=g)
        x0 = torch.where(found, u[:, 0] * (W - w), (W - w) / 2)
        y0 = torch.where(found, u[:, 1] * (H - h), (H - h) / 2)
        return torch.stack([x0 / W, y0 / H, (x0 + w) / W, (y0 + h) / H], dim=1)

    def sample_geometry(self, B: int, H: int, W: int, g: torch.Generator) -> dict:
        boxes = self.sample_boxes(B, H, W, g)
        hflip = torch.rand(B, generator=g) < self.hflip
        vflip = torch.rand(B, generator=g) < self.vflip
        rot = (torch.randint(0, 4, (B,), generator=g) if self.rot90
               else torch.zeros(B, dtype=torch.long))
        return {"boxes": boxes, "hflip": hflip, "vflip": vflip, "rot90": rot}

    def crop(self, frames: torch.Tensor, boxes: torch.Tensor, size: int) -> torch.Tensor:
        """[B, C, T, H, W] -> [B, C, T, size, size] with one box per sample for every frame."""
        B, C, T, H, W = frames.shape
        dtype = frames.dtype
        x = frames.reshape(B, C * T, H, W).float()
        scale = torch.tensor([W, H, W, H], dtype=torch.float32, device=x.device)
        rois = torch.cat([torch.arange(B, device=x.device, dtype=torch.float32)[:, None],
                          boxes.to(x.device, torch.float32) * scale], dim=1)
        out = roi_align(x, rois, output_size=(size, size), spatial_scale=1.0,
                        sampling_ratio=self.sampling_ratio, aligned=True)
        return out.reshape(B, C, T, size, size).to(dtype)

    def photometric(self, x: torch.Tensor, sensor: str, g: torch.Generator,
                    gd: torch.Generator) -> torch.Tensor:
        B, C, T = x.shape[:3]
        if sensor == OPTICAL and self.jitter_p > 0 and (self.brightness > 0 or self.contrast > 0):
            on = (torch.rand(B, T, generator=g) < self.jitter_p).float()
            c = 1 + on * _uniform(-self.contrast, self.contrast, (B, T), g)
            b = on * _uniform(-self.brightness, self.brightness, (B, T), g)
            c = c.to(x.device, x.dtype)[:, None, :, None, None]
            b = b.to(x.device, x.dtype)[:, None, :, None, None]
            mean = x.mean(dim=(-2, -1), keepdim=True)
            x = (x - mean) * c + mean + b
        std = self.noise_std.get(sensor, 0.0)
        if std > 0:
            x = x + std * torch.randn(x.shape, generator=gd, device=x.device, dtype=x.dtype)
        return x

    def drop_sensors(self, slot: dict, g: torch.Generator) -> dict:
        sensors = list(slot)
        per_sensor = isinstance(self.sensor_dropout, dict)
        active = (any(p > 0 for p in self.sensor_dropout.values()) if per_sensor
                  else self.sensor_dropout > 0)
        if not active or len(sensors) < 2:
            return dict(slot)
        B = next(iter(slot.values())).shape[0]
        ar = torch.arange(N_SLOTS)
        cpu = {s: slot[s].cpu() for s in sensors}
        for s, sl in cpu.items():
            if sl.numel() and int(sl.max()) >= N_SLOTS:
                raise ValueError(f"slot values must be < {N_SLOTS}, got {int(sl.max())} for {s}")
        present = torch.stack([(cpu[s][:, :, None] == ar).any(1) for s in sensors], dim=-1)
        multi = present.sum(-1, keepdim=True) >= 2
        if per_sensor:
            p = torch.tensor([self.sensor_dropout.get(s, 0.0) for s in sensors])
            drop = (torch.rand(B, N_SLOTS, len(sensors), generator=g) < p) & present & multi
            everything = (drop | ~present).all(-1, keepdim=True)
            score = torch.rand(B, N_SLOTS, len(sensors), generator=g).masked_fill(~present, -1.0)
            keep = torch.nn.functional.one_hot(score.argmax(-1), len(sensors)).bool() & everything
            drop = drop & ~keep
        else:
            slot_drop = (torch.rand(B, N_SLOTS, generator=g) < self.sensor_dropout) & multi[..., 0]
            score = torch.rand(B, N_SLOTS, len(sensors), generator=g).masked_fill(~present, -1.0)
            which = score.argmax(-1)
            drop = torch.stack([slot_drop & (which == i) for i in range(len(sensors))], dim=-1)
        out = {}
        for i, s in enumerate(sensors):
            sl = cpu[s]
            d = drop[..., i]
            frame_drop = torch.gather(d, 1, sl.clamp(min=0)) & (sl >= 0)
            out[s] = sl.masked_fill(frame_drop, -1).to(slot[s].device)
        return out

    def sample_band_subsets(self, B: int, T: int, names: list[str], g: torch.Generator) -> torch.Tensor:
        """Bands kept per sample: BoolTensor [B, C] (shared by the frames) or [B, T, C]."""
        C = len(names)
        entries = []
        for e in self.band_catalogue:
            keep = [b in e for b in names]
            if any(keep):
                entries.append(keep)
        if self.band_catalogue and not entries:
            raise ValueError(f"no band of the band_subsets catalogue {self.band_catalogue} is among the "
                             f"model's optical bands {names}")
        n = B if self.band_same_across_seasons else B * T
        apply = torch.rand(n, generator=g) < self.band_p
        use_random = (torch.rand(n, generator=g) < self.band_random_frac) | (not entries)
        m = torch.randint(1, C + 1, (n,), generator=g)
        rank = torch.rand(n, C, generator=g).argsort(1).argsort(1)
        keep = rank < m[:, None]
        if entries:
            pick = torch.randint(0, len(entries), (n,), generator=g)
            keep = torch.where(use_random[:, None], keep, torch.tensor(entries, dtype=torch.bool)[pick])
        keep = keep | ~apply[:, None]
        return keep if self.band_same_across_seasons else keep.view(B, T, C)

    def apply_band_subsets(self, out: dict, names: list[str] | None, g: torch.Generator) -> None:
        frames = out["frames"][OPTICAL]
        B, C, T = frames.shape[:3]
        if names is None:
            raise ValueError("band_subsets needs the model's band names: call the views with "
                             "bands={'optical': [...]} (ReMMMethod passes model.input_bands)")
        if len(names) != C:
            raise ValueError(f"optical has {C} channels but {len(names)} band names were given")
        keep = self.sample_band_subsets(B, T, names, g).to(frames.device)
        base = (out.get(BAND_MASK) or {}).get(OPTICAL)
        base = torch.ones(B, C, dtype=torch.bool, device=frames.device) if base is None else base.bool()
        if keep.dim() == 3 or base.dim() == 3:  # per-frame masks: [B, T, C]
            base, keep = (m if m.dim() == 3 else m[:, None].expand(B, T, C) for m in (base, keep))
        new = base & keep
        new = torch.where(new.any(-1, keepdim=True), new, base)  # never end up with no band
        zero = new | ~base  # only newly dropped bands are zeroed
        zero = zero[:, :, None] if zero.dim() == 2 else zero.permute(0, 2, 1)
        out["frames"][OPTICAL] = frames * zero[..., None, None].to(frames.dtype)
        out[BAND_MASK] = {**(out.get(BAND_MASK) or {}), OPTICAL: new}

    def view(self, x: dict, ctx, index: int, size: int | None = None,
             bands: dict | None = None) -> tuple[dict, dict]:
        frames = x["frames"]
        sensors = [s for s in SENSORS if s in frames] + [s for s in frames if s not in SENSORS]
        ref = frames[sensors[0]]
        B, H, W = ref.shape[0], ref.shape[-2], ref.shape[-1]
        size = self.size or size or H
        seed = (ctx.seed, int(ctx.train), ctx.step, ctx.rank) if ctx is not None else (0, 1, 0, 0)
        g = torch.Generator().manual_seed(derive_seed(*seed, _VIEW_SALT, index))
        gd = torch.Generator(device=ref.device).manual_seed(derive_seed(*seed, _NOISE_SALT, index))
        geom = self.sample_geometry(B, H, W, g)
        out = {k: v for k, v in x.items() if k not in ("frames", "slot")}
        out["frames"] = {}
        for s in sensors:
            f = self.crop(frames[s], geom["boxes"], size)
            f = apply_flips_rot(f, geom, inplace=True)
            out["frames"][s] = self.photometric(f, s, g, gd)
        out["slot"] = self.drop_sensors({s: x["slot"][s] for s in sensors}, g)
        if self.band_p > 0 and OPTICAL in out["frames"]:
            gb = torch.Generator().manual_seed(derive_seed(*seed, _BAND_SALT, index))
            self.apply_band_subsets(out, (bands or {}).get(OPTICAL), gb)
        return out, geom

    def __call__(self, x: dict, ctx=None, size: int | None = None,
                 bands: dict | None = None) -> tuple[list[dict], list[dict]]:
        """Returns ([view_1, view_2], [geometry_1, geometry_2]); geometry = dict(boxes [B, 4]
        normalised xyxy, hflip [B], vflip [B], rot90 [B]) on CPU. `bands` = {sensor: band names},
        needed only by band_subsets."""
        views, geoms = [], []
        for i in range(self.n_views):
            v, gm = self.view(x, ctx, i, size, bands)
            views.append(v)
            geoms.append(gm)
        return views, geoms
