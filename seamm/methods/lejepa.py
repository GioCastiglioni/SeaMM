"""LeJEPA pretraining (Balestriero & LeCun, 2025) with temporal global/local views.

Per step, on the single-sensor `seamm.models.vit_ltae.ViTLTAE`:
- `n_global` global views: augmented copies of the whole sequence (one geometry per sample,
  shared by all its frames), encoded by ViT + L-TAE and projected;
- `n_local` local views: `n_local / n_global` per global view, the projected per-frame maps of the
  last ViT output layer at random timesteps (same draw for every global view and every rank);
- loss = (1 - lamb) * mean_v ||mean(global) - z_v||^2 / K + lamb * mean_v SIGReg(z_v).
"""

import math

import torch
import torch.nn.functional as F

from seamm.data.batch import to_model_input
from seamm.methods.base import PretrainMethod, StepContext, derive_seed
from seamm.methods.sigreg import SlicingUnivariateTest

_SALT_LOCAL = 0x10CA1
_SALT_EVAL_SLICES = 0x51C5


class GlobalViewAugment(torch.nn.Module):
    """Batched global-view augmentation; parameters are drawn per sample, shared by all its frames.

    Random resized crop to `size`, flips, rotation (reflection inside the crop), Gaussian blur with
    probability `blur_p`, then Gaussian noise of std `noise_std_ratio` x the (frame, channel) range,
    clamped to that range. Crop, flip and rotation are one bilinear resampling.
    """

    def __init__(self, crop_scale=(0.25, 0.6), crop_ratio=(3 / 4, 4 / 3), hflip_p=0.5, vflip_p=0.5,
                 max_rotation_deg=45.0, blur_p=0.5, blur_kernel=11, blur_sigma=(0.1, 2.0),
                 noise_std_ratio=0.02):
        super().__init__()
        assert blur_kernel % 2 == 1
        self.crop_scale = tuple(float(v) for v in crop_scale)
        self.crop_ratio = tuple(float(v) for v in crop_ratio)
        self.hflip_p, self.vflip_p = float(hflip_p), float(vflip_p)
        self.max_rotation = math.radians(float(max_rotation_deg))
        self.blur_p, self.blur_kernel = float(blur_p), int(blur_kernel)
        self.blur_sigma = tuple(float(v) for v in blur_sigma)
        self.noise_std_ratio = float(noise_std_ratio)

    @staticmethod
    def _uniform(n, lo, hi, g, device):
        return torch.rand(n, generator=g, device=device) * (hi - lo) + lo

    def sampling_grid(self, B: int, H: int, W: int, size: int, g, device) -> torch.Tensor:
        """[B, size, size, 2] grid_sample coordinates (x, y in [-1, 1], align_corners=False)."""
        u = lambda lo, hi: self._uniform(B, lo, hi, g, device)  # noqa: E731
        scale = u(*self.crop_scale)
        ratio = torch.exp(u(math.log(self.crop_ratio[0]), math.log(self.crop_ratio[1])))
        w = torch.sqrt(scale * ratio * H / W).clamp(max=1.0)  # crop size as a fraction of the image
        h = torch.sqrt(scale / ratio * W / H).clamp(max=1.0)
        cx = 2 * (u(0, 1) * (1 - w) + w / 2) - 1
        cy = 2 * (u(0, 1) * (1 - h) + h / 2) - 1
        angle = u(-self.max_rotation, self.max_rotation)
        fx = torch.where(u(0, 1) < self.hflip_p, -1.0, 1.0)
        fy = torch.where(u(0, 1) < self.vflip_p, -1.0, 1.0)

        lin = (torch.arange(size, device=device, dtype=torch.float32) * 2 + 1) / size - 1
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        cos, sin = angle.cos()[:, None, None], angle.sin()[:, None, None]
        qx = cos * gx - sin * gy
        qy = sin * gx + cos * gy
        # Reflect into [-1, 1]: reflection padding of the resized crop before rotating it.
        qx = ((qx - 1).remainder(4) - 2).abs() - 1
        qy = ((qy - 1).remainder(4) - 2).abs() - 1
        x = cx[:, None, None] + fx[:, None, None] * qx * w[:, None, None]
        y = cy[:, None, None] + fy[:, None, None] * qy * h[:, None, None]
        return torch.stack([x, y], dim=-1)

    def blur_kernels(self, B: int, g, device) -> torch.Tensor:
        """[B, k] normalised 1-D Gaussian kernels; a delta for samples that are not blurred."""
        k = self.blur_kernel
        sigma = self._uniform(B, *self.blur_sigma, g, device)
        apply = torch.rand(B, generator=g, device=device) < self.blur_p
        xs = torch.linspace(-(k - 1) / 2, (k - 1) / 2, k, device=device)
        ker = torch.exp(-0.5 * (xs[None] / sigma[:, None]) ** 2)
        ker = ker / ker.sum(dim=1, keepdim=True)
        delta = torch.zeros(k, device=device)
        delta[k // 2] = 1.0
        return torch.where(apply[:, None], ker, delta[None])

    @torch.no_grad()
    def forward(self, frames: torch.Tensor, size: int, g: torch.Generator) -> torch.Tensor:
        """[B, C, T, H, W] -> [B, C, T, size, size]."""
        B, C, T, H, W = frames.shape
        device, dtype = frames.device, frames.dtype
        grid = self.sampling_grid(B, H, W, size, g, device)
        y = F.grid_sample(frames.reshape(B, C * T, H, W).float(), grid, mode="bilinear",
                          padding_mode="border", align_corners=False)

        if self.blur_p > 0:
            n = B * C * T
            ker = self.blur_kernels(B, g, device).repeat_interleave(C * T, dim=0)
            pad = self.blur_kernel // 2
            z = F.pad(y.reshape(1, n, size, size), (pad, pad, pad, pad), mode="reflect")
            z = F.conv2d(z, ker[:, None, None, :], groups=n)
            z = F.conv2d(z, ker[:, None, :, None], groups=n)
            y = z.reshape(B, C * T, size, size)

        if self.noise_std_ratio > 0:
            lo = y.amin(dim=(-2, -1), keepdim=True)
            hi = y.amax(dim=(-2, -1), keepdim=True)
            noise = torch.randn(y.shape, generator=g, device=device)
            y = torch.minimum(torch.maximum(y + noise * self.noise_std_ratio * (hi - lo + 1e-8), lo), hi)
        return y.reshape(B, C, T, size, size).to(dtype)


class LeJEPAMethod(PretrainMethod):
    """LeJEPA: global/local temporal views, invariance to the global mean + SIGReg."""

    def __init__(self, lamb: float = 0.05, n_global: int = 2, n_local: int = 8,
                 num_slices: int = 4096, t_max: float = 5.0, n_points: int = 17,
                 crop_scale=(0.25, 0.6), crop_ratio=(3 / 4, 4 / 3), hflip_p: float = 0.5,
                 vflip_p: float = 0.5, max_rotation_deg: float = 45.0, blur_p: float = 0.5,
                 blur_kernel: int = 11, blur_sigma=(0.1, 2.0), noise_std_ratio: float = 0.02):
        super().__init__()
        if n_global < 1 or n_local < 0 or n_local % n_global:
            raise ValueError("n_local must be a non-negative multiple of n_global >= 1")
        self.lamb = float(lamb)
        self.n_global = int(n_global)
        self.n_local = int(n_local)
        self.sigreg = SlicingUnivariateTest(num_slices=num_slices, t_max=t_max, n_points=n_points,
                                            inputs_gathered=False)
        self.augment = GlobalViewAugment(crop_scale, crop_ratio, hflip_p, vflip_p, max_rotation_deg,
                                         blur_p, blur_kernel, blur_sigma, noise_std_ratio)

    def setup(self, model) -> None:
        for attr in ("encode", "project", "padding_mask", "sensor", "input_size"):
            if not hasattr(model, attr):
                raise TypeError(f"LeJEPAMethod needs a ViTLTAE-like model (missing {attr!r})")

    @staticmethod
    def local_timesteps(pad_mask: torch.Tensor, k: int, train: bool, g: torch.Generator | None) -> torch.Tensor:
        """[k, B] frame indices. Train: k uniform draws shared by the batch, mapped to each sample's
        valid frames; eval: k evenly spaced valid frames."""
        valid = ~pad_mask
        n_valid = valid.sum(dim=1).clamp(min=1)  # [B]
        if train:
            u = torch.rand(k, generator=g)
            r = (u[:, None].to(pad_mask.device) * n_valid[None]).long()
        else:
            i = torch.arange(k, device=pad_mask.device)[:, None]
            r = (i * (n_valid[None] - 1)) // max(k - 1, 1)
        r = torch.minimum(r, n_valid[None] - 1)
        order = torch.argsort(pad_mask.long(), dim=1, stable=True)  # valid frames first, in order
        return order.gather(1, r.t()).t()

    def embed(self, model, x: dict, views: list[torch.Tensor], pad_mask: torch.Tensor,
              t_idx: torch.Tensor) -> torch.Tensor:
        """[V, B, K] projections: the global views, then each global view's local views."""
        sensor = model.sensor
        k, B = t_idx.shape
        b_idx = torch.arange(B, device=t_idx.device)
        glob, loc = [], []
        for v in views:
            xv = {**x, "frames": {**x["frames"], sensor: v}}
            enc = model.encode(xv, pad_mask=pad_mask)
            maps = [enc["map"].unsqueeze(0)]
            if k:
                maps.append(enc["frames"][-1][b_idx[None], t_idx])  # [k, B, D, h, w]
            maps = torch.cat(maps, dim=0)
            # The projector has LayerNorm only, so one call over all views equals per-view calls.
            z = model.project(maps.flatten(0, 1)).unflatten(0, (1 + k, B))
            glob.append(z[:1])
            loc.append(z[1:])
        return torch.cat(glob + loc, dim=0)

    def loss(self, z: torch.Tensor, n_global: int, eval_slice_seed: int | None = None) -> dict:
        z = z.float()
        centroid = z[:n_global].mean(dim=0, keepdim=True)
        inv = (centroid - z).square().mean()
        saved = None
        if eval_slice_seed is not None:
            saved = int(self.sigreg.global_step.item())
            self.sigreg.reset_step(eval_slice_seed)
        # [B, V, K]: one statistic per view over its B rows (all ranks), averaged over views and slices.
        sig = self.sigreg(z.transpose(0, 1))
        if saved is not None:
            self.sigreg.reset_step(saved)
        total = (1 - self.lamb) * inv + self.lamb * sig
        return {"loss": total, "loss_inv": inv.detach(), "loss_sigreg": sig.detach()}

    def forward(self, model, batch: dict, ctx: StepContext) -> dict:
        device = next(model.parameters()).device
        x = batch if "frames" in batch else to_model_input(batch, device)
        frames = model.frames_of(x) if hasattr(model, "frames_of") else x["frames"][model.sensor]
        pad_mask = model.padding_mask(x)
        train = bool(ctx.train) and self.training
        size = model.input_size

        if train:
            views = [self.augment(frames, size, ctx.generator(v, per_rank=True, device=frames.device))
                     for v in range(self.n_global)]
        else:
            view = frames
            if frames.shape[-2:] != (size, size):
                B, C, T, H, W = frames.shape
                view = F.interpolate(frames.reshape(B, C * T, H, W), size=(size, size), mode="bilinear",
                                     align_corners=False).reshape(B, C, T, size, size)
            views = [view]

        k = self.n_local // self.n_global
        g = ctx.generator(_SALT_LOCAL) if train else None
        t_idx = self.local_timesteps(pad_mask, k, train, g)
        z = self.embed(model, x, views, pad_mask, t_idx)
        eval_seed = None if train else derive_seed(ctx.seed, ctx.step, _SALT_EVAL_SLICES)
        out = self.loss(z, len(views), eval_slice_seed=eval_seed)
        with torch.no_grad():
            out["z_std"] = z.float().std(dim=1).mean()
        return out
