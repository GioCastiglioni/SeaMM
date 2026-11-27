"""SIGReg: sliced Epps-Pulley test against an isotropic Gaussian (LeJEPA), shared by ReMM and LeJEPA.

- `inputs_gathered=True` means the rows already come from every rank (ReMM gathers its embeddings
  for global negatives): the statistic is computed on them as is, with no second all-reduce and no
  extra world-size factor (which would scale the term by W under DDP).
- The characteristic-function means are computed one integration knot at a time under activation
  checkpointing, so memory is O(N * num_slices) instead of O(N * num_slices * n_points).
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from seamm.utils.distributed import get_world_size, is_dist


def _diff_all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if not is_dist() or get_world_size() == 1:
        return t
    import torch.distributed.nn.functional as dnn
    return dnn.all_reduce(t, op=dist.ReduceOp.SUM) / get_world_size()


class EppsPulley(nn.Module):
    """Epps-Pulley statistic of each column of `proj` [N, K] against N(0, 1), trapezoid rule on [0, t_max]."""

    def __init__(self, t_max: float = 5.0, n_points: int = 17):
        super().__init__()
        assert n_points % 2 == 1
        self.n_points = n_points
        t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
        dt = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        phi = t.square().mul(0.5).neg().exp()
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    @staticmethod
    def _cf_means(proj: torch.Tensor, t: torch.Tensor):
        xt = proj * t
        return torch.cos(xt).mean(0), torch.sin(xt).mean(0)

    def forward(self, proj: torch.Tensor, n_rows_total: int, reduce_across_ranks: bool) -> torch.Tensor:
        cos_means, sin_means = [], []
        for l in range(self.n_points):
            t_l = self.t[l]
            if proj.requires_grad:
                c, s = checkpoint(self._cf_means, proj, t_l, use_reentrant=False)
            else:
                c, s = self._cf_means(proj, t_l)
            cos_means.append(c)
            sin_means.append(s)
        cos_mean = torch.stack(cos_means, dim=-1)  # [K, n_points]
        sin_mean = torch.stack(sin_means, dim=-1)
        if reduce_across_ranks:
            cos_mean = _diff_all_reduce_mean(cos_mean)
            sin_mean = _diff_all_reduce_mean(sin_mean)
        err = (cos_mean - self.phi).square() + sin_mean.square()
        return (err @ self.weights) * n_rows_total


class SlicingUnivariateTest(nn.Module):
    """Average Epps-Pulley statistic over `num_slices` random unit directions.

    The directions are drawn from a generator seeded with an internal step counter (synchronised
    across ranks with MAX), which advances on every call.
    """

    def __init__(self, num_slices: int = 4096, t_max: float = 5.0, n_points: int = 17,
                 inputs_gathered: bool = True, ref_rows: int | None = None):
        super().__init__()
        self.num_slices = num_slices
        self.inputs_gathered = inputs_gathered
        # None: the statistic is scaled by the actual row count. An int replaces that count, so the
        # term's magnitude no longer depends on the batch or the number of masks.
        self.ref_rows = None if ref_rows is None else int(ref_rows)
        self.test = EppsPulley(t_max=t_max, n_points=n_points)
        self.register_buffer("global_step", torch.zeros((), dtype=torch.long))
        self._generator = None
        self._generator_device = None

    def reset_step(self, value: int = 0) -> None:
        self.global_step.fill_(value)

    def _generator_for(self, device: torch.device, seed: int) -> torch.Generator:
        if self._generator is None or self._generator_device != device:
            self._generator = torch.Generator(device=device)
            self._generator_device = device
        self._generator.manual_seed(seed)
        return self._generator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            step = self.global_step.clone()
            if is_dist() and get_world_size() > 1:
                dist.all_reduce(step, op=dist.ReduceOp.MAX)
            g = self._generator_for(x.device, int(step.item()))
            A = torch.randn((x.size(-1), self.num_slices), device=x.device, generator=g)
            A /= A.norm(p=2, dim=0)
            self.global_step.add_(1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            proj = x.float() @ A
            if self.inputs_gathered:
                n_rows = proj.shape[0]
            else:
                n_rows = proj.shape[0] * get_world_size()
            if self.ref_rows is not None:
                n_rows = self.ref_rows
            stats = self.test(proj, n_rows_total=n_rows,
                              reduce_across_ranks=not self.inputs_gathered)
        return stats.mean()
