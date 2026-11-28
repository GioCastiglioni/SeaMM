"""Small helpers shared by the training loops: devices, seeds, loaders, precision, scalar tracking."""

import json
import math
import os
import random
import zlib
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset, RandomSampler, Sampler

from seamm.utils.distributed import (all_reduce_max, all_reduce_mean, cuda_allowed, get_rank, get_world_size,
                                     is_dist)


def unwrap(module: nn.Module) -> nn.Module:
    """Strip DistributedDataParallel / DataParallel / torch.compile wrappers."""
    while True:
        if hasattr(module, "module") and isinstance(module, (nn.parallel.DistributedDataParallel,
                                                             nn.DataParallel)):
            module = module.module
        elif hasattr(module, "_orig_mod"):
            module = module._orig_mod
        else:
            return module


def to_device(obj, device, non_blocking: bool = True):
    """Move every tensor of a nested dict / list / tuple to `device`."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: to_device(v, device, non_blocking) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device, non_blocking) for v in obj)
    return obj


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. Call it with `seed + rank` so augmentation streams differ per rank."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def step_seed(base: int, step: int) -> int:
    """Deterministic per-step seed, identical on every rank."""
    return (int(base) * 1_000_003 + int(step)) % (2**31 - 1)


class ShardedEvalSampler(Sampler):
    """Rank r gets indices r, r + W, r + 2W, ... with no padding, so the union over ranks is the
    dataset exactly once. Ranks may differ by one sample (never call collectives per batch)."""

    def __init__(self, dataset, rank: int | None = None, world_size: int | None = None):
        self.n = len(dataset)
        self.rank = get_rank() if rank is None else rank
        self.world_size = get_world_size() if world_size is None else world_size

    def __iter__(self):
        return iter(range(self.rank, self.n, self.world_size))

    def __len__(self) -> int:
        return len(range(self.rank, self.n, self.world_size))


def build_loader(dataset, batch_size: int, train: bool, num_workers: int = 4, collate_fn=None,
                 seed: int = 0, drop_last: bool | None = None, pin_memory: bool = True,
                 persistent_workers: bool | None = None, prefetch_factor: int | None = None) -> DataLoader:
    """DataLoader with the sampler each case needs.

    - IterableDataset: no sampler (the dataset shards itself per rank and worker).
    - train: DistributedSampler(shuffle, drop_last) under DDP, else RandomSampler; drop_last=True.
    - eval: ShardedEvalSampler (full set, no duplicates). Pretraining validation calls collectives
      inside the loss and needs equal batch shapes: pass drop_last=True there.
    """
    rank, world = get_rank(), get_world_size()
    g = torch.Generator()
    g.manual_seed(seed + rank)
    if isinstance(dataset, IterableDataset):
        sampler = None
        drop_last = bool(drop_last) if drop_last is not None else train
    elif train:
        drop_last = True if drop_last is None else drop_last
        if world > 1:
            sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed,
                                         drop_last=True)
        else:
            sampler = RandomSampler(dataset, generator=g)
    else:
        drop_last = False if drop_last is None else drop_last
        sampler = ShardedEvalSampler(dataset, rank, world)
    kwargs = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = True if persistent_workers is None else persistent_workers
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                      collate_fn=collate_fn, pin_memory=pin_memory and cuda_allowed(),
                      drop_last=drop_last, worker_init_fn=seed_worker, generator=g, **kwargs)


def set_loader_epoch(loader, epoch: int) -> None:
    """Forward the epoch to a DistributedSampler (or any sampler / dataset with set_epoch)."""
    for obj in (getattr(loader, "sampler", None), getattr(getattr(loader, "batch_sampler", None), "sampler", None),
                getattr(loader, "dataset", None)):
        if obj is not None and hasattr(obj, "set_epoch"):
            obj.set_epoch(epoch)


def infer_steps_per_epoch(loader, steps_per_epoch: int | None = None) -> int:
    if steps_per_epoch:
        return int(steps_per_epoch)
    try:
        n = len(loader)
    except TypeError as e:
        raise ValueError("the train loader has no length: set steps_per_epoch") from e
    if n <= 0:
        raise ValueError("the train loader is empty")
    return n


def iterate_steps(loader, n_steps: int, logger=None):
    """Yield exactly `n_steps` batches, restarting the loader if it runs out (iterable datasets),
    so every rank performs the same number of optimizer steps."""
    it, i, fresh = iter(loader), 0, True
    while i < n_steps:
        try:
            batch = next(it)
        except StopIteration:
            if fresh:
                raise RuntimeError("the loader yields no batches")
            if logger is not None:
                logger.warning(f"loader exhausted after {i}/{n_steps} steps; restarting it")
            it, fresh = iter(loader), True
            continue
        fresh = False
        yield batch
        i += 1


def has_padded_sampler(loader) -> bool:
    """True when the loader uses a DistributedSampler, which pads with duplicated samples."""
    s = getattr(loader, "sampler", None)
    return isinstance(s, DistributedSampler) and not s.drop_last and get_world_size() > 1


def all_reduce_min(t: torch.Tensor) -> torch.Tensor:
    return -all_reduce_max(-t)


def gather_cat(t: torch.Tensor) -> torch.Tensor:
    """Concatenate along dim 0 the tensors of every rank (sizes may differ). Identity without DDP."""
    if not is_dist() or get_world_size() == 1:
        return t
    world = get_world_size()
    n = torch.tensor([t.shape[0]], device=t.device, dtype=torch.long)
    sizes = [torch.zeros_like(n) for _ in range(world)]
    dist.all_gather(sizes, n)
    sizes = [int(s.item()) for s in sizes]
    m = max(sizes)
    padded = torch.cat([t, t.new_zeros((m - t.shape[0],) + tuple(t.shape[1:]))]) if m > t.shape[0] else t
    out = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(out, padded.contiguous())
    return torch.cat([o[:s] for o, s in zip(out, sizes)])


_DTYPES = {"bf16": torch.bfloat16, "bfp16": torch.bfloat16, "fp16": torch.float16, "fp32": None,
           "32": None, None: None}


def amp_dtype(device: torch.device, precision: str | None) -> torch.dtype | None:
    """Autocast dtype: bf16/fp16 on CUDA only; fp32 (None) on CPU or with precision='fp32'."""
    if precision not in _DTYPES:
        raise ValueError(f"precision must be one of bf16, fp16, fp32, got {precision}")
    if torch.device(device).type != "cuda":
        return None
    return _DTYPES[precision]


def autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=dtype)


def make_grad_scaler(device: torch.device, dtype: torch.dtype | None):
    """GradScaler only for fp16 (bf16 does not need loss scaling)."""
    if dtype is torch.float16:
        return torch.amp.GradScaler(torch.device(device).type)
    return None


def recompute(fn, *args, modules=(), **kwargs):
    """Non-reentrant activation checkpointing of `fn(*args, **kwargs)`. BatchNorm layers of `modules` run
    the recomputation in backward with momentum 0, so their running statistics are updated once per step."""
    from torch.utils.checkpoint import checkpoint

    bns = [m for mod in modules for m in mod.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return checkpoint(fn, *args, use_reentrant=False, **kwargs)
    calls = [0]

    def run(*a, **kw):
        calls[0] += 1
        if calls[0] == 1:
            return fn(*a, **kw)
        saved = [m.momentum for m in bns]
        for m in bns:
            m.momentum = 0.0
        try:
            return fn(*a, **kw)
        finally:
            for m, mo in zip(bns, saved):
                m.momentum = mo

    return checkpoint(run, *args, use_reentrant=False, **kwargs)


def trainable_params(module: nn.Module) -> list:
    return [p for p in module.parameters() if p.requires_grad]


def backward_and_step(loss: torch.Tensor, optimizer, params: list, scaler=None,
                      max_grad_norm: float | None = None, need_norm: bool = False,
                      skip_nonfinite: bool = False) -> tuple[torch.Tensor | None, bool]:
    """Backward, optional unscale + clip, optimizer step. Returns (grad norm before clipping or None,
    stepped). With skip_nonfinite the norm is read on the host (one sync) and the step is skipped
    when it is not finite; under DDP the norm is the same on every rank, so all ranks agree."""
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    norm = None
    if max_grad_norm or need_norm or skip_nonfinite:
        if scaler is not None:
            scaler.unscale_(optimizer)
        if max_grad_norm:
            norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm, foreach=True)
        else:
            grads = [p.grad for p in params if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads, foreach=True) if grads else torch.zeros((), device=loss.device)
    if skip_nonfinite and scaler is None and not math.isfinite(float(norm)):
        optimizer.zero_grad(set_to_none=True)
        return norm, False
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    return norm, True


class ScalarTracker:
    """Accumulates detached scalars on the device without host syncs; `reduce` averages them over
    the window and over ranks with a single all-reduce (a collective: every rank must call it, with
    the same keys; a key mismatch raises instead of hanging or mixing values)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.sums: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self.nonfinite = None

    def update(self, scalars: dict) -> None:
        for k, v in scalars.items():
            if isinstance(v, torch.Tensor):
                if v.numel() != 1:
                    continue
                v = v.detach().float().reshape(())
            elif isinstance(v, (int, float)):
                v = torch.tensor(float(v))
            else:
                continue
            if k in self.sums:
                self.sums[k] = self.sums[k] + v.to(self.sums[k].device)
            else:
                self.sums[k] = v.clone()
            self.counts[k] = self.counts.get(k, 0) + 1

    def flag_nonfinite(self, t: torch.Tensor) -> None:
        bad = (~torch.isfinite(t.detach().float())).any().float()
        self.nonfinite = bad if self.nonfinite is None else self.nonfinite + bad

    def reduce(self, device) -> tuple[dict[str, float], bool]:
        """Returns (means, any_nonfinite). Collective under DDP."""
        keys = sorted(self.sums)
        if is_dist() and get_world_size() > 1:
            h = zlib.crc32("|".join(keys).encode())
            ht = torch.tensor([h, -h], device=device, dtype=torch.long)
            ht = all_reduce_max(ht)
            if int(ht[0]) != -int(ht[1]):
                raise RuntimeError(f"scalar keys differ across ranks (rank {get_rank()} has {keys})")
        vals = [self.sums[k].to(device) / self.counts[k] for k in keys]
        nf = self.nonfinite.to(device) if self.nonfinite is not None else torch.zeros((), device=device)
        packed = all_reduce_mean(torch.stack(vals + [nf]))
        out = packed.tolist()
        return dict(zip(keys, out[:-1])), out[-1] > 0
