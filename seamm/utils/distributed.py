"""Process-group helpers that also work in a plain single process (CPU or one GPU)."""

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def cuda_allowed() -> bool:
    """CUDA only inside a SLURM job (or with SEAMM_ALLOW_CUDA=1 on a machine without SLURM): the shared
    login node sees the GPUs but must never use them. The environment is checked before torch.cuda."""
    if not (os.environ.get("SLURM_JOB_ID") or os.environ.get("SEAMM_ALLOW_CUDA") == "1"):
        return False
    return torch.cuda.is_available()


def init_distributed(timeout_minutes: int = 30, cpu: bool = False) -> DistInfo:
    """Initialise NCCL/gloo under torchrun, or return a single-process DistInfo otherwise.
    cpu=True never touches CUDA (gloo backend, CPU device) even when GPUs are visible."""
    use_cuda = not cpu and cuda_allowed()
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) >= 1 and "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        if use_cuda:
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))
        return DistInfo(dist.get_rank(), dist.get_world_size(), local_rank, device)
    device = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
    return DistInfo(0, 1, 0, device)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist():
        if dist.get_backend() == "nccl":
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    """Average a tensor over ranks without autograd (logging and metrics)."""
    if not is_dist():
        return t
    t = t.detach().clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t / get_world_size()


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if not is_dist():
        return t
    t = t.detach().clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def all_reduce_max(t: torch.Tensor) -> torch.Tensor:
    if not is_dist():
        return t
    t = t.detach().clone()
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t


class _GatherLayer(torch.autograd.Function):
    """all_gather whose backward sums the incoming gradients and returns this rank's slice."""

    @staticmethod
    def forward(ctx, x):
        out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return tuple(out)

    @staticmethod
    def backward(ctx, *grads):
        g = torch.stack(grads)
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        return g[dist.get_rank()]


def all_gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    """Concatenate `x` from every rank along dim 0, keeping the gradient path to the local rows.

    Identity in a single process. Every rank must pass the same shape (use drop_last=True).
    """
    if not is_dist() or get_world_size() == 1:
        return x
    return torch.cat(_GatherLayer.apply(x), dim=0)


def all_gather_list_with_grad(xs: list[torch.Tensor]) -> list[torch.Tensor]:
    return [all_gather_with_grad(x) for x in xs]


def broadcast_object(obj, src: int = 0):
    if not is_dist():
        return obj
    holder = [obj]
    dist.broadcast_object_list(holder, src=src)
    return holder[0]
