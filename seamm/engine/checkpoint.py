"""Checkpoints.

Full state: {"model", "method", "optimizer", "scheduler", "scaler", "epoch" (completed),
"global_step", "best", "wandb_id", "config"}. Files in the experiment directory: `last.pth`,
`best.pth` and, for pretraining, `encoder.pth = {"model", "config"}`. Writes are atomic
(temporary file + rename), so a job killed while saving never leaves a truncated `last.pth`.
"""

import os

import torch
import torch.nn as nn

from seamm.utils.distributed import barrier, is_main_process

LAST = "last.pth"
BEST = "best.pth"
COMPLETED = "COMPLETED"  # empty file written when a pretraining reaches its last epoch
ENCODER = "encoder.pth"
STATE_KEYS = ("model", "method", "optimizer", "scheduler", "scaler", "epoch", "global_step", "best",
              "wandb_id", "config")


def _state_or_none(obj):
    return obj.state_dict() if obj is not None else None


def make_state(model: nn.Module | dict, method: nn.Module | dict | None = None, optimizer=None, scheduler=None,
               scaler=None, epoch: int = 0, global_step: int = 0, best: dict | float | None = None,
               wandb_id: str | None = None, config: dict | None = None) -> dict:
    """Assemble the checkpoint dict. Modules are converted to state dicts; dicts are kept as is."""
    return {
        "model": model if isinstance(model, dict) else model.state_dict(),
        "method": method if isinstance(method, dict) or method is None else method.state_dict(),
        "optimizer": _state_or_none(optimizer),
        "scheduler": _state_or_none(scheduler),
        "scaler": _state_or_none(scaler),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best": best,
        "wandb_id": wandb_id,
        "config": config,
    }


def atomic_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save(state: dict, path: str, sync: bool = True) -> None:
    """Rank 0 writes; with sync=True every rank waits until the file exists."""
    if is_main_process():
        atomic_save(state, path)
    if sync:
        barrier()


def save_encoder(model_state: dict, config: dict | None, path: str, sync: bool = True) -> None:
    save({"model": model_state, "config": config}, path, sync=sync)


def load(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def restore_training_state(state: dict, optimizer=None, scheduler=None, scaler=None) -> None:
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])


def trainable_state_dict(module: nn.Module, frozen_prefix: str = "encoder.") -> dict:
    """State dict without the frozen encoder: everything outside `frozen_prefix`, plus the encoder
    parameters that still require grad (downstream-only modules such as slot_pool='attn') and their
    modules' buffers. Used for downstream checkpoints when the encoder is frozen (disk quota)."""
    full = module.state_dict()
    keep_prefixes = set()
    for name, p in module.named_parameters():
        if name.startswith(frozen_prefix) and p.requires_grad:
            keep_prefixes.add(name.rsplit(".", 1)[0] + ".")
    return {k: v for k, v in full.items()
            if not k.startswith(frozen_prefix) or any(k.startswith(pre) for pre in keep_prefixes)}


def load_partial_state_dict(module: nn.Module, state: dict) -> None:
    """Load a (possibly partial) state dict; fails on unexpected keys or shape mismatches."""
    missing, unexpected = module.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in checkpoint: {unexpected[:10]}")
