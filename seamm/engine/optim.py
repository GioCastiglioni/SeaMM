"""Parameter groups, optimizer construction and LR schedules.

Optimizer configs are `_partial_` (e.g. torch.optim.AdamW with lr / weight_decay); `build_optimizer`
reads lr and weight_decay from the partial and writes them per group. Schedulers are LambdaLR
objects stepped once per optimizer step, except `plateau` (stepped by the validation metric).
"""

import math
from functools import partial

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau

NORM_TYPES = (nn.modules.batchnorm._NormBase, nn.LayerNorm, nn.GroupNorm, nn.LocalResponseNorm)
NO_DECAY_KEYWORDS = ("pos_embed", "pos_emb", "position_embedding", "cls_token", "season_embed",
                     "sensor_embed", "slot_embed", "group_embed", "mask_token", "query")


def _no_decay(module: nn.Module, pname: str, full_name: str, p: torch.Tensor, keywords) -> bool:
    if pname == "bias" or p.ndim <= 1:
        return True
    if isinstance(module, NORM_TYPES) or isinstance(module, nn.Embedding):
        return True
    parts = full_name.split(".")
    return any(part == kw or part.startswith(kw) for part in parts for kw in keywords)


def param_groups(model: nn.Module, lr: float | None, weight_decay: float,
                 encoder_lr_scale: float = 1.0, encoder_prefix: str = "encoder.",
                 no_decay_keywords=NO_DECAY_KEYWORDS) -> list[dict]:
    """Up to four groups: (encoder | rest) x (decay | no decay), trainable parameters only.

    No weight decay for biases, 1-D parameters, normalisation layers, nn.Embedding and any
    parameter whose dotted name has a component starting with one of `no_decay_keywords`
    (position / season / sensor embeddings, CLS and mask tokens, attention-pool queries).
    Encoder parameters (names starting with `encoder_prefix`) get lr * encoder_lr_scale.
    """
    buckets: dict[tuple[bool, bool], list] = {}
    names: dict[tuple[bool, bool], list] = {}
    seen = set()
    for mname, module in model.named_modules():
        for pname, p in module.named_parameters(recurse=False):
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            full = f"{mname}.{pname}" if mname else pname
            key = (full.startswith(encoder_prefix), _no_decay(module, pname, full, p, no_decay_keywords))
            buckets.setdefault(key, []).append(p)
            names.setdefault(key, []).append(full)
    groups = []
    for (is_enc, no_wd), params in sorted(buckets.items()):
        g = {"params": params, "weight_decay": 0.0 if no_wd else weight_decay,
             "name": f"{'encoder' if is_enc else 'head'}{'_no_wd' if no_wd else ''}",
             "param_names": names[(is_enc, no_wd)]}
        if lr is not None:
            g["lr"] = lr * (encoder_lr_scale if is_enc else 1.0)
        groups.append(g)
    return groups


def build_optimizer(optimizer_factory, model: nn.Module, encoder_lr_scale: float = 1.0,
                    encoder_prefix: str = "encoder.", no_decay_keywords=NO_DECAY_KEYWORDS):
    """`optimizer_factory` is a functools.partial (Hydra `_partial_: true`) or an optimizer class."""
    kw = optimizer_factory.keywords if isinstance(optimizer_factory, partial) else {}
    lr = kw.get("lr")
    if lr is None and encoder_lr_scale != 1.0:
        raise ValueError("encoder_lr_scale needs an explicit lr in the optimizer config")
    wd = kw.get("weight_decay", 0.0)
    groups = param_groups(model, lr, wd, encoder_lr_scale, encoder_prefix, no_decay_keywords)
    for g in groups:
        g.pop("param_names")
    if not groups:
        raise ValueError("no trainable parameters")
    return optimizer_factory(groups)


def _warmup_factor(step: int, warmup_steps: int, start_factor: float) -> float:
    return start_factor + (1.0 - start_factor) * step / max(warmup_steps, 1)


def cosine_lambda(step: int, total_steps: int, warmup_steps: int, eta_min_ratio: float,
                  warmup_start_factor: float) -> float:
    if step < warmup_steps:
        return _warmup_factor(step, warmup_steps, warmup_start_factor)
    progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
    return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def multistep_lambda(step: int, warmup_steps: int, milestones: list[int], gamma: float,
                     warmup_start_factor: float) -> float:
    if step < warmup_steps:
        return _warmup_factor(step, warmup_steps, warmup_start_factor)
    return gamma ** sum(step >= m for m in milestones)


def _warmup_steps(warmup_epochs: float, steps_per_epoch: int, warmup_steps: int | None) -> int:
    return int(warmup_steps) if warmup_steps is not None else int(round(warmup_epochs * steps_per_epoch))


def cosine_with_warmup(optimizer, n_epochs: int, steps_per_epoch: int, warmup_epochs: float = 0,
                       eta_min_ratio: float = 1e-3, warmup_start_factor: float = 0.01,
                       warmup_steps: int | None = None) -> LambdaLR:
    """Linear warmup from lr * warmup_start_factor to lr, then cosine decay that ends exactly at
    lr * eta_min_ratio after n_epochs * steps_per_epoch steps."""
    total = int(n_epochs * steps_per_epoch)
    w = _warmup_steps(warmup_epochs, steps_per_epoch, warmup_steps)
    if w >= total and total > 0:
        raise ValueError(f"warmup ({w} steps) must be shorter than training ({total} steps)")
    fn = partial(cosine_lambda, total_steps=total, warmup_steps=w, eta_min_ratio=eta_min_ratio,
                 warmup_start_factor=warmup_start_factor)
    return LambdaLR(optimizer, fn)


def multistep_with_warmup(optimizer, n_epochs: int, steps_per_epoch: int, milestones=(0.75, 0.9),
                          gamma: float = 0.1, warmup_epochs: float = 0, warmup_start_factor: float = 0.01,
                          warmup_steps: int | None = None) -> LambdaLR:
    """Linear warmup, then lr * gamma^k after each milestone (fractions of the post-warmup steps)."""
    total = int(n_epochs * steps_per_epoch)
    w = _warmup_steps(warmup_epochs, steps_per_epoch, warmup_steps)
    ms = sorted(w + int(round((total - w) * float(r))) for r in milestones)
    fn = partial(multistep_lambda, warmup_steps=w, milestones=ms, gamma=gamma,
                 warmup_start_factor=warmup_start_factor)
    return LambdaLR(optimizer, fn)


def constant_lr(optimizer, n_epochs: int = 0, steps_per_epoch: int = 0, warmup_epochs: float = 0,
                warmup_start_factor: float = 0.01, warmup_steps: int | None = None) -> LambdaLR:
    w = _warmup_steps(warmup_epochs, steps_per_epoch, warmup_steps)
    return LambdaLR(optimizer, partial(multistep_lambda, warmup_steps=w, milestones=[], gamma=1.0,
                                       warmup_start_factor=warmup_start_factor))


class PlateauScheduler:
    """ReduceLROnPlateau on the validation metric of downstream training: `step()` (called every
    iteration) does nothing; the trainer calls `step_metric(value)` after each validation."""

    needs_metric = True

    def __init__(self, optimizer, mode: str = "max", factor: float = 0.2, patience: int = 2, cooldown: int = 0,
                 min_lr: float = 0.0, threshold: float = 1e-4):
        self.optimizer = optimizer
        self.kwargs = dict(factor=factor, patience=patience, cooldown=cooldown, min_lr=min_lr, threshold=threshold)
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self.inner = ReduceLROnPlateau(self.optimizer, mode=mode, **self.kwargs)

    def step(self) -> None:
        pass

    def step_metric(self, value: float) -> None:
        self.inner.step(value)

    def state_dict(self) -> dict:
        return self.inner.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.inner.load_state_dict(state)


def plateau(optimizer, n_epochs: int = 0, steps_per_epoch: int = 0, factor: float = 0.2, patience: int = 2,
            cooldown: int = 0, min_lr: float = 0.0, threshold: float = 1e-4) -> PlateauScheduler:
    return PlateauScheduler(optimizer, factor=factor, patience=patience, cooldown=cooldown, min_lr=min_lr,
                            threshold=threshold)


def build_scheduler(scheduler_factory, optimizer, n_epochs: int, steps_per_epoch: int):
    """`scheduler_factory` is a Hydra partial of one of the functions above, or None (constant lr)."""
    if scheduler_factory is None:
        return constant_lr(optimizer)
    return scheduler_factory(optimizer, n_epochs=n_epochs, steps_per_epoch=steps_per_epoch)
