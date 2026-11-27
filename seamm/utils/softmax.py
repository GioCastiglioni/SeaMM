"""Softmax, log-softmax and cross-entropy without Softmax Collapse and Softmax Cancellation.

Barron, Gnanapragasam & Tschannen, "A Fix for Softmax and Cross-Entropy" (arXiv 2610.31642):
- Softmax Collapse: at a high-confidence margin (about 16.6 nats in fp32, 5.5 in bf16) the target /
  max-logit gradient 1 - q rounds to 0 while the other gradients stay > 0. Here the max (log-softmax)
  or target (cross-entropy) slot is excluded from the sum, so its gradient is exactly minus the sum
  of the others.
- Softmax Cancellation: the soft-target gradient q - p computed from two independently rounded
  softmaxes does not vanish at q = p. Here it is p * expm1(log(q / p)) with log(q / p) renormalised.

Implementation details:
- The log-softmax normaliser is log1p(sum of exp of the non-max shifted logits) (Maaz, arXiv
  2610.36427) and the hard-target loss is b + log1p(s + expm1(-b)) (paper, Eq. 7), instead of
  softplus(logsumexp(...)): logsumexp over an all -inf row (one class, a masked row [a, -inf, ...],
  or an overflowing shift) has a NaN backward.
- Weighted soft targets: the gradient of -sum_k w_k p_k log q_k is -w p + q sum(w p).
- Soft targets are normalised internally (loss and gradient scale with sum(p)), so targets that do
  not sum to 1 keep torch's value and gradient.
- Label smoothing with class weights and the "mean" reduction follow torch: normalised by the summed
  weights of the valid targets. A batch whose targets are all ignored gives 0 instead of torch's NaN,
  without a host sync.
- An implicit `dim` follows torch's legacy rule (0 for 0-, 1- and 3-D inputs, else 1).
- fp16 / bf16 inputs are computed in fp32 (the losses return fp32, like torch under autocast).
Gradients do not flow into soft targets (teacher probabilities or logits are treated as constants).
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torch import Tensor

LOW_PRECISION = (torch.float16, torch.bfloat16)


def _implicit_dim(name: str, ndim: int, stacklevel: int) -> int:
    warnings.warn(f"Implicit dimension choice for {name} has been deprecated. Change the call to include dim=X "
                  "as an argument.", stacklevel=stacklevel)
    return 0 if ndim in (0, 1, 3) else 1


def _upcast(x: Tensor) -> Tensor:
    return x.float() if x.dtype in LOW_PRECISION else x


def _log_softmax(x: Tensor, dim: int) -> Tensor:
    i_max = x.argmax(dim, keepdim=True)
    is_max = torch.zeros_like(x, dtype=torch.bool).scatter_(dim, i_max, True)
    shifted = torch.where(is_max, 0.0, x - x.gather(dim, i_max))
    rest = torch.where(is_max, 0.0, shifted.exp()).sum(dim, keepdim=True)
    return shifted - torch.log1p(rest)


def log_softmax(input: Tensor, dim: int | None = None, _stacklevel: int = 3,
                dtype: torch.dtype | None = None) -> Tensor:
    if dtype is not None:
        input = input.to(dtype)
    if dim is None:
        dim = _implicit_dim("log_softmax", input.ndim, _stacklevel)
    if input.ndim == 0:
        return input * 0.0
    if input.numel() == 0:
        return input.clone()
    return _log_softmax(_upcast(input), dim).to(input.dtype)


def softmax(input: Tensor, dim: int | None = None, _stacklevel: int = 3,
            dtype: torch.dtype | None = None) -> Tensor:
    if dim is None:
        dim = _implicit_dim("softmax", input.ndim, _stacklevel)
    return torch.exp(log_softmax(input, dim=dim, dtype=dtype))


def _hard_nll(x: Tensor, t: Tensor, dim: int) -> Tensor:
    """-log q_t with the target slot excluded from the sum (paper Eq. 7)."""
    t_idx = t.unsqueeze(dim)
    is_t = torch.zeros_like(x, dtype=torch.bool).scatter_(dim, t_idx, True)
    shifted = torch.where(is_t, 0.0, x - x.gather(dim, t_idx))
    b = shifted.amax(dim, keepdim=True).detach()  # >= 0: the target slot is 0
    rest = torch.where(is_t, 0.0, (shifted - b).exp()).sum(dim, keepdim=True)
    return (b + torch.log1p(rest + torch.expm1(-b))).squeeze(dim)


def _soft_grad(q: Tensor, p: Tensor, d: Tensor, dim: int, weight: Tensor | None) -> Tensor:
    """Gradient of -sum_k w_k p_k log q_k for a normalised p, from d = log(q / p) + const."""
    pos = p > 0
    d = torch.where(pos, d, 0.0)
    d = d - (p * d).sum(dim, keepdim=True)
    # Renormalise so that sum_{p>0} p exp(s) = sum_{p>0} q = 1 - q0 (q0: the mass of q where p = 0).
    q0 = torch.where(pos, 0.0, q).sum(dim, keepdim=True)
    s = d - torch.log1p(torch.clamp((p * torch.expm1(d)).sum(dim, keepdim=True), min=-1.0)) + torch.log1p(-q0)
    u = torch.where(pos & (s.abs() < 1.0), p * torch.expm1(s), q - p)  # q - p without cancellation
    if weight is None:
        g = u
    else:
        g = weight * u + q * ((weight * p).sum(dim, keepdim=True) - weight)
    return g - q * g.sum(dim, keepdim=True)


def _soft_ce(z: Tensor, target: Tensor, dim: int, weight: Tensor | None, label_smoothing: float,
             target_is_logits: bool) -> Tensor:
    K = z.shape[dim]
    log_q = _log_softmax(z, dim)
    q = log_q.exp()
    target = _upcast(target).detach()
    p = _log_softmax(target, dim).exp() if target_is_logits else target
    if label_smoothing > 0.0:  # on the raw target, as torch does
        p = (1.0 - label_smoothing) * p + label_smoothing / K
    d, scale = None, None
    if target_is_logits and label_smoothing == 0.0:
        d = z - target  # log(q / p) up to a constant, without rounding of either softmax
    if not target_is_logits:
        scale = p.sum(dim, keepdim=True)
        p = p / torch.where(scale > 0, scale, 1.0)
    if d is None:
        pos = p > 0
        d = log_q.detach() - torch.log(torch.where(pos, p, 1.0))
    w = None if weight is None else weight.view([-1 if i == dim % z.ndim else 1 for i in range(z.ndim)])
    pw = p if w is None else p * w
    loss = -(pw * log_q.detach()).sum(dim)
    g = _soft_grad(q.detach(), p, d.detach(), dim, w)
    if scale is not None:
        loss, g = loss * scale.squeeze(dim), g * scale
    return loss + (g * (z - z.detach())).sum(dim)


def cross_entropy(input: Tensor, target: Tensor, weight: Tensor | None = None, size_average=None,
                  ignore_index: int = -100, reduce=None, reduction: str = "mean", label_smoothing: float = 0.0,
                  target_is_logits: bool = False) -> Tensor:
    """Drop-in for F.cross_entropy (class dim 1, or 0 for an unbatched [K] input). Float targets of
    the input's shape are class probabilities (or teacher logits with target_is_logits=True)."""
    if size_average is not None or reduce is not None:
        reduction = "none" if reduce is False else ("sum" if size_average is False else "mean")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"{reduction} is not a valid value for reduction")
    x = _upcast(input)
    dim = 0 if x.ndim == 1 else 1
    K = x.shape[dim]
    weight = None if weight is None else weight.to(device=x.device, dtype=x.dtype)

    if target.shape == input.shape and target.is_floating_point():
        loss = _soft_ce(x, target, dim, weight, float(label_smoothing), target_is_logits)
        return loss if reduction == "none" else (loss.sum() if reduction == "sum" else loss.mean())

    valid = target != ignore_index
    t = torch.where(valid, target, torch.zeros_like(target))
    nll = _hard_nll(x, t, dim)
    w_t = torch.ones_like(nll) if weight is None else weight[t]
    loss = w_t * nll
    if label_smoothing > 0.0:
        log_q = _log_softmax(x, dim)
        smooth = -(log_q if weight is None else log_q * weight.view(
            [-1 if i == dim else 1 for i in range(x.ndim)])).sum(dim)
        loss = (1.0 - label_smoothing) * loss + (label_smoothing / K) * smooth
    loss = torch.where(valid, loss, 0.0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    denom = torch.where(valid, w_t, 0.0).sum()
    return loss.sum() / denom.clamp_min(torch.finfo(denom.dtype).tiny)


class Softmax(nn.Module):
    __constants__ = ["dim"]

    def __init__(self, dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, input: Tensor) -> Tensor:
        return softmax(input, self.dim, _stacklevel=5)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class LogSoftmax(nn.Module):
    __constants__ = ["dim"]

    def __init__(self, dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, input: Tensor) -> Tensor:
        return log_softmax(input, self.dim, _stacklevel=5)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class CrossEntropyLoss(nn.modules.loss._WeightedLoss):
    __constants__ = ["ignore_index", "reduction", "label_smoothing"]

    def __init__(self, weight: Tensor | None = None, size_average=None, ignore_index: int = -100, reduce=None,
                 reduction: str = "mean", label_smoothing: float = 0.0, target_is_logits: bool = False) -> None:
        super().__init__(weight, size_average, reduce, reduction)
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.target_is_logits = target_is_logits

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return cross_entropy(input, target, weight=self.weight, ignore_index=self.ignore_index,
                             reduction=self.reduction, label_smoothing=self.label_smoothing,
                             target_is_logits=self.target_is_logits)
