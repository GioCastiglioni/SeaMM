"""Alignment + regularizer objective of CR / Mix / ReMM.

Cosine and mse alignments with the neg-samples family and its SIGReg composites. Notation, for K
embeddings (masks) per view and the prototype (full mask) p:

    L_align = 1/K sum_i 1/2 [ d(z1_i, z2_p) + d(z2_i, z1_p) ]       (mean over rows)
    L_NS    = 1/K sum_i 1/2 [ R(z1_i, z2_p) + R(z2_i, z1_p) ]       (log-KDE over a candidate set)
    loss    = L_align + reg_weight * L_reg

With `weights`, each 1/K sum becomes 1/K sum_i w_i (not normalised by sum w).
Composites: L_reg = 0.5 * ((1 - rho) * SIGReg + rho * NS); `split` gives NS the first half of the
coordinates and SIGReg the second half, `mix` gives both all coordinates. The alignment always
uses all coordinates.

Implementation notes:
- `pairwise="matmul"` (default) computes pairwise scores with matrix products; under mse it uses
  ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y on rows centred by a common (detached) offset, instead of
  materialising [N, N, D] tensors. `pairwise="broadcast"` is the direct computation.
- Everything runs in float32 with autocast disabled.
- SIGReg receives rows gathered from every rank and does not reduce them again
  (seamm.methods.sigreg, inputs_gathered=True).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig, OmegaConf

from seamm.methods.sigreg import SlicingUnivariateTest
from seamm.utils.distributed import all_gather_with_grad

ALIGNMENTS = ("cosine", "mse")
# name -> (drop_pos, cross_only)
NEG_SAMPLE_REGS = {
    "neg-samples": (False, False),
    "neg-samples-cross": (False, True),
    "neg-samples-dcl": (True, False),
    "neg-samples-dcl-cross": (True, True),
}
# name -> (mode, contrastive part); the gaussian part is always SIGReg
COMPOSITE_REGS = {
    "mix-sigreg-neg-samples": ("mix", "neg-samples"),
    "mix-sigreg-neg-samples-cross": ("mix", "neg-samples-cross"),
    "split-sigreg-neg-samples": ("split", "neg-samples"),
    "split-sigreg-neg-samples-cross": ("split", "neg-samples-cross"),
}
REGULARIZERS = tuple(NEG_SAMPLE_REGS) + tuple(COMPOSITE_REGS)


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (DictConfig, ListConfig)) else v


class RegularizedAlignmentLoss(nn.Module):
    INF = 1e8

    def __init__(self, alignment: str = "mse", regularizer: str = "split-sigreg-neg-samples",
                 reg_weight: float = 1.0, mix_rho: float = 0.95, temperature: float = 0.1,
                 num_slices: int = 4096, weights=None, stop_grad: bool = False,
                 pairwise: str = "matmul", sigreg_ref_rows: int | None = None):
        super().__init__()
        if alignment not in ALIGNMENTS:
            raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")
        if regularizer not in REGULARIZERS:
            raise ValueError(f"regularizer must be one of {REGULARIZERS}, got {regularizer!r}")
        if pairwise not in ("matmul", "broadcast"):
            raise ValueError(f"pairwise must be 'matmul' or 'broadcast', got {pairwise!r}")
        if regularizer in COMPOSITE_REGS:
            if alignment == "cosine":
                raise ValueError(f"{regularizer} needs an unnormalized alignment: a gaussian "
                                 "regularizer cannot be satisfied by unit vectors")
            if not 0.0 <= mix_rho <= 1.0:
                raise ValueError(f"mix_rho must lie in [0, 1], got {mix_rho}")
        self.alignment = alignment
        self.regularizer = regularizer
        self.reg_weight = float(reg_weight)
        self.mix_rho = float(mix_rho)
        self.temperature = float(temperature)
        self.weights = None if weights is None else [float(w) for w in _plain(weights)]
        self.stop_grad = bool(stop_grad)
        self.pairwise = pairwise
        # sigreg_ref_rows: the Epps-Pulley statistic grows with the number of rows (2 x masks x
        # global batch), so its pull relative to the InfoNCE term grows with them too. A fixed
        # reference count keeps the balance rho was calibrated at (ReMM Trifeatures: 2*3*64 = 384).
        self.sigreg = (SlicingUnivariateTest(num_slices=int(num_slices), inputs_gathered=True,
                                             ref_rows=sigreg_ref_rows)
                       if regularizer in COMPOSITE_REGS else None)

    @property
    def is_composite(self) -> bool:
        return self.regularizer in COMPOSITE_REGS

    def extra_repr(self) -> str:
        return (f"alignment={self.alignment}, regularizer={self.regularizer}, "
                f"reg_weight={self.reg_weight}, mix_rho={self.mix_rho}, "
                f"temperature={self.temperature}, pairwise={self.pairwise}")

    def _paired(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Distance d between matching rows (broadcasts): mse -> ||x-y||^2 / D, cosine -> -<x,y>/tau."""
        if self.alignment == "mse":
            return (x - y).square().mean(-1)
        return -(x * y).sum(-1) / self.temperature

    def _scores(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Pairwise scores s = -d, [N, D] x [M, D] -> [N, M]."""
        if self.pairwise == "broadcast":
            return -self._paired(x.unsqueeze(1), y.unsqueeze(0))
        if self.alignment == "cosine":
            return x @ y.T / self.temperature
        offset = torch.cat([x, y], dim=0).mean(0, keepdim=True).detach()
        x, y = x - offset, y - offset
        sq = x.square().sum(-1, keepdim=True) + y.square().sum(-1).unsqueeze(0) - 2.0 * (x @ y.T)
        return -sq / x.shape[-1]

    def _neg_samples(self, x: torch.Tensor, y: torch.Tensor, drop_pos: bool,
                     cross_only: bool) -> torch.Tensor:
        """Mean over the 2N anchors of log sum_{c in C(anchor)} exp(s(anchor, c)).

        Rows of x are anchors against {y_k} and {x_k, k != j}; rows of y symmetrically. The
        positive (same row index in the other set) is removed by drop_pos; cross_only removes the
        same-set candidates.
        """
        N = x.shape[0]
        s_xy = self._scores(x, y)
        if cross_only:
            if drop_pos:
                s_xy = s_xy - self.INF * torch.eye(N, device=x.device, dtype=s_xy.dtype)
            return torch.cat([torch.logsumexp(s_xy, dim=1), torch.logsumexp(s_xy, dim=0)]).mean()
        eye = torch.eye(N, device=x.device, dtype=s_xy.dtype)
        s_xx = self._scores(x, x) - self.INF * eye
        s_yy = self._scores(y, y) - self.INF * eye
        sim = torch.cat([torch.cat([s_xy, s_xx], dim=1), torch.cat([s_yy, s_xy.T], dim=1)], dim=0)
        if drop_pos:
            sim = sim - self.INF * torch.eye(2 * N, device=x.device, dtype=sim.dtype)
        return torch.logsumexp(sim, dim=1).mean()

    def _weights(self, weights, K: int, device) -> torch.Tensor | None:
        w = self.weights if weights is None else weights
        if w is None:
            return None
        w = torch.as_tensor(_plain(w), dtype=torch.float32, device=device).flatten()
        if w.numel() != K:
            raise ValueError(f"got {w.numel()} weights for {K} embeddings")
        return w

    @staticmethod
    def _reduce(vals: list[torch.Tensor], w: torch.Tensor | None) -> torch.Tensor:
        vals = torch.stack(vals)
        return (vals * w).mean() if w is not None else vals.mean()

    def forward(self, aug1_embed, aug2_embed, prototype: int = -1, weights=None) -> dict:
        """`aug1_embed`, `aug2_embed`: lists of K tensors [N, D] (one per mask, same order).

        `weights` (length K) overrides the constructor weights for this call. Returns loss,
        loss_align, loss_reg (with grad) and detached align/<i> per embedding, plus
        loss_reg_ns / loss_reg_sigreg for the composites.
        """
        z1, z2 = list(aug1_embed), list(aug2_embed)
        if len(z1) != len(z2) or not z1:
            raise ValueError("aug1_embed and aug2_embed must be non-empty lists of equal length")
        K, p = len(z1), int(prototype)
        device = z1[0].device
        with torch.autocast(device_type=device.type, enabled=False):
            z1 = [z.float() for z in z1]
            z2 = [z.float() for z in z2]
            if self.alignment == "cosine":
                z1 = [F.normalize(z, p=2, dim=-1) for z in z1]
                z2 = [F.normalize(z, p=2, dim=-1) for z in z2]
            z1 = [all_gather_with_grad(z) for z in z1]
            z2 = [all_gather_with_grad(z) for z in z2]
            w = self._weights(weights, K, device)

            tgt1 = z2[p].detach() if self.stop_grad else z2[p]
            tgt2 = z1[p].detach() if self.stop_grad else z1[p]
            align = [(self._paired(z1[i], tgt1).mean() + self._paired(z2[i], tgt2).mean()) / 2.0
                     for i in range(K)]
            loss_align = self._reduce(align, w)

            extras = {}
            if self.is_composite:
                mode, contrastive = COMPOSITE_REGS[self.regularizer]
                drop_pos, cross = NEG_SAMPLE_REGS[contrastive]
                D = z1[0].shape[-1]
                c_dims, g_dims = ((slice(0, D // 2), slice(D // 2, D)) if mode == "split"
                                  else (slice(None), slice(None)))
                regs = [(self._neg_samples(z1[i][..., c_dims], tgt1[..., c_dims], drop_pos, cross)
                         + self._neg_samples(z2[i][..., c_dims], tgt2[..., c_dims], drop_pos, cross))
                        / 2.0 for i in range(K)]
                reg_c = self._reduce(regs, w)
                reg_g = self.sigreg(torch.cat(z1 + z2, dim=0)[..., g_dims])
                loss_reg = 0.5 * ((1.0 - self.mix_rho) * reg_g + self.mix_rho * reg_c)
                extras = {"loss_reg_ns": reg_c.detach(), "loss_reg_sigreg": reg_g.detach()}
            else:
                drop_pos, cross = NEG_SAMPLE_REGS[self.regularizer]
                regs = [(self._neg_samples(z1[i], tgt1, drop_pos, cross)
                         + self._neg_samples(z2[i], tgt2, drop_pos, cross)) / 2.0
                        for i in range(K)]
                loss_reg = self._reduce(regs, w)

            loss = loss_align + self.reg_weight * loss_reg
        out = {"loss": loss, "loss_align": loss_align, "loss_reg": loss_reg, **extras}
        out.update({f"align/{i}": a.detach() for i, a in enumerate(align)})
        return out
