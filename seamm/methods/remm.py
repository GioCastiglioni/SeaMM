"""ReMMMethod: CR / Mix / ReMM pretraining on season subsets."""

import copy

import torch
import torch.nn as nn
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchvision.ops import roi_align

from seamm.data.batch import to_model_input
from seamm.methods.base import PretrainMethod, StepContext
from seamm.methods.masks import MaskSampler
from seamm.methods.remm_loss import RegularizedAlignmentLoss
from seamm.methods.views import SeasonalViews, undo_flips_rot
from seamm.utils.distributed import all_reduce_sum, is_dist

DENSE_DEFAULTS = {"weight": 0.0, "size": 7, "max_tokens": 256, "hidden_dim": 512, "out_dim": 128,
                  "sampling_ratio": 2}
_DENSE_SALT = 0x44454E53  # "DENS"


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (DictConfig, ListConfig)) else v


def _build(spec, cls):
    """Accept a built object, a Hydra node with _target_, or a dict of constructor kwargs."""
    if spec is None:
        return cls()
    if isinstance(spec, (dict, DictConfig)):
        if "_target_" in spec:
            from hydra.utils import instantiate
            return instantiate(spec)
        return cls(**_plain(spec))
    return spec


def _model_device(model: nn.Module, x: dict | None = None) -> torch.device:
    p = next(model.parameters(), None)
    if p is not None:
        return p.device
    return next(iter(x["image"].values())).device


def joint_token_grid(tokens: dict) -> torch.Tensor:
    """out="tokens" dict -> [B, D, h, w]: per-location mean over the present groups."""
    tok, present = tokens["tokens"], tokens["present"]
    h, w = tokens["grid"]
    B, G, L, D = tok.shape
    sub = L // (h * w)
    if sub * h * w != L:
        raise ValueError(f"{L} tokens per group do not tile a {h}x{w} grid")
    tok = tok.reshape(B, G, sub, h * w, D)
    m = present.to(tok.dtype)[:, :, None, None, None]
    count = (present.sum(1).clamp(min=1) * sub).to(tok.dtype)[:, None, None]
    joint = (tok * m).sum(dim=(1, 2)) / count
    return joint.transpose(1, 2).reshape(B, D, h, w)


def overlap_boxes(b1: torch.Tensor, b2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection of normalised xyxy boxes [B, 4] and a validity mask [B]."""
    ov = torch.cat([torch.maximum(b1[:, :2], b2[:, :2]), torch.minimum(b1[:, 2:], b2[:, 2:])], 1)
    valid = (ov[:, 2] > ov[:, 0]) & (ov[:, 3] > ov[:, 1])
    return ov, valid


def to_crop_frame(region: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """Express normalised image boxes `region` in the normalised frame of the crops `box`."""
    wh = (box[:, 2:] - box[:, :2]).repeat(1, 2)
    return (region - box[:, :2].repeat(1, 2)) / wh


class ReMMMethod(PretrainMethod):
    """Two views x K masks -> projector -> RegularizedAlignmentLoss, plus an optional dense term.

    loss / masks / views: built objects, Hydra nodes or kwargs dicts.
    dense: dict(weight, size, max_tokens, hidden_dim, out_dim, sampling_ratio). With weight > 0,
      the final fusion tokens of the full mask are averaged over groups per location, mapped back
      to the crop frame of each view, roi_align-ed over the overlap of the two crops to
      size x size, subsampled to max_tokens locations per rank, projected by a separate MLP and
      fed to a copy of the loss as a single embedding (positive = same location in the other view).
    """

    def __init__(self, loss=None, masks=None, views=None, dense=None, name: str = "remm"):
        super().__init__()
        self.name = name
        self.loss = _build(loss, RegularizedAlignmentLoss)
        self.masks = _build(masks, MaskSampler)
        self.views = _build(views, SeasonalViews)
        d = dict(DENSE_DEFAULTS)
        d.update(_plain(dense) or {})
        unknown = set(d) - set(DENSE_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown dense options {sorted(unknown)}")
        self.dense_cfg = d
        self.dense_weight = float(d["weight"])
        self.dense_proj = None
        self.dense_loss = None

    def setup(self, model: nn.Module) -> None:
        if self.dense_weight <= 0 or self.dense_proj is not None:
            return
        d = self.dense_cfg
        self.dense_proj = nn.Sequential(
            nn.Linear(model.width, d["hidden_dim"]), nn.BatchNorm1d(d["hidden_dim"]),
            nn.ReLU(inplace=True), nn.Linear(d["hidden_dim"], d["out_dim"]))
        self.dense_loss = copy.deepcopy(self.loss)
        if self.dense_loss.sigreg is not None:
            self.dense_loss.sigreg.reset_step()
        p = next(model.parameters(), None)
        if p is not None:
            self.dense_proj.to(p.device)
            self.dense_loss.to(p.device)

    def forward(self, model: nn.Module, batch: dict, ctx: StepContext) -> dict:
        x = batch if "frames" in batch else to_model_input(batch, _model_device(model, batch))
        group_names = getattr(model, "group_names", None)
        (v1, v2), (g1, g2) = self.views(x, ctx, size=getattr(model, "input_size", None),
                                        bands=getattr(model, "input_bands", None))
        masks, proto = self.masks(model.n_groups, ctx, group_names=group_names)
        masks = masks.to(next(iter(x["frames"].values())).device)

        if getattr(model, "reports_validity", False):
            z1, ok1 = model(v1, masks, out="pooled+valid")
            z2, ok2 = model(v2, masks, out="pooled+valid")
        else:  # every (mask, sample) counts as having data
            z1, z2 = model(v1, masks, out="pooled"), model(v2, masks, out="pooled")
            ok1 = ok2 = torch.ones(z1.shape[:2], dtype=torch.bool, device=z1.device)
        counts = torch.stack([ok1.sum(1), ok2.sum(1)])  # samples with data per (view, mask)
        if is_dist():
            counts = all_reduce_sum(counts)
        counts = counts.tolist()
        p1, ok1 = self._project(model, z1, ok1, counts[0])
        p2, ok2 = self._project(model, z2, ok2, counts[1])
        out = self.loss(aug1_embed=p1, aug2_embed=p2, prototype=proto,
                        weights=self.masks.weights_for(masks), valid1=ok1, valid2=ok2)

        loss = out["loss"]
        logs = {"loss_global": loss.detach(), "loss_align": out["loss_align"].detach(),
                "loss_reg": out["loss_reg"].detach(),
                "masks/valid_frac": torch.stack([torch.stack(ok1), torch.stack(ok2)]).float().mean()}
        for key in ("loss_reg_ns", "loss_reg_sigreg"):
            if key in out:
                logs[key] = out[key]
        for k, name in enumerate(self.masks.names(masks, group_names)):
            logs[f"align/{name}"] = out[f"align/{k}"]

        if self.dense_weight > 0:
            dense = self._dense(model, v1, v2, g1, g2, masks[proto:proto + 1], ctx)
            loss = loss + self.dense_weight * dense["loss"]
            logs["loss_dense"] = dense["loss"].detach()
            logs["dense/valid_frac"] = dense["valid_frac"]
        return {"loss": loss, **logs}

    @staticmethod
    def _project(model, z: torch.Tensor, valid: torch.Tensor, global_counts: list) -> tuple[list, list]:
        """Project each mask's valid rows only, so placeholders never enter the projector's BatchNorm.

        Masks with fewer than two valid samples in the global batch are dropped (BatchNorm needs two);
        the decision uses global counts, so every rank makes the same synchronised BatchNorm calls.
        Without synchronisation a rank also needs two local rows. Returns per mask [B, P] (zeros
        outside the valid rows) and the validity actually used."""
        head = getattr(model, "projector", None)
        synced = is_dist() and z.is_cuda and head is not None and any(isinstance(m, nn.SyncBatchNorm) for m in head.modules())
        out, kept = [], []
        for k in range(z.shape[0]):
            v = valid[k]
            n_local = int(v.sum())
            if model.training:
                use = global_counts[k] >= 2 and (synced or n_local >= 2)
            else:
                use = n_local >= 1
            if use:
                rows = v.nonzero().squeeze(1)
                q = model.project(z[k][rows])
                out.append(q.new_zeros(z.shape[1], q.shape[1]).index_copy(0, rows, q))
                kept.append(v)
            else:
                out.append(None)
                kept.append(torch.zeros_like(v))
        ref = next((q for q in out if q is not None), None)
        if ref is None:
            raise ValueError("no mask has two samples with data in this batch")
        return [q if q is not None else torch.zeros_like(ref) for q in out], kept

    def _dense(self, model, v1, v2, g1, g2, full_mask, ctx) -> dict:
        if self.dense_proj is None:
            raise RuntimeError("dense.weight > 0 needs setup(model) before training "
                               "(PretrainModule calls it)")
        d = self.dense_cfg
        S = int(d["size"])
        grids = []
        for v, g in ((v1, g1), (v2, g2)):
            t = model(v, full_mask, out="tokens")
            grids.append(undo_flips_rot(joint_token_grid(t), g))
        b1, b2 = g1["boxes"], g2["boxes"]
        ov, valid = overlap_boxes(b1, b2)
        valid_frac = valid.float().mean()
        if not bool(valid.any()):  # degenerate: keep the shapes equal across ranks
            ov, valid = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).expand_as(b1), torch.ones_like(valid)
            b1 = b2 = ov
        emb = []
        for grid, box in ((grids[0], b1), (grids[1], b2)):
            B, D, h, w = grid.shape
            local = to_crop_frame(ov, box) * torch.tensor([w, h, w, h], dtype=torch.float32)
            rois = torch.cat([torch.arange(B, dtype=torch.float32)[:, None], local], 1)
            r = roi_align(grid.float(), rois.to(grid.device), output_size=(S, S),
                          spatial_scale=1.0, sampling_ratio=int(d["sampling_ratio"]), aligned=True)
            emb.append(r[valid.to(grid.device)].permute(0, 2, 3, 1).reshape(-1, D))
        n, m = emb[0].shape[0], int(d["max_tokens"])
        g = ctx.generator(_DENSE_SALT, per_rank=True) if ctx is not None else torch.Generator()
        idx = (torch.randperm(n, generator=g)[:m] if n >= m
               else torch.randint(0, n, (m,), generator=g)).to(emb[0].device)
        q1 = self.dense_proj(emb[0][idx].to(grids[0].dtype))
        q2 = self.dense_proj(emb[1][idx].to(grids[1].dtype))
        out = self.dense_loss(aug1_embed=[q1], aug2_embed=[q2], prototype=0)
        return {"loss": out["loss"], "valid_frac": valid_frac}
