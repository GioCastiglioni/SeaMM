"""Downstream metrics and the evaluation loop.

Segmentation and classification use a confusion matrix indexed [target, pred]. Pixels whose
target equals `ignore_index` (or falls outside [0, num_classes)) are excluded; when
`ignore_index` is a class index (e.g. PASTIS void = 19) that class is also left out of the per-class
lists and the means, while predictions *of* that class on valid pixels still count as errors.
Class means are nan-means: a class with no target and no prediction is skipped. Metrics are in %.

Evaluation runs the unwrapped model (no DDP collectives per batch), so ranks may hold different
numbers of samples (ShardedEvalSampler, no duplicates); confusion matrices and losses are summed
across ranks and multilabel scores are gathered once at the end.

Segmentation images larger than `tile_size` (the encoder input) are scored with PANGAEA's sliding window:
ceil(H / tile) x ceil(W / tile) tiles evenly spaced from border to border, logits averaged where they overlap,
metrics at the full resolution.
"""

import math
import time

import torch
import torch.nn.functional as F

from seamm.data.batch import to_model_input
from seamm.utils.distributed import all_reduce_sum
from seamm.utils.misc import amp_dtype, autocast, gather_cat, to_device, unwrap

KINDS = ("segmentation", "classification", "multilabel")


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int,
                     ignore_index: int | None = None) -> torch.Tensor:
    """LongTensor[K, K] with cm[t, p] = number of elements with target t predicted as p."""
    pred, target = pred.reshape(-1).long(), target.reshape(-1).long()
    valid = (target >= 0) & (target < num_classes)
    if ignore_index is not None:
        valid &= target != ignore_index
    idx = target[valid] * num_classes + pred[valid].clamp(0, num_classes - 1)
    return torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def _kept_classes(k: int, ignore_index: int | None) -> torch.Tensor:
    keep = torch.ones(k, dtype=torch.bool)
    if ignore_index is not None and 0 <= ignore_index < k:
        keep[ignore_index] = False
    return keep


def _nanmean(x: torch.Tensor) -> float:
    x = x[~torch.isnan(x)]
    return float(x.mean()) if x.numel() else float("nan")


def segmentation_metrics(cm: torch.Tensor, ignore_index: int | None = None) -> dict:
    """mIoU (macro Jaccard over the classes kept, TerraTorch / GEO-Bench-2 "mIoU"), OA (pixel accuracy),
    mAcc (mean per-class accuracy = macro recall), macro F1 / precision, per-class IoU / F1."""
    cm = cm.double().cpu()
    tp = cm.diag()
    support = cm.sum(1)      # targets of each class
    predicted = cm.sum(0)    # predictions of each class (on valid pixels)
    union = support + predicted - tp
    iou = torch.where(union > 0, tp / union.clamp_min(1), torch.full_like(tp, float("nan")))
    denom = support + predicted
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.full_like(tp, float("nan")))
    precision = torch.where(predicted > 0, tp / predicted.clamp_min(1), torch.full_like(tp, float("nan")))
    recall = torch.where(support > 0, tp / support.clamp_min(1), torch.full_like(tp, float("nan")))
    keep = _kept_classes(cm.shape[0], ignore_index)
    total = cm.sum()
    oa = float(tp.sum() / total) if total > 0 else float("nan")
    return {
        "mIoU": 100 * _nanmean(iou[keep]),
        "mF1": 100 * _nanmean(f1[keep]),
        "OA": 100 * oa,
        "mPrecision": 100 * _nanmean(precision[keep]),
        "mRecall": 100 * _nanmean(recall[keep]),
        "mAcc": 100 * _nanmean(recall[keep]),
        "IoU": [100 * float(v) for v in iou[keep]],
        "F1": [100 * float(v) for v in f1[keep]],
        "classes": [int(i) for i in torch.nonzero(keep).flatten()],
    }


def classification_metrics(cm: torch.Tensor) -> dict:
    """top1 = OA (overall / micro accuracy, TerraTorch "Accuracy_Micro"), mAcc = mean per-class accuracy
    (balanced accuracy, TerraTorch "Accuracy" with average="macro"; equal to the macro recall), macro F1 /
    precision, Cohen's kappa."""
    cm = cm.double().cpu()
    tp = cm.diag()
    support, predicted = cm.sum(1), cm.sum(0)
    denom = support + predicted
    nan = torch.full_like(tp, float("nan"))
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), nan)
    precision = torch.where(predicted > 0, tp / predicted.clamp_min(1), nan)
    recall = torch.where(support > 0, tp / support.clamp_min(1), nan)
    total = cm.sum()
    oa = float(tp.sum() / total) if total > 0 else float("nan")
    pe = float((support * predicted).sum() / total ** 2) if total > 0 else float("nan")
    kappa = (oa - pe) / (1 - pe) if total > 0 and pe < 1 else float("nan")
    return {
        "top1": 100 * oa,
        "OA": 100 * oa,
        "mAcc": 100 * _nanmean(recall),
        "mF1": 100 * _nanmean(f1),
        "mPrecision": 100 * _nanmean(precision),
        "kappa": 100 * kappa,
        "F1": [100 * float(v) for v in f1],
        "Acc": [100 * float(v) for v in recall],
    }


def average_precision(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-class AP (step-wise area under the precision-recall curve, ties grouped as in
    sklearn.metrics.average_precision_score). scores, targets: [N, K]. NaN for classes without
    positives."""
    scores, targets = scores.double().cpu(), targets.double().cpu()
    out = torch.full((scores.shape[1],), float("nan"), dtype=torch.float64)
    for k in range(scores.shape[1]):
        t = targets[:, k]
        n_pos = t.sum()
        if n_pos <= 0:
            continue
        s, order = torch.sort(scores[:, k], descending=True, stable=True)
        t = t[order]
        tp, fp = torch.cumsum(t, 0), torch.cumsum(1 - t, 0)
        last = torch.cat([torch.nonzero(s[1:] != s[:-1]).flatten(), torch.tensor([s.numel() - 1])])
        tp, fp = tp[last], fp[last]
        precision = tp / (tp + fp)
        recall = tp / n_pos
        prev = torch.cat([torch.zeros(1, dtype=recall.dtype), recall[:-1]])
        out[k] = ((recall - prev) * precision).sum()
    return out


def roc_auc(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-class ROC AUC (Mann-Whitney U with average ranks for ties, as sklearn.metrics.roc_auc_score).
    scores, targets: [N, K]. NaN for classes with only positives or only negatives."""
    scores, targets = scores.double().cpu(), targets.double().cpu()
    out = torch.full((scores.shape[1],), float("nan"), dtype=torch.float64)
    for k in range(scores.shape[1]):
        t = targets[:, k] > 0.5
        n_pos, n_neg = int(t.sum()), int((~t).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        s, order = torch.sort(scores[:, k], stable=True)
        ranks = torch.empty_like(s)
        bounds = torch.cat([torch.tensor([0]), torch.nonzero(s[1:] != s[:-1]).flatten() + 1, torch.tensor([s.numel()])])
        for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            ranks[a:b] = 0.5 * (a + b - 1) + 1  # average rank of a tie group (1-based)
        r = torch.empty_like(ranks)
        r[order] = ranks
        out[k] = (r[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return out


def multilabel_metrics(scores: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict:
    """scores: probabilities [N, K]; targets: {0, 1} [N, K]. mAP / micro_mAP: macro / micro average
    precision (threshold-free, the usual BigEarthNet metrics); mF1 / mPrecision / mRecall / mAcc: macro over
    labels at `threshold` (TerraTorch's Multilabel_F1_Score etc., the F1 GEO-Bench-2 reports); micro_F1 /
    micro_Acc: micro averages; mAUROC: macro ROC AUC."""
    targets = (targets > 0.5).double().cpu()
    scores = scores.double().cpu()
    preds = (scores >= threshold).double()
    tp = (preds * targets).sum(0)
    fp = (preds * (1 - targets)).sum(0)
    fn = ((1 - preds) * targets).sum(0)
    tn = ((1 - preds) * (1 - targets)).sum(0)
    nan = torch.full_like(tp, float("nan"))
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), nan)
    precision = torch.where(tp + fp > 0, tp / (tp + fp).clamp_min(1), nan)
    recall = torch.where(tp + fn > 0, tp / (tp + fn).clamp_min(1), nan)
    acc = (tp + tn) / targets.shape[0] if targets.shape[0] else nan
    micro_denom = float(denom.sum())
    ap = average_precision(scores, targets)
    micro_ap = average_precision(scores.reshape(-1, 1), targets.reshape(-1, 1))[0]
    auc = roc_auc(scores, targets)
    return {
        "mAP": 100 * _nanmean(ap),
        "micro_mAP": 100 * float(micro_ap),
        "mF1": 100 * _nanmean(f1),
        "micro_F1": 100 * float(2 * tp.sum() / micro_denom) if micro_denom > 0 else float("nan"),
        "mPrecision": 100 * _nanmean(precision),
        "mRecall": 100 * _nanmean(recall),
        "mAcc": 100 * _nanmean(acc),
        "micro_Acc": 100 * float((tp.sum() + tn.sum()) / targets.numel()) if targets.numel() else float("nan"),
        "mAUROC": 100 * _nanmean(auc),
        "AP": [100 * float(v) for v in ap],
        "F1": [100 * float(v) for v in f1],
    }


def tile_origins(size: int, tile: int) -> list[int]:
    if size <= tile:
        return [0]
    return torch.linspace(0, size - tile, math.ceil(size / tile)).round().long().tolist()


def align_logits(logits: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    """Resize segmentation logits to the target grid when they differ."""
    if kind == "segmentation" and logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    return logits


def prepare_target(target: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "multilabel":
        return target.float()
    return target.long()


class Evaluator:
    """Evaluates a downstream model `model(x) -> logits` over a loader.

    kind: segmentation | classification | multilabel. Multi-class logits use argmax; a single
    segmentation logit channel is treated as binary (sigmoid > threshold).
    """

    def __init__(self, kind: str, num_classes: int, ignore_index: int | None = -1, threshold: float = 0.5,
                 precision: str = "bf16", max_steps: int | None = None, tile_size: int | None = None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind}")
        self.kind = kind
        self.num_classes = int(num_classes)
        self.ignore_index = ignore_index
        self.threshold = threshold
        self.precision = precision
        self.max_steps = max_steps
        self.tile_size = int(tile_size) if tile_size else None

    def _predict(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 1:
            return (torch.sigmoid(logits[:, 0]) > self.threshold).long()
        return logits.argmax(1)

    def _forward(self, net, x: dict) -> torch.Tensor:
        H, W = next(iter(x["frames"].values())).shape[-2:]
        t = self.tile_size
        if self.kind != "segmentation" or t is None or (H <= t and W <= t):
            return net(x)
        logits = count = None
        for i in tile_origins(H, t):
            for j in tile_origins(W, t):
                tile = dict(x, frames={s: f[..., i:i + t, j:j + t].contiguous() for s, f in x["frames"].items()})
                out = net(tile).float()
                if logits is None:
                    logits, count = out.new_zeros(*out.shape[:2], H, W), out.new_zeros(H, W)
                logits[..., i:i + t, j:j + t] += out
                count[i:i + t, j:j + t] += 1
        return logits / count

    @torch.no_grad()
    def evaluate(self, model, loader, device, criterion=None, max_steps: int | None = None) -> dict:
        t0 = time.time()
        net = unwrap(model)
        was_training = net.training
        net.eval()
        dtype = amp_dtype(device, self.precision)
        max_steps = max_steps if max_steps is not None else self.max_steps
        k = self.num_classes
        cm = torch.zeros(k, k, dtype=torch.long, device=device)
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        n = torch.zeros((), dtype=torch.float64, device=device)
        all_scores, all_targets = [], []
        for i, batch in enumerate(loader):
            if max_steps is not None and i >= max_steps:
                break
            batch = to_device(batch, device)
            x = to_model_input(batch, device)
            target = prepare_target(batch["target"], self.kind)
            with autocast(device, dtype):
                logits = self._forward(net, x)
            logits = align_logits(logits.float(), target, self.kind)
            bs = target.shape[0]
            if criterion is not None:
                loss_sum += criterion(logits, target).double() * bs
            n += bs
            if self.kind == "multilabel":
                all_scores.append(torch.sigmoid(logits))
                all_targets.append(target)
            else:
                cm += confusion_matrix(self._predict(logits), target, k, self.ignore_index)
        cm = all_reduce_sum(cm)
        loss_sum, n = all_reduce_sum(loss_sum), all_reduce_sum(n)
        if self.kind == "multilabel":
            scores = torch.cat(all_scores) if all_scores else torch.zeros(0, k, device=device)
            targets = torch.cat(all_targets) if all_targets else torch.zeros(0, k, device=device)
            metrics = multilabel_metrics(gather_cat(scores.float()), gather_cat(targets.float()), self.threshold)
        elif self.kind == "segmentation":
            metrics = segmentation_metrics(cm, self.ignore_index)
        else:
            metrics = classification_metrics(cm)
        metrics["n_samples"] = int(n)
        if criterion is not None:
            metrics["loss"] = float(loss_sum / n.clamp_min(1))
        metrics["time"] = time.time() - t0
        net.train(was_training)
        return metrics
