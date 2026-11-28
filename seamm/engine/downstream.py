"""Downstream training (segmentation, single-label and multilabel classification) and its losses.

The model is a decoder from seamm.decoders (`model(x) -> logits`), possibly DDP-wrapped.
Evaluation every `eval_interval` epochs keeps the best checkpoint by `best_metric`; `fit` ends with
a test of the best checkpoint (the last one when there is no validation) on the full test set.
With a frozen encoder only the trainable part of the model is checkpointed (disk quota).
Staged fine-tuning (finetune=true, unfreeze_at > 0): the encoder stays frozen for the first
`unfreeze_at` epochs (an epoch, or a fraction of n_epochs) and is trained with the decoder afterwards.
"""

import os
import time

import torch
import torch.nn as nn

from seamm.data.batch import to_model_input
from seamm.engine import checkpoint as ckpt
from seamm.engine.evaluator import align_logits, prepare_target
from seamm.engine.pretrainer import BaseTrainer
from seamm.utils.distributed import barrier, is_main_process
from seamm.utils.logger import format_scalars, sec_to_hm
from seamm.utils.softmax import cross_entropy, log_softmax
from seamm.utils.misc import autocast, has_padded_sampler, save_json, to_device

DEFAULT_BEST_METRIC = {"segmentation": "mIoU", "classification": "mAcc", "multilabel": "mF1"}


class CrossEntropyLoss(nn.Module):
    """Cross entropy averaged over non-ignored targets (weighted like torch's 'mean'); returns 0
    instead of NaN when every target of the batch is ignored, without a host sync. Uses
    seamm.utils.softmax.cross_entropy (no Softmax Collapse at high-confidence targets)."""

    def __init__(self, ignore_index: int = -100, label_smoothing: float = 0.0, weight: list | None = None):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float) if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return cross_entropy(logits.float(), target, weight=self.weight, ignore_index=self.ignore_index,
                             reduction="mean", label_smoothing=self.label_smoothing)


class FocalLoss(nn.Module):
    """Softmax focal loss (Lin et al.), averaged over non-ignored targets; the focusing weight
    (1 - p_t)^gamma keeps its gradient."""

    def __init__(self, gamma: float = 2.0, ignore_index: int = -100, weight: list | None = None):
        super().__init__()
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float) if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = log_softmax(logits.float(), dim=1)
        valid = target != self.ignore_index
        t = torch.where(valid, target, torch.zeros_like(target)).clamp(0, logits.shape[1] - 1)
        logpt = logp.gather(1, t.unsqueeze(1)).squeeze(1)
        loss = -((-torch.expm1(logpt)).clamp_min(0) ** self.gamma) * logpt  # 1 - p_t without cancellation
        w = valid.float()
        if self.weight is not None:
            w = w * self.weight[t]
        return (loss * w).sum() / w.sum().clamp_min(1e-12)


class DownstreamTrainer(BaseTrainer):
    """kind is taken from the evaluator. Loaders yield collated batches with
    `target`; evaluation and test loaders should use misc.ShardedEvalSampler (a padded
    DistributedSampler duplicates samples and is reported)."""

    def __init__(self, model, criterion, optimizer, lr_scheduler, train_loader, evaluator, val_loader=None,
                 test_loader=None, *, n_epochs: int, exp_dir: str, device, best_metric: str | None = None,
                 best_mode: str | None = None, save_frozen_encoder: bool = False,
                 wandb_metrics: list | None = None, unfreeze_at: float = 0, **kwargs):
        super().__init__(model, optimizer, lr_scheduler, train_loader, n_epochs=n_epochs, exp_dir=exp_dir,
                         device=device, **kwargs)
        self.criterion = criterion.to(self.device) if isinstance(criterion, nn.Module) else criterion
        self.evaluator = evaluator
        self.kind = evaluator.kind
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.best_metric = best_metric or DEFAULT_BEST_METRIC[self.kind]
        self.best_mode = best_mode or ("min" if self.best_metric == "loss" else "max")
        # Validation / test scalars sent to wandb (the loss always is); None = all.
        self.wandb_metrics = None if wandb_metrics is None else set(wandb_metrics) | {"loss"}
        self.frozen = not getattr(self.net, "finetune", True)
        self.save_full = save_frozen_encoder or not self.frozen
        u = float(unfreeze_at or 0)
        self.unfreeze_epoch = int(round(u * self.n_epochs)) if 0 < u < 1 else int(u)
        if self.unfreeze_epoch:
            if self.frozen:
                raise ValueError("unfreeze_at needs finetune=true")
            if self.world_size > 1:
                raise NotImplementedError("staged fine-tuning (unfreeze_at > 0) is single-process only")
        if getattr(self.lr_scheduler, "needs_metric", False):
            if val_loader is None or not self.eval_interval:
                raise ValueError("lr_scheduler=plateau needs a validation loader")
            self.lr_scheduler.set_mode(self.best_mode)
        for name, loader in (("val", val_loader), ("test", test_loader)):
            if loader is not None and has_padded_sampler(loader):
                self.logger.warning(f"the {name} loader uses a padded DistributedSampler: duplicated samples "
                                    f"will be scored; use seamm.utils.misc.ShardedEvalSampler")

    def model_state(self) -> dict:
        return self.net.state_dict() if self.save_full else ckpt.trainable_state_dict(self.net)

    def load_model_state(self, state: dict) -> None:
        ckpt.load_partial_state_dict(self.net, state["model"])

    def training_step(self, batch, epoch: int) -> dict:
        batch = to_device(batch, self.device)
        x = to_model_input(batch, self.device)
        target = prepare_target(batch["target"], self.kind)
        with autocast(self.device, self.dtype):
            logits = self.module(x)
        logits = align_logits(logits.float(), target, self.kind)
        return {"loss": self.criterion(logits, target)}

    def evaluate(self, loader) -> dict:
        return self.evaluator.evaluate(self.module, loader, self.device, criterion=self.criterion)

    def _improved(self, value) -> bool:
        if value is None or value != value:
            return False
        if self.best is None:
            return True
        return value < self.best["value"] if self.best_mode == "min" else value > self.best["value"]

    def _log_eval(self, split: str, metrics: dict, epoch: int | None = None) -> None:
        scalars = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        if is_main_process():
            where = f" after epoch {epoch}" if epoch is not None else ""
            self.logger.info(f"{split}{where}: " + format_scalars(scalars))
            for k in ("IoU", "F1", "AP"):
                if k in metrics:
                    self.logger.info(f"{split} per-class {k}: " + " ".join(f"{v:.2f}" for v in metrics[k]))
        if self.wandb is not None:
            self.wandb.log({f"{split}/{k}": v for k, v in scalars.items() if self._to_wandb(k)}, step=self.global_step)

    def _to_wandb(self, key: str) -> bool:
        return self.wandb_metrics is None or key in self.wandb_metrics

    def _set_stage(self, epoch: int) -> None:
        if not self.unfreeze_epoch:
            return
        frozen = epoch < self.unfreeze_epoch
        if frozen == self.net.finetune:
            self.net.set_encoder_frozen(frozen)
            if is_main_process():
                state = f"frozen until epoch {self.unfreeze_epoch}" if frozen else "unfrozen"
                self.logger.info(f"epoch {epoch}: encoder {state}")

    def fit(self) -> dict:
        self.maybe_resume()
        self.init_wandb()
        self.log_info(self.start_epoch)
        if self.frozen:
            self.logger.info("encoder frozen: checkpoints hold the trainable modules only")
        for epoch in range(self.start_epoch, self.n_epochs):
            t0 = time.time()
            self._set_stage(epoch)
            train_means = self.train_epoch(epoch)
            if is_main_process():
                self.logger.info(f"epoch {epoch} done in {sec_to_hm(time.time() - t0)}: " + format_scalars(train_means))
            last = epoch + 1 == self.n_epochs
            if self.val_loader is not None and self.eval_interval and ((epoch + 1) % self.eval_interval == 0 or last):
                metrics = self.evaluate(self.val_loader)
                self._log_eval("val", metrics, epoch)
                if getattr(self.lr_scheduler, "needs_metric", False):
                    self.lr_scheduler.step_metric(metrics[self.best_metric])
                if self._improved(metrics.get(self.best_metric)):
                    self.best = {"metric": self.best_metric, "value": metrics[self.best_metric], "epoch": epoch + 1}
                    self.save(ckpt.BEST, epoch + 1, with_optimizer=False)
                    if is_main_process():
                        self.logger.info(f"new best {self.best_metric} {self.best['value']:.3f}")
            self.save(ckpt.LAST, epoch + 1)
            if not last and self.should_stop_for_time(time.time() - t0):
                self.logger.info(f"stopping after epoch {epoch} (time budget); resume with resume=true")
                return {"best": self.best, "test": None, "stopped_early": True}
        test = self.test() if self.test_loader is not None else None
        if self.save_full and is_main_process() and os.path.exists(self.path(ckpt.LAST)):
            os.remove(self.path(ckpt.LAST))  # the run is complete: last.pth (with the optimizer) only served to resume it
        if self.wandb is not None:
            self.wandb.finish()
        return {"best": self.best, "test": test, "stopped_early": False}

    def test(self, checkpoint_path: str | None = None) -> dict:
        """Score `checkpoint_path` (default best.pth, else last.pth, else the current weights) on the
        test loader; writes test_metrics.json in the experiment directory."""
        path = checkpoint_path
        if path is None:
            path = next((self.path(n) for n in (ckpt.BEST, ckpt.LAST) if os.path.exists(self.path(n))), None)
        if path is not None:
            barrier()
            state = ckpt.load(path, map_location="cpu")
            self.load_model_state(state)
            source = f"{os.path.basename(path)} (epoch {state.get('epoch')})"
        else:
            source = "current weights"
        metrics = self.evaluate(self.test_loader)
        metrics["checkpoint"] = source
        if self.best is not None:
            metrics["val_best"] = self.best  # model selection uses this, not test
        self._log_eval("test", metrics)
        if is_main_process():
            save_json(self.path("test_metrics.json"), metrics)
        if self.wandb is not None:
            self.wandb.summary({f"test/{k}": v for k, v in metrics.items()
                                if isinstance(v, (int, float)) and self._to_wandb(k)})
        return metrics
