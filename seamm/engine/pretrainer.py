"""Training loops: a shared base and the method-agnostic pretraining loop.

Per step: move the batch, forward under autocast (bf16/fp16 on CUDA only, fp32 on CPU), backward
(GradScaler only for fp16), optional clipping (the pre-clip norm is logged), optimizer step,
per-iteration scheduler step, method hook. Scalars stay on the device and are all-reduced once per
`log_interval` steps; there are no per-step barriers or host syncs (except with nan_check='step').

nan_check: 'log' (default) flags non-finite losses on the device and raises on every rank at the
next log step, before any checkpoint is written; 'step' reads the gradient norm every step and
skips non-finite steps (raising after `max_skipped_steps` in a row); 'off' disables the guard.
"""

import os
import time

import torch
from omegaconf import DictConfig, OmegaConf

from seamm.engine import checkpoint as ckpt
from seamm.methods.base import StepContext
from seamm.utils.distributed import all_reduce_max, barrier, get_rank, get_world_size, is_main_process
from seamm.utils.logger import WandbLogger, format_scalars, get_logger, sec_to_hm
from seamm.utils.misc import (ScalarTracker, all_reduce_min, amp_dtype, autocast, backward_and_step,
                                 count_parameters, infer_steps_per_epoch, iterate_steps, make_grad_scaler,
                                 set_loader_epoch, to_device, trainable_params, unwrap)


def _plain_config(config):
    if isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    return config


class BaseTrainer:
    """Shared machinery: precision, optimisation step, logging, NaN guard, resume, wandb."""

    def __init__(self, module, optimizer, lr_scheduler, train_loader, *, n_epochs: int, exp_dir: str,
                 device, eval_interval: int = 1, log_interval: int = 50, precision: str = "bf16",
                 max_grad_norm: float | None = None, steps_per_epoch: int | None = None,
                 nan_check: str = "log", max_skipped_steps: int = 10, time_budget_hours: float | None = None,
                 use_wandb: bool = False, wandb_project: str = "seamm", wandb_name: str | None = None,
                 wandb_kwargs: dict | None = None, config: dict | None = None, resume: bool = False,
                 logger=None):
        if nan_check not in ("log", "step", "off"):
            raise ValueError(f"nan_check must be 'log', 'step' or 'off', got {nan_check}")
        self.module = module
        self.net = unwrap(module)
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_loader = train_loader
        self.n_epochs = int(n_epochs)
        self.exp_dir = str(exp_dir)
        self.device = torch.device(device)
        self.eval_interval = int(eval_interval or 0)
        self.log_interval = max(int(log_interval), 1)
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm else None
        self.nan_check = nan_check
        self.max_skipped_steps = max_skipped_steps
        self.time_budget = float(time_budget_hours) * 3600 if time_budget_hours else None
        self.use_wandb = bool(use_wandb)
        self.wandb_project, self.wandb_name = wandb_project, wandb_name
        self.wandb_kwargs = dict(wandb_kwargs or {})
        self.config = _plain_config(config)
        self.resume = bool(resume)
        self.logger = logger or get_logger()
        self.rank, self.world_size = get_rank(), get_world_size()
        self.dtype = amp_dtype(self.device, precision)
        self.scaler = make_grad_scaler(self.device, self.dtype)
        self.params = trainable_params(self.net)
        self.steps_per_epoch = infer_steps_per_epoch(train_loader, steps_per_epoch)
        self.start_epoch, self.global_step = 0, 0
        self.best = None
        self.wandb_id = None
        self.wandb = None
        self.window = ScalarTracker()
        self.epoch_scalars = ScalarTracker()
        self._skipped = 0
        self._t_start = time.time()
        os.makedirs(self.exp_dir, exist_ok=True)

    def training_step(self, batch, epoch: int) -> dict:
        raise NotImplementedError

    def after_step(self, epoch: int) -> None:
        pass

    def model_state(self) -> dict:
        return self.net.state_dict()

    def load_model_state(self, state: dict) -> None:
        self.net.load_state_dict(state["model"])

    def path(self, name: str) -> str:
        return os.path.join(self.exp_dir, name)

    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state(self, epoch: int, with_optimizer: bool = True) -> dict:
        return ckpt.make_state(
            model=self.model_state(), method=self.method_state(),
            optimizer=self.optimizer if with_optimizer else None,
            scheduler=self.lr_scheduler if with_optimizer else None,
            scaler=self.scaler if with_optimizer else None,
            epoch=epoch, global_step=self.global_step, best=self.best, wandb_id=self.wandb_id,
            config=self.config)

    def method_state(self):
        return None

    def save(self, name: str, epoch: int, with_optimizer: bool = True) -> None:
        if is_main_process():
            ckpt.atomic_save(self.state(epoch, with_optimizer), self.path(name))
        barrier()

    def maybe_resume(self) -> bool:
        if not self.resume:
            return False
        p = self.path(ckpt.LAST)
        if not os.path.exists(p):
            self.logger.info(f"resume=true but {p} does not exist: starting from scratch")
            return False
        state = ckpt.load(p, map_location="cpu")
        self.load_model_state(state)
        ckpt.restore_training_state(state, self.optimizer, self.lr_scheduler, self.scaler)
        self.start_epoch = int(state["epoch"])
        self.global_step = int(state["global_step"])
        self.best = state.get("best")
        self.wandb_id = state.get("wandb_id")
        self.logger.info(f"resumed from {p}: {self.start_epoch} epochs done, global step {self.global_step}, "
                         f"best {self.best}")
        return True

    def init_wandb(self) -> None:
        self.wandb = WandbLogger(self.use_wandb, self.rank, project=self.wandb_project,
                                 name=self.wandb_name or os.path.basename(os.path.normpath(self.exp_dir)),
                                 run_id=self.wandb_id, config=self.config, directory=self.exp_dir,
                                 **self.wandb_kwargs)
        if self.wandb.active:
            self.wandb_id = self.wandb.run_id

    def should_stop_for_time(self, epoch_seconds: float) -> bool:
        """True (on every rank) when another epoch would exceed time_budget_hours."""
        if self.time_budget is None:
            return False
        elapsed = time.time() - self._t_start
        flag = torch.tensor(float(elapsed + 1.1 * epoch_seconds > self.time_budget), device=self.device)
        return bool(all_reduce_max(flag).item() > 0)

    def _check_nonfinite(self, bad: bool, where: str) -> None:
        if bad and self.nan_check == "log":
            raise FloatingPointError(f"non-finite loss {where} (global step {self.global_step})")

    def log_info(self, epoch: int) -> None:
        self.logger.info(f"experiment dir {self.exp_dir}; world size {self.world_size}; device {self.device}; "
                         f"autocast {self.dtype}; grad scaler {self.scaler is not None}")
        self.logger.info(f"{count_parameters(self.net, True):,} trainable / {count_parameters(self.net):,} "
                         f"parameters; {self.steps_per_epoch} steps per epoch; epochs {epoch}..{self.n_epochs - 1}")

    def train_epoch(self, epoch: int) -> dict:
        set_loader_epoch(self.train_loader, epoch)
        self.module.train()
        self.window.reset()
        self.epoch_scalars.reset()
        n = self.steps_per_epoch
        t_window, data_time, steps_in_window = time.time(), 0.0, 0
        t_end = time.time()
        for i, batch in enumerate(iterate_steps(self.train_loader, n, self.logger)):
            data_time += time.time() - t_end
            log_now = (self.global_step + 1) % self.log_interval == 0 or i == n - 1
            out = self.training_step(batch, epoch)
            loss = out["loss"]
            if self.nan_check == "log":
                self.window.flag_nonfinite(loss)
            self.optimizer.zero_grad(set_to_none=True)
            norm, stepped = backward_and_step(loss, self.optimizer, self.params, self.scaler, self.max_grad_norm,
                                              need_norm=log_now, skip_nonfinite=self.nan_check == "step")
            self.lr_scheduler.step()
            self.global_step += 1
            steps_in_window += 1
            scalars = dict(out)
            if norm is not None:
                scalars["grad_norm"] = norm
            self.window.update(scalars)
            self.epoch_scalars.update(scalars)
            self.after_step(epoch)
            if self.nan_check == "step":
                self._skipped = 0 if stepped else self._skipped + 1
                if not stepped:
                    self.logger.warning(f"non-finite gradient norm at step {self.global_step}: step skipped")
                if self._skipped >= self.max_skipped_steps:
                    raise FloatingPointError(f"{self._skipped} consecutive non-finite steps")
            if log_now:
                means, bad = self.window.reduce(self.device)
                self._check_nonfinite(bad, f"in epoch {epoch} before step {i + 1}")
                dt = (time.time() - t_window) / max(steps_in_window, 1)
                self.log_train(epoch, i, means, dt, data_time / max(steps_in_window, 1))
                self.window.reset()
                t_window, data_time, steps_in_window = time.time(), 0.0, 0
            t_end = time.time()
        means, bad = self.epoch_scalars.reduce(self.device)
        self._check_nonfinite(bad, f"in epoch {epoch}")
        return means

    def log_train(self, epoch: int, i: int, means: dict, step_time: float, data_time: float) -> None:
        n = self.steps_per_epoch
        remaining = (self.n_epochs - epoch - 1) * n + (n - i - 1)
        mem = (f"mem {torch.cuda.max_memory_allocated(self.device) / 2 ** 30:.1f}G  "
               if self.device.type == "cuda" else "")
        if is_main_process():
            self.logger.info(f"epoch {epoch} [{i + 1}/{n}] step {self.global_step}  "
                             f"ETA {sec_to_hm(remaining * step_time)}  time {step_time:.3f}s data {data_time:.3f}s  "
                             f"{mem}lr {self.lr():.3e}  " + format_scalars(means))
        if self.wandb is not None:
            log = {f"train/{k}": v for k, v in means.items()}
            log.update({"train/lr": self.lr(), "train/step_time": step_time, "train/data_time": data_time,
                        "epoch": epoch + (i + 1) / n})
            self.wandb.log(log, step=self.global_step)


class Pretrainer(BaseTrainer):
    """Trains a PretrainModule (possibly DDP-wrapped): `module(batch, ctx) -> {"loss", **scalars}`.

    Validation runs every `eval_interval` epochs and after the last epoch on the unwrapped module,
    with ctx.train=False, ctx.step = batch index and the fixed `val_seed` (default: the run seed),
    under a forked RNG seeded identically each time and with the module's buffers restored
    afterwards, so validation losses are comparable across epochs and validation does not perturb
    training. The method may call collectives (global negatives): validation stops on every rank
    as soon as one rank runs out of batches, so ranks never wait on each other.
    Checkpoints: last.pth (full state, removed once the pretraining completes) and encoder.pth after every
    epoch, best.pth (lowest `best_metric` among the validation scalars; optimizer state only with
    save_optimizer_in_best).
    """

    def __init__(self, module, optimizer, lr_scheduler, train_loader, val_loader=None, *, n_epochs: int,
                 exp_dir: str, device, seed: int = 0, val_seed: int | None = None, val_steps: int | None = None,
                 best_metric: str = "loss", best_mode: str = "min", save_optimizer_in_best: bool = False,
                 keep_last: bool = False, **kwargs):
        super().__init__(module, optimizer, lr_scheduler, train_loader, n_epochs=n_epochs, exp_dir=exp_dir,
                         device=device, **kwargs)
        self.val_loader = val_loader
        self.seed = int(seed)
        self.val_seed = int(val_seed) if val_seed is not None else self.seed
        self.val_steps = val_steps
        self.best_metric = best_metric
        self.best_mode = best_mode
        self.save_optimizer_in_best = save_optimizer_in_best
        self.keep_last = bool(keep_last)
        self._ctx = None
        if not hasattr(self.net, "model") or not hasattr(self.net, "method"):
            raise TypeError("Pretrainer expects a PretrainModule (attributes .model and .method)")

    def model_state(self) -> dict:
        return self.net.model.state_dict()

    def method_state(self):
        return self.net.method.state_dict()

    def load_model_state(self, state: dict) -> None:
        self.net.model.load_state_dict(state["model"])
        if state.get("method") is not None:
            self.net.method.load_state_dict(state["method"])

    def context(self, step: int, epoch: int, train: bool) -> StepContext:
        return StepContext(step=step, epoch=epoch, train=train, seed=self.seed if train else self.val_seed,
                           rank=self.rank, world_size=self.world_size)

    def training_step(self, batch, epoch: int) -> dict:
        self._ctx = self.context(self.global_step, epoch, True)
        batch = to_device(batch, self.device)
        with autocast(self.device, self.dtype):
            return self.module(batch, self._ctx)

    def after_step(self, epoch: int) -> None:
        self.net.method.on_step_end(self.net.model, self._ctx)

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        net = self.net
        net.eval()
        buffers = {k: v.detach().clone() for k, v in net.named_buffers()}
        tracker = ScalarTracker()
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.val_seed + self.rank)
            it = iter(self.val_loader)
            i = 0
            while self.val_steps is None or i < self.val_steps:
                try:
                    batch, has = next(it), 1.0
                except StopIteration:
                    batch, has = None, 0.0
                if self.world_size > 1:
                    has = float(all_reduce_min(torch.tensor(has, device=self.device)).item())
                if not has:
                    break
                ctx = self.context(i, epoch, False)
                with autocast(self.device, self.dtype):
                    out = net(to_device(batch, self.device), ctx)
                tracker.update(out)
                i += 1
        for k, v in net.named_buffers():
            v.copy_(buffers[k])
        net.train()
        means, _ = tracker.reduce(self.device)
        means["n_batches"] = i
        return means

    def _improved(self, value) -> bool:
        if value is None or value != value:
            return False
        if self.best is None:
            return True
        return value < self.best["value"] if self.best_mode == "min" else value > self.best["value"]

    def fit(self) -> dict:
        self.maybe_resume()
        self.init_wandb()
        self.log_info(self.start_epoch)
        val = None
        stopped = False
        for epoch in range(self.start_epoch, self.n_epochs):
            t0 = time.time()
            self.net.method.on_epoch_start(epoch, self.n_epochs)
            train_means = self.train_epoch(epoch)
            if is_main_process():
                self.logger.info(f"epoch {epoch} done in {sec_to_hm(time.time() - t0)}: " + format_scalars(train_means))
            if self.wandb is not None:
                self.wandb.log({f"train_epoch/{k}": v for k, v in train_means.items()}, step=self.global_step)
            last = epoch + 1 == self.n_epochs
            if self.val_loader is not None and self.eval_interval and ((epoch + 1) % self.eval_interval == 0 or last):
                val = self.validate(epoch)
                if is_main_process():
                    self.logger.info(f"validation after epoch {epoch}: " + format_scalars(val))
                if self.wandb is not None:
                    self.wandb.log({f"val/{k}": v for k, v in val.items()}, step=self.global_step)
                if self._improved(val.get(self.best_metric)):
                    self.best = {"metric": self.best_metric, "value": val[self.best_metric], "epoch": epoch + 1}
                    self.save(ckpt.BEST, epoch + 1, with_optimizer=self.save_optimizer_in_best)
            self.save(ckpt.LAST, epoch + 1)
            if is_main_process():
                ckpt.save_encoder(self.model_state(), self.config, self.path(ckpt.ENCODER), sync=False)
            stopped = not last and self.should_stop_for_time(time.time() - t0)
            if stopped:
                self.logger.info(f"stopping after epoch {epoch}: the next epoch would exceed the time budget; "
                                 f"resume with resume=true")
                break
        if not stopped and is_main_process():
            open(self.path(ckpt.COMPLETED), "w").close()  # the launchers fine-tune only completed pretrainings
            if not self.keep_last and os.path.exists(self.path(ckpt.LAST)):
                os.remove(self.path(ckpt.LAST))  # downstream reads encoder.pth; last.pth only served to resume
        if self.wandb is not None:
            if self.best is not None:
                self.wandb.summary({f"best/{self.best['metric']}": self.best["value"]})
            self.wandb.finish()
        return {"best": self.best, "val": val, "global_step": self.global_step, "stopped_early": stopped}
