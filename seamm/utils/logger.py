"""Text logging (rank-aware) and optional Weights & Biases logging."""

import logging
import os
import time
from datetime import timedelta

LOGGER_NAME = "seamm"


class _Formatter(logging.Formatter):
    def __init__(self, rank: int):
        super().__init__()
        self.start_time = time.time()
        self.rank = rank

    def format(self, record):
        elapsed = timedelta(seconds=round(record.created - self.start_time))
        prefix = f"{record.levelname} - {time.strftime('%x %X')} - {elapsed}"
        if self.rank != 0:
            prefix += f" - rank {self.rank}"
        message = record.getMessage()
        if record.exc_info:
            message = message + "\n" + self.formatException(record.exc_info)
        return f"{prefix} - " + message.replace("\n", "\n" + " " * (len(prefix) + 3))


def init_logger(log_dir: str | None = None, rank: int = 0, name: str = LOGGER_NAME) -> logging.Logger:
    """Rank 0 logs INFO to the console and to `log_dir/train.log`; other ranks log WARNING and
    above to `log_dir/train.log-rank{r}` (created only if something is written)."""
    logger = logging.getLogger(name)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    logger.propagate = False
    fmt = _Formatter(rank)
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        fname = "train.log" if rank == 0 else f"train.log-rank{rank}"
        fh = logging.FileHandler(os.path.join(log_dir, fname), mode="a", delay=True)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    if rank == 0:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    return logging.getLogger(name)


class AverageMeter:
    """Running sum / count of a host-side scalar."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val, self.sum, self.count = 0.0, 0.0, 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def sec_to_hm(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}h{(t // 60) % 60:02d}m{t % 60:02d}s"


def format_scalars(scalars: dict, keys=None, fmt: str = "{:.4g}") -> str:
    keys = keys if keys is not None else sorted(scalars)
    return "  ".join(f"{k} {fmt.format(scalars[k])}" for k in keys if k in scalars)


class WandbLogger:
    """Thin wrapper around wandb, active on rank 0 only. Disabled (no-op) when wandb is missing."""

    def __init__(self, enabled: bool, rank: int = 0, project: str = "seamm", name: str | None = None,
                 run_id: str | None = None, config: dict | None = None, directory: str | None = None,
                 entity: str | None = None, tags: list | None = None, mode: str | None = None,
                 group: str | None = None, job_type: str | None = None):
        self.run = None
        self.run_id = run_id
        if not enabled or rank != 0:
            return
        try:
            import wandb
        except ImportError:
            get_logger().warning("wandb is not installed: wandb logging disabled")
            return
        self.run_id = run_id or wandb.util.generate_id()
        kwargs = dict(project=project, entity=entity, name=name, resume="allow", config=config, dir=directory,
                      tags=tags, mode=mode, group=group, job_type=job_type)
        try:
            self.run = wandb.init(id=self.run_id, **kwargs)
        except wandb.errors.CommError as e:
            # A resumed run whose wandb run was deleted continues in a new wandb run.
            if run_id is None or "deleted" not in str(e):
                raise
            get_logger().warning(f"wandb run {run_id} was deleted; logging to a new wandb run")
            self.run_id = wandb.util.generate_id()
            try:
                self.run = wandb.init(id=self.run_id, **kwargs)
            except Exception as e2:  # training must not die for logging: train.log keeps the metrics
                get_logger().warning(f"wandb could not start a new run ({e2}); wandb logging disabled")
                self.run, self.run_id = None, None

    @property
    def active(self) -> bool:
        return self.run is not None

    def log(self, data: dict, step: int | None = None) -> None:
        if self.run is not None:
            self.run.log({k: v for k, v in data.items() if isinstance(v, (int, float))}, step=step)

    def summary(self, data: dict) -> None:
        if self.run is not None:
            for k, v in data.items():
                if isinstance(v, (int, float)):
                    self.run.summary[k] = v

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None
