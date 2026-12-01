"""Single entry point for pretraining and downstream training.

    python -m seamm.run --config-name=pretrain [overrides]            # one process, CPU or 1 GPU
    torchrun --nproc_per_node=N -m seamm.run --config-name=train ...  # DDP

`task.kind` selects the path: `pretrain` builds a PretrainModule (model + method) and the
Pretrainer; `segmentation | classification | multilabel` builds the encoder (optionally loading a
pretrained encoder.pth), the decoder and the DownstreamTrainer. `run(cfg)` is the same logic
without Hydra's decorator, so tests can call it on a composed config.
"""

from __future__ import annotations

import copy
import os
import sys
import time

import hydra
import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import Dataset, IterableDataset

from seamm.data.collate import collate_sits
from seamm.engine import checkpoint as ckpt
from seamm.engine.optim import build_optimizer, build_scheduler
from seamm.methods.base import PretrainModule
from seamm.utils.distributed import DistInfo, broadcast_object, cuda_allowed, init_distributed, is_main_process
from seamm.utils.logger import init_logger
from seamm.utils.misc import build_loader, count_parameters, seed_everything

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


class TransformedDataset(Dataset):
    """Applies a per-sample transform to a map-style dataset that has no `set_transform` hook."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        return self.transform(self.dataset[i])

    def __getattr__(self, name):
        if name in ("dataset", "transform"):
            raise AttributeError(name)
        return getattr(self.dataset, name)


def _plain(node):
    return OmegaConf.to_container(node, resolve=True) if isinstance(node, DictConfig) else node


def build_preprocessor(cfg: DictConfig, split: str):
    pre = cfg.preprocessing.get(split)
    if pre is None:
        raise KeyError(f"preprocessing={cfg.preprocessing} has no '{split}' split")
    temporal = cfg.get("temporal")
    extra = OmegaConf.to_container(temporal.ops, resolve=True) if temporal is not None and temporal.get("ops") else []
    return instantiate(pre, dataset_cfg=_plain(cfg.dataset), encoder_cfg=_plain(cfg.model),
                       seasons_cfg=_plain(cfg.get("seasons")), extra_ops=extra, _recursive_=False)


def build_dataset(cfg: DictConfig, split: str):
    """Instantiate `cfg.dataset` for `split` and attach the split's Preprocessor."""
    ds = instantiate(cfg.dataset, split=split, _convert_="all")
    pre = build_preprocessor(cfg, split)
    if hasattr(ds, "set_transform"):
        ds.set_transform(pre)
        return ds
    if isinstance(ds, IterableDataset):
        raise TypeError(f"{type(ds).__name__} is iterable and has no set_transform hook")
    return TransformedDataset(ds, pre)


def make_loader(cfg: DictConfig, ds, train: bool, drop_last: bool | None = None):
    bs = cfg.batch_size if train else cfg.get("val_batch_size") or cfg.batch_size
    workers = cfg.num_workers if train else cfg.get("val_num_workers", cfg.num_workers)
    return build_loader(ds, batch_size=int(bs), train=train, num_workers=int(workers), collate_fn=collate_sits,
                        seed=int(cfg.seed), drop_last=drop_last, prefetch_factor=cfg.get("prefetch_factor"))


def steps_per_epoch(cfg: DictConfig, ds, loader) -> int:
    fixed = cfg.task.trainer.get("steps_per_epoch")
    if fixed:
        return int(fixed)
    if hasattr(ds, "batches_per_epoch"):
        return int(ds.batches_per_epoch(int(cfg.batch_size), int(cfg.num_workers), drop_last=True))
    return len(loader)


def _choice(choices: dict | None, key: str):
    return (choices or {}).get(key)


def experiment_name(cfg: DictConfig, choices: dict | None = None, timestamp: str | None = None) -> str:
    """<timestamp>_<method>_<model>_<dataset> (pretraining) or <timestamp>_<decoder>-<temporal>_<model>_<dataset>."""
    ts = timestamp or time.strftime("%Y%m%d_%H%M%S")
    model = _choice(choices, "model") or str(cfg.model.get("_target_", "model")).rsplit(".", 1)[-1].lower()
    parts = [_choice(choices, "model/stem") or (cfg.model.get("stem") or {}).get("name"),
             _choice(choices, "model/fusion") or (cfg.model.get("fusion") or {}).get("preset")]
    if "stem" in cfg.model:
        model = "-".join([model] + [str(p) for p in parts if p])
    dataset = cfg.dataset.get("dataset_name") or _choice(choices, "dataset") or "data"
    if cfg.task.kind == "pretrain":
        what = cfg.method.get("name") or _choice(choices, "method") or "method"
    else:
        dec = _choice(choices, "decoder") or str(cfg.decoder.get("_target_", "decoder")).rsplit(".", 1)[-1].lower()
        what = f"{dec}-{_choice(choices, 'temporal') or 'temporal'}"
    return "_".join(str(p).replace("/", "-") for p in (ts, what, model, dataset))


def setup_experiment(cfg: DictConfig, choices: dict | None = None) -> str:
    """Resolve the experiment directory once on rank 0 and share it with every rank."""
    exp_dir = None
    if is_main_process():
        if cfg.get("exp_dir"):
            exp_dir = str(cfg.exp_dir)
        else:
            name = cfg.get("exp_name") or experiment_name(cfg, choices)
            exp_dir = os.path.join(str(cfg.paths.output_root), name)
        # An explicit exp_dir that does not exist yet starts a new run (the trainer finds no last.pth);
        # a generated name never matches an earlier run, so resuming needs exp_dir.
        if cfg.get("resume") and not cfg.get("exp_dir") and not os.path.isdir(exp_dir):
            raise FileNotFoundError(f"resume=true needs exp_dir=<existing run>; {exp_dir} does not exist")
        os.makedirs(exp_dir, exist_ok=True)
        fname = "config.yaml" if not os.path.exists(os.path.join(exp_dir, "config.yaml")) else "config_resume.yaml"
        with open(os.path.join(exp_dir, fname), "w") as f:
            f.write(OmegaConf.to_yaml(cfg, resolve=True))
    return broadcast_object(exp_dir)


def resolve_device(cfg: DictConfig, info: DistInfo) -> torch.device:
    want = str(cfg.get("device", "auto"))
    if want == "auto":
        return info.device
    if want == "cpu":
        return torch.device("cpu")
    if want.startswith("cuda"):
        if not cuda_allowed():
            raise RuntimeError("device=cuda needs a SLURM job with GPUs (or SEAMM_ALLOW_CUDA=1 off-cluster)")
        return info.device if info.device.type == "cuda" else torch.device("cuda", 0)
    raise ValueError(f"device must be auto, cpu or cuda, got {want}")


class _LocalBatchNorm(_BatchNorm):
    """BatchNorm without input-dimension check; replaces SyncBatchNorm for CPU DDP (tests only)."""

    def _check_input_dim(self, x):
        pass


def wrap_ddp(module: nn.Module, cfg: DictConfig, device: torch.device, world_size: int) -> nn.Module:
    if world_size <= 1:
        return module
    ddp = cfg.get("ddp") or {}
    if device.type == "cuda":
        if ddp.get("sync_bn", False):
            module = nn.SyncBatchNorm.convert_sync_batchnorm(module)
    else:
        # DDP refuses SyncBatchNorm on CPU: fall back to per-rank statistics (same state-dict keys).
        for m in module.modules():
            if isinstance(m, nn.SyncBatchNorm):
                m.__class__ = _LocalBatchNorm
    if not any(p.requires_grad for p in module.parameters()):
        return module
    return nn.parallel.DistributedDataParallel(
        module, device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=bool(ddp.get("find_unused_parameters", False)))


def build_pretraining(cfg: DictConfig, device, world_size: int, exp_dir: str, logger):
    train_ds = build_dataset(cfg, "train")
    train_loader = make_loader(cfg, train_ds, train=True)
    val_loader = None
    if cfg.get("val", True) and "val" in cfg.preprocessing:
        val_ds = build_dataset(cfg, "val")
        # The loss gathers embeddings across ranks: validation batches must have equal shapes.
        val_loader = make_loader(cfg, val_ds, train=False, drop_last=True)
    steps = steps_per_epoch(cfg, train_ds, train_loader)

    model = instantiate(cfg.model, _convert_="all")
    if cfg.get("init_checkpoint"):
        model.load_pretrained(str(cfg.init_checkpoint), logger=logger)
    method = instantiate(cfg.method, _convert_="all")
    module = PretrainModule(model, method).to(device)
    logger.info(f"model {type(model).__name__}: {count_parameters(model):,} parameters; "
                f"method {type(method).__name__}: {count_parameters(method):,} parameters")
    optimizer = build_optimizer(instantiate(cfg.optimizer), module)
    module = wrap_ddp(module, cfg, device, world_size)
    scheduler = build_scheduler(instantiate(cfg.lr_scheduler), optimizer, int(cfg.task.trainer.n_epochs), steps)
    if getattr(scheduler, "needs_metric", False):
        raise ValueError("lr_scheduler=plateau is for downstream training")
    trainer = instantiate(cfg.task.trainer)(
        module=module, optimizer=optimizer, lr_scheduler=scheduler, train_loader=train_loader,
        val_loader=val_loader, exp_dir=exp_dir, device=device, steps_per_epoch=steps, config=cfg,
        resume=bool(cfg.get("resume", False)), logger=logger)
    return trainer


def _model_config_diff(saved: dict | None, current: dict) -> list[str]:
    if not isinstance(saved, dict) or not isinstance(saved.get("model"), dict):
        return []
    old = dict(saved["model"])
    keys = sorted((set(old) | set(current)) - {"projector", "defaults"})
    return [k for k in keys if old.get(k) != current.get(k)]


def build_encoder(cfg: DictConfig, logger):
    model_cfg = copy.deepcopy(cfg.model)
    if "projector" in model_cfg:
        with open_dict(model_cfg):
            model_cfg.projector = None
    encoder = instantiate(model_cfg, _convert_="all")
    path = cfg.get("pretrained")
    if path:
        path = str(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"pretrained checkpoint {path} does not exist")
        summary = encoder.load_pretrained(path, logger=logger)
        saved = ckpt.load(path).get("config")
        diff = _model_config_diff(saved, _plain(model_cfg))
        if diff:
            logger.warning(f"model config differs from the pretraining one in {diff}: check the overrides")
        n_bad = len(summary.get("missing", [])) + len(summary.get("shape_mismatch", []))
        if n_bad:
            logger.warning(f"pretrained encoder: {n_bad} tensors not loaded (missing or shape mismatch)")
    elif getattr(encoder, "weights_loaded", False):
        logger.info(f"encoder weights loaded from {encoder.weights}")
    else:
        logger.warning("pretrained=null: the encoder is randomly initialised")
    return encoder


def build_downstream(cfg: DictConfig, device, world_size: int, exp_dir: str, logger):
    train_ds = build_dataset(cfg, "train")
    train_loader = make_loader(cfg, train_ds, train=True)
    val_loader = make_loader(cfg, build_dataset(cfg, "val"), train=False) if cfg.get("val", True) else None
    test_loader = make_loader(cfg, build_dataset(cfg, "test"), train=False) if cfg.get("test", True) else None
    steps = steps_per_epoch(cfg, train_ds, train_loader)

    encoder = build_encoder(cfg, logger)
    model = instantiate(cfg.decoder, encoder=encoder, _convert_="all").to(device)
    criterion = instantiate(cfg.criterion)
    optimizer = build_optimizer(instantiate(cfg.optimizer), model,
                                encoder_lr_scale=float(cfg.task.get("encoder_lr_scale", 1.0)))
    model = wrap_ddp(model, cfg, device, world_size)
    scheduler = build_scheduler(instantiate(cfg.lr_scheduler), optimizer, int(cfg.task.trainer.n_epochs), steps)
    evaluator = instantiate(cfg.task.evaluator)
    trainer = instantiate(cfg.task.trainer)(
        model=model, criterion=criterion, optimizer=optimizer, lr_scheduler=scheduler, train_loader=train_loader,
        evaluator=evaluator, val_loader=val_loader, test_loader=test_loader, exp_dir=exp_dir, device=device,
        steps_per_epoch=steps, config=cfg, resume=bool(cfg.get("resume", False)), logger=logger,
        unfreeze_at=float(cfg.get("unfreeze_at") or 0))
    return trainer


def run(cfg: DictConfig, choices: dict | None = None) -> dict:
    info = init_distributed(int((cfg.get("ddp") or {}).get("timeout_minutes", 30)),
                            cpu=str(cfg.get("device", "auto")) == "cpu")
    device = resolve_device(cfg, info)
    seed_everything(int(cfg.seed) + info.rank, bool(cfg.get("deterministic", False)))
    exp_dir = setup_experiment(cfg, choices)
    logger = init_logger(exp_dir, info.rank)
    logger.info(f"task {cfg.task.kind}; experiment {exp_dir}; rank {info.rank}/{info.world_size}; device {device}")
    if cfg.task.kind == "pretrain":
        trainer = build_pretraining(cfg, device, info.world_size, exp_dir, logger)
    else:
        trainer = build_downstream(cfg, device, info.world_size, exp_dir, logger)
    result = trainer.fit()
    result["exp_dir"] = exp_dir
    return result


EXIT_STOPPED = 3  # the run stopped at task.trainer.time_budget_hours: rerun it with resume=true


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="pretrain")
def main(cfg: DictConfig) -> None:
    from hydra.core.hydra_config import HydraConfig
    choices = OmegaConf.to_container(HydraConfig.get().runtime.choices)
    try:
        result = run(cfg, choices)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if result.get("stopped_early"):
        sys.exit(EXIT_STOPPED)


if __name__ == "__main__":
    main()
