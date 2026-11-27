"""Measure what bounds pretraining: GPU memory/time per batch size, and SSL4EO streaming throughput.

  gpu:  synthetic SSL4EO-shaped batches (4 seasons, 224 px) through model + method with the
        pretraining config; forward + backward + AdamW step under bf16, for increasing batch sizes
        until OOM. Reports peak memory and median step time per batch size.
  data: the real SSL4EO web train stream (preprocessing included) through a DataLoader, for each
        number of workers; reports samples/s after warm-up and the RSS of the process tree.

Run on a compute node (debug QoS), e.g.:
  python tools/bench_pretrain.py gpu --batches 32 64 128 192 256 384 -- model/fusion=vit_t
  python tools/bench_pretrain.py data --workers 4 8 16 --batch 64 --seconds 120
Arguments after `--` are Hydra overrides of configs/pretrain.yaml.
"""

import argparse
import os
import statistics
import sys
import time

import psutil
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from seamm.methods.base import StepContext  # noqa: E402
from seamm.run import build_dataset, make_loader  # noqa: E402
from seamm.utils.distributed import cuda_allowed  # noqa: E402

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


def load_cfg(overrides):
    with initialize_config_dir(CONFIGS, version_base=None):
        return compose("pretrain", overrides=list(overrides))


def synthetic_batch(B, size, device):
    T = 4
    slot = torch.arange(T).repeat(B, 1)
    return {
        "image": {"optical": torch.randn(B, 12, T, size, size, device=device),
                  "sar": torch.randn(B, 2, T, size, size, device=device)},
        "metadata": {"optical": {"slot": slot.to(device), "doy": torch.rand(B, T, device=device)},
                     "sar": {"slot": slot.clone().to(device), "doy": torch.rand(B, T, device=device)},
                     "lat_deg": torch.zeros(B, device=device), "lon_deg": torch.zeros(B, device=device)},
        "target": torch.zeros(B, device=device),
    }


def bench_gpu(args, overrides):
    if not cuda_allowed():
        raise SystemExit("the GPU benchmark runs only inside a SLURM job (scripts/bench_debug.sbatch)")
    device = torch.device("cuda")
    cfg = load_cfg(overrides)
    print(f"model: stem={cfg.model.stem.name} fusion={cfg.model.fusion.preset} depth={cfg.model.fusion.depth} "
          f"sensor_fusion={cfg.model.sensor_fusion} masks={cfg.method.masks.strategy} "
          f"input={cfg.model.input_size}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB",
          flush=True)
    for B in args.batches:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = method = opt = batch = None
        try:
            model = instantiate(cfg.model, _convert_="all").to(device)
            method = instantiate(cfg.method, _convert_="all").to(device)
            if hasattr(method, "setup"):
                method.setup(model)
                method.to(device)
            params = [p for p in list(model.parameters()) + list(method.parameters()) if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-4)
            batch = synthetic_batch(B, int(cfg.model.input_size), device)
            times = []
            for step in range(args.steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = method(model, batch, StepContext(step=step, seed=0))
                out["loss"].backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            peak = torch.cuda.max_memory_allocated() / 2**30
            med = statistics.median(times[1:]) if len(times) > 1 else times[0]
            print(f"batch {B:4d}: peak {peak:6.1f} GiB  step {med:6.3f} s  ({B / med:7.1f} samples/s)", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"batch {B:4d}: OOM", flush=True)
            break
        finally:
            del model, method, opt, batch
            torch.cuda.empty_cache()


def tree_rss_gib():
    p = psutil.Process()
    total = p.memory_info().rss
    for c in p.children(recursive=True):
        try:
            total += c.memory_info().rss
        except psutil.Error:
            pass
    return total / 2**30


def bench_data(args, overrides):
    for workers in args.workers:
        cfg = load_cfg(list(overrides) + [f"batch_size={args.batch}", f"num_workers={workers}"])
        ds = build_dataset(cfg, "train")
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(0)
        loader = make_loader(cfg, ds, train=True)
        it = iter(loader)
        t_start = time.perf_counter()
        next(it)
        first = time.perf_counter() - t_start
        n, t0, peak_rss = 0, time.perf_counter(), 0.0
        while time.perf_counter() - t0 < args.seconds:
            next(it)
            n += args.batch
            peak_rss = max(peak_rss, tree_rss_gib())
        dt = time.perf_counter() - t0
        print(f"workers {workers:3d}: {n / dt:7.1f} samples/s  (first batch {first:5.1f} s, "
              f"{n} samples in {dt:5.0f} s)  peak RSS {peak_rss:6.1f} GiB", flush=True)
        del it, loader, ds


def main():
    argv = sys.argv[1:]
    overrides = []
    if "--" in argv:
        i = argv.index("--")
        argv, overrides = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gpu")
    g.add_argument("--batches", type=int, nargs="+", default=[32, 64, 128, 192, 256, 384, 512])
    g.add_argument("--steps", type=int, default=4)
    d = sub.add_parser("data")
    d.add_argument("--workers", type=int, nargs="+", default=[4, 8, 16])
    d.add_argument("--batch", type=int, default=64)
    d.add_argument("--seconds", type=float, default=120)
    args = ap.parse_args(argv)
    bench_gpu(args, overrides) if args.cmd == "gpu" else bench_data(args, overrides)


if __name__ == "__main__":
    main()
