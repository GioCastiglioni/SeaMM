"""Precompute the season composites of GEO-Bench-2 PASTIS once (dataset=gb2_pastis_cached reads them).

Writes, per split, to <dest>/:
  <split>_optical.npy float32 [N, 10, 4, H, W], <split>_sar.npy float32 [N, 2, 4, H, W]   (slot order V, O, I, P)
  <split>_slot_optical.npy, <split>_slot_sar.npy int8 [N, 4]   (slot, or -1 for an empty season)
  <split>_target.npy uint8 [N, H, W], <split>_meta.npz (lat, lon, tortilla row)
The composites are configs/temporal/season_composite.yaml applied to the raw values; normalisation stays
a training op (median and mean commute with the per-band affine map). Each split ends with a check that
the full training preprocessing gives the same tensors from the cache as from the raw series.
Run it in a CPU job (scripts/gb2_cache.sbatch).
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from seamm.data.preprocessing import Preprocessor  # noqa: E402
from seamm.run import build_preprocessor  # noqa: E402

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
SENSORS = ("optical", "sar")
_W = {}


def load_cfg(dataset: str, extra=()):
    # seg_default: the same ops as pretrain_insitu (bands, normalisation, resize) and also a test split
    with initialize_config_dir(CONFIGS, version_base=None):
        return compose("pretrain", [f"dataset={dataset}", "preprocessing=seg_default", "temporal=season_composite",
                                    "model/fusion=vit_t", "model.input_bands=${dataset.bands}", *extra])


def _plain(c):
    return OmegaConf.to_container(c, resolve=True)


def _init(split):
    torch.set_num_threads(1)
    cfg = load_cfg("gb2_pastis")
    _W["ds"] = instantiate(cfg.dataset, split=split, _convert_="all")
    _W["pre"] = Preprocessor(ops=[], dataset_cfg=_plain(cfg.dataset), encoder_cfg=_plain(cfg.model), split=split,
                             seasons_cfg=_plain(cfg.seasons), extra_ops=_plain(cfg.temporal.ops), post_ops=[])


def _one(i):
    s = _W["pre"](_W["ds"][i])
    img, meta = s["image"], s["metadata"]
    return (i, {k: img[k].numpy().astype(np.float32) for k in SENSORS},
            {k: meta[k]["slot"].numpy().astype(np.int8) for k in SENSORS},
            s["target"].numpy().astype(np.uint8), float(meta["lat_deg"]), float(meta["lon_deg"]),
            int(_W["ds"].rows[i]))


def build_split(split: str, dest: str, workers: int, limit: int | None = None):
    cfg = load_cfg("gb2_pastis")
    ds = instantiate(cfg.dataset, split=split, _convert_="all")
    n = len(ds) if not limit else min(int(limit), len(ds))
    _init(split)
    _, img0, _, tgt0, *_ = _one(0)
    out = {k: np.lib.format.open_memmap(os.path.join(dest, f"{split}_{k}.npy"), "w+", np.float32, (n,) + img0[k].shape)
           for k in SENSORS}
    slots = {k: np.full((n, 4), -1, np.int8) for k in SENSORS}
    target = np.lib.format.open_memmap(os.path.join(dest, f"{split}_target.npy"), "w+", np.uint8, (n,) + tgt0.shape)
    lat, lon, row = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.int64)
    t0 = time.perf_counter()
    with get_context("fork").Pool(workers, initializer=_init, initargs=(split,)) as pool:
        for k, (i, img, slot, tgt, la, lo, r) in enumerate(pool.imap_unordered(_one, range(n), chunksize=4)):
            for s in SENSORS:
                out[s][i], slots[s][i] = img[s], slot[s]
            target[i], lat[i], lon[i], row[i] = tgt, la, lo, r
            if (k + 1) % 200 == 0 or k + 1 == n:
                print(f"  {split}: {k + 1}/{n} ({(k + 1) / (time.perf_counter() - t0):.1f} samples/s)", flush=True)
    for s in SENSORS:
        out[s].flush()
        np.save(os.path.join(dest, f"{split}_slot_{s}.npy"), slots[s])
    target.flush()
    np.savez(os.path.join(dest, f"{split}_meta.npz"), lat=lat, lon=lon, row=row)
    empty = {s: int((slots[s] < 0).sum()) for s in SENSORS}
    print(f"{split}: {n} samples, empty (sample, season) slots {empty}", flush=True)
    return n


def check_split(split: str, dest: str, n_check: int = 4) -> float:
    """Full training preprocessing (normalise, season composite, resize) from the raw series and from
    the cache: the tensors must match."""
    worst = 0.0
    outs, idx = {}, None
    for name in ("gb2_pastis_cached", "gb2_pastis"):
        cfg = load_cfg(name, [f"dataset.cache_root={dest}"] if name.endswith("cached") else [])
        ds = instantiate(cfg.dataset, split=split, _convert_="all")
        pre = build_preprocessor(cfg, split)
        if idx is None:  # sample i of the cache is sample i of the raw split
            idx = np.linspace(0, len(ds) - 1, min(n_check, len(ds))).astype(int)
        outs[name] = [pre(ds[int(i)]) for i in idx]
    for a, b in zip(outs["gb2_pastis"], outs["gb2_pastis_cached"]):
        for s in SENSORS:
            assert torch.equal(a["metadata"][s]["slot"], b["metadata"][s]["slot"]), (a["metadata"][s]["slot"], b["metadata"][s]["slot"])
            worst = max(worst, float((a["image"][s] - b["image"][s]).abs().max()))
        assert torch.equal(a["target"], b["target"])
    print(f"{split}: cache check on {n_check} samples, max |raw - cached| after preprocessing = {worst:.2e}", flush=True)
    if worst > 1e-4:
        raise RuntimeError(f"{split}: cached composites differ from the raw path ({worst})")
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.path.join(os.environ.get("SEAMM_DATA", os.path.expanduser("~/workspace/datasets")),
                                                 "geobench2", "pastis_composites"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=max(len(os.sched_getaffinity(0)) - 1, 1))
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples per split (a quick test)")
    ap.add_argument("--check-only", action="store_true", help="only compare an existing cache with the raw path")
    args = ap.parse_args(argv)
    os.makedirs(args.dest, exist_ok=True)
    sizes = {}
    for split in args.splits:
        if args.check_only:
            sizes[split] = int(np.load(os.path.join(args.dest, f"{split}_target.npy"), mmap_mode="r").shape[0])
        else:
            sizes[split] = build_split(split, args.dest, args.workers, args.limit)
        check_split(split, args.dest)
    with open(os.path.join(args.dest, "meta.json"), "w") as f:
        json.dump({"source": "GEO-Bench-2 PASTIS (aialliance/pastis), seamm.data.datasets.geobench2.GB2Pastis",
                   "temporal": "configs/temporal/season_composite.yaml", "slot_order": ["V", "O", "I", "P"],
                   "sizes": sizes}, f, indent=1)


if __name__ == "__main__":
    main()
