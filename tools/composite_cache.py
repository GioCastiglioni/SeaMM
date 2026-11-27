"""Precompute the season composites of a series dataset once; its `<name>_cached` config reads them
(seamm.data.datasets.composites.SeasonComposites).

Writes, per split, to <dest>/: <split>_<sensor>.npy float32 [N, C, 4, H, W] (slot order V, O, I, P),
<split>_slot_<sensor>.npy int8 [N, 4] (-1 = empty season), <split>_days_<sensor>.npy int64 [N, 4] (each
composite dated at the circular-mean day of year of its frames, in the year of their mean date, so the
seasons are assigned again identically; a plain mean date would land mid-year for a Dec + Jan season),
<split>_target.npy int16 [N, H, W] and <split>_meta.npz (lat, lon). The composites are
configs/temporal/season_composite.yaml applied to the raw values; normalisation stays a training op (the
composites commute with the per-band affine map). Each split ends with a check that the full training
preprocessing gives the same tensors from the cache as from the raw series. The cache goes to the
cache_root of the <dataset>_cached config unless --dest is given. Run it in a CPU job
(scripts/composite_cache.sbatch):
  python tools/composite_cache.py --dataset croptype_ss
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

from seamm.constants import DAYS_PER_YEAR  # noqa: E402
from seamm.data.preprocessing import Preprocessor  # noqa: E402
from seamm.run import build_preprocessor  # noqa: E402

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
_W = {}


def load_cfg(dataset: str, extra=()):
    # seg_default: the same ops as pretrain_insitu (bands, normalisation, resize) and also a test split
    with initialize_config_dir(CONFIGS, version_base=None):
        return compose("pretrain", [f"dataset={dataset}", "preprocessing=seg_default", "temporal=season_composite",
                                    "model/fusion=vit_t", "model.input_bands=${dataset.bands}", *extra])


def composite_days(epoch_days: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Epoch days in the year of `epoch_days` (mean dates) at day of year `doy` ((day - 1) / 365.25)."""
    year = (np.datetime64("1970-01-01") + epoch_days.astype("timedelta64[D]")).astype("datetime64[Y]")
    start = (year.astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64)
    return start + np.round(doy * DAYS_PER_YEAR).astype(np.int64)


def _plain(c):
    return OmegaConf.to_container(c, resolve=True)


def _init(dataset, split):
    torch.set_num_threads(1)
    cfg = load_cfg(dataset)
    _W["ds"] = instantiate(cfg.dataset, split=split, _convert_="all")
    _W["sensors"] = list(_W["ds"].sensors)
    _W["pre"] = Preprocessor(ops=[], dataset_cfg=_plain(cfg.dataset), encoder_cfg=_plain(cfg.model), split=split,
                             seasons_cfg=_plain(cfg.seasons), extra_ops=_plain(cfg.temporal.ops), post_ops=[])


def _one(i):
    s = _W["pre"](_W["ds"][i])
    img, meta = s["image"], s["metadata"]
    slots, days = {}, {}
    for k in _W["sensors"]:
        slot = meta[k]["slot"].numpy().astype(np.int8)
        full = np.full(4, -1, np.int8)
        full_days = np.zeros(4, np.int64)
        ok = slot >= 0
        full[slot[ok]] = slot[ok]
        full_days[slot[ok]] = composite_days(meta[k]["epoch_days"].numpy()[ok], meta[k]["doy"].numpy()[ok])
        slots[k], days[k] = full, full_days
    frames = {}
    for k in _W["sensors"]:  # composites in slot order, zeros for empty seasons
        x = img[k].numpy().astype(np.float32)
        out = np.zeros((x.shape[0], 4) + x.shape[2:], np.float32)
        slot = meta[k]["slot"].numpy()
        out[:, slot[slot >= 0]] = x[:, slot >= 0]
        frames[k] = out
    return i, frames, slots, days, s["target"].numpy().astype(np.int16), float(meta["lat_deg"]), float(meta["lon_deg"])


def build_split(dataset: str, split: str, dest: str, workers: int, limit: int | None = None):
    _init(dataset, split)
    sensors = _W["sensors"]
    n = len(_W["ds"]) if not limit else min(int(limit), len(_W["ds"]))
    _, img0, _, _, tgt0, *_ = _one(0)
    out = {k: np.lib.format.open_memmap(os.path.join(dest, f"{split}_{k}.npy"), "w+", np.float32, (n,) + img0[k].shape)
           for k in sensors}
    slots = {k: np.full((n, 4), -1, np.int8) for k in sensors}
    days = {k: np.zeros((n, 4), np.int64) for k in sensors}
    target = np.lib.format.open_memmap(os.path.join(dest, f"{split}_target.npy"), "w+", np.int16, (n,) + tgt0.shape)
    lat, lon = np.zeros(n, np.float32), np.zeros(n, np.float32)
    t0 = time.perf_counter()
    with get_context("fork").Pool(workers, initializer=_init, initargs=(dataset, split)) as pool:
        for k, (i, img, slot, day, tgt, la, lo) in enumerate(pool.imap_unordered(_one, range(n), chunksize=4)):
            for s in sensors:
                out[s][i], slots[s][i], days[s][i] = img[s], slot[s], day[s]
            target[i], lat[i], lon[i] = tgt, la, lo
            if (k + 1) % 200 == 0 or k + 1 == n:
                print(f"  {split}: {k + 1}/{n} ({(k + 1) / (time.perf_counter() - t0):.1f} samples/s)", flush=True)
    for s in sensors:
        out[s].flush()
        np.save(os.path.join(dest, f"{split}_slot_{s}.npy"), slots[s])
        np.save(os.path.join(dest, f"{split}_days_{s}.npy"), days[s])
    target.flush()
    np.savez(os.path.join(dest, f"{split}_meta.npz"), lat=lat, lon=lon)
    empty = {s: int((slots[s] < 0).sum()) for s in sensors}
    print(f"{split}: {n} samples, empty (sample, season) slots {empty}", flush=True)
    return n


def check_split(dataset: str, split: str, dest: str, n_check: int = 4) -> float:
    """Full training preprocessing (normalise, season composite, resize) from the raw series and from
    the cache: the tensors and slots must match, and the days of year within a day."""
    worst, outs, idx = 0.0, {}, None
    for name in (dataset, f"{dataset}_cached"):
        cfg = load_cfg(name, [f"dataset.cache_root={dest}"] if name.endswith("_cached") else [])
        ds = instantiate(cfg.dataset, split=split, _convert_="all")
        pre = build_preprocessor(cfg, split)
        if idx is None:  # sample i of the cache is sample i of the raw split
            idx = np.linspace(0, len(ds) - 1, min(n_check, len(ds))).astype(int)
        outs[name] = [pre(ds[int(i)]) for i in idx]
    for a, b in zip(outs[dataset], outs[f"{dataset}_cached"]):
        for s in a["image"]:
            assert torch.equal(a["metadata"][s]["slot"], b["metadata"][s]["slot"]), (s, "slot")
            gap = (a["metadata"][s]["doy"] - b["metadata"][s]["doy"]).abs()
            assert float(torch.minimum(gap, 1 - gap).max()) <= 1.5 / DAYS_PER_YEAR, (s, "doy")
            worst = max(worst, float((a["image"][s] - b["image"][s]).abs().max()))
        assert torch.equal(a["target"], b["target"])
    print(f"{split}: cache check on {len(idx)} samples, max |raw - cached| after preprocessing = {worst:.2e}", flush=True)
    # The geomedian stops at eps = 1e-4 reflectance (1 raw S2 unit, ~5e-4 after z-scoring); the raw path runs it
    # on normalised values, so one more or one fewer iteration moves the result by up to that much.
    if worst > 1e-3:
        raise RuntimeError(f"{split}: cached composites differ from the raw path ({worst})")
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="raw dataset config; <dataset>_cached must read --dest")
    ap.add_argument("--dest", default=None, help="default: dataset.cache_root of <dataset>_cached")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=max(len(os.sched_getaffinity(0)) - 1, 1))
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples per split (a quick test)")
    ap.add_argument("--check-only", action="store_true", help="only compare an existing cache with the raw path")
    args = ap.parse_args(argv)
    if args.dest is None:
        args.dest = str(load_cfg(f"{args.dataset}_cached").dataset.cache_root)
    os.makedirs(args.dest, exist_ok=True)
    print(f"cache: {args.dest}", flush=True)
    sizes = {}
    for split in args.splits:
        if args.check_only:
            sizes[split] = int(np.load(os.path.join(args.dest, f"{split}_target.npy"), mmap_mode="r").shape[0])
        else:
            sizes[split] = build_split(args.dataset, split, args.dest, args.workers, args.limit)
        if not args.limit:
            check_split(args.dataset, split, args.dest)
    with open(os.path.join(args.dest, "meta.json"), "w") as f:
        json.dump({"dataset": args.dataset, "temporal": "configs/temporal/season_composite.yaml",
                   "slot_order": ["V", "O", "I", "P"], "sizes": sizes}, f, indent=1)


if __name__ == "__main__":
    main()
