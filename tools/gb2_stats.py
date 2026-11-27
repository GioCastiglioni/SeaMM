"""Per-band mean / std / min / max of a GEO-Bench-2 dataset over evenly spaced train samples, in the
band order the SeaMM reader returns (so the output can be pasted into configs/dataset/gb2_*.yaml).
Also prints the class distribution of the split for classification datasets.

CPU only and light: keep --n small on the login node (PASTIS samples are ~20 MB each).
  CUDA_VISIBLE_DEVICES="" python tools/gb2_stats.py gb2_so2sat --n 2000
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def build(name: str, split: str, root_path: str | None):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg = OmegaConf.create({"paths": OmegaConf.load(os.path.join(repo, "configs", "paths", "default.yaml")),
                            "dataset": OmegaConf.load(os.path.join(repo, "configs", "dataset", f"{name}.yaml"))})
    if root_path:
        cfg.dataset.root_path = root_path
    return instantiate(cfg.dataset, split=split, _convert_="all")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="config name, e.g. gb2_so2sat")
    ap.add_argument("--n", type=int, default=500, help="number of samples (evenly spaced over the split)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--root-path", default=None)
    args = ap.parse_args(argv)

    ds = build(args.name, args.split, args.root_path)
    idx = np.unique(np.linspace(0, len(ds) - 1, min(args.n, len(ds))).round().astype(int))
    acc = {}
    for i in idx:
        for s, x in ds[int(i)]["image"].items():
            x = x.double().flatten(1)  # [C, T*H*W]
            a = acc.setdefault(s, {"n": 0, "sum": 0.0, "sq": 0.0, "min": np.inf, "max": -np.inf})
            a["n"] += x.shape[1]
            a["sum"] = a["sum"] + x.sum(1).numpy()
            a["sq"] = a["sq"] + (x ** 2).sum(1).numpy()
            a["min"] = np.minimum(a["min"], x.min(1).values.numpy())
            a["max"] = np.maximum(a["max"], x.max(1).values.numpy())
    print(f"# {args.name} {args.split}: {len(idx)} of {len(ds)} samples")
    for key in ("data_mean", "data_std", "data_min", "data_max"):
        print(f"{key}:")
        for s, a in acc.items():
            mean = a["sum"] / a["n"]
            v = {"data_mean": mean, "data_std": np.sqrt(np.maximum(a["sq"] / a["n"] - mean ** 2, 0.0)),
                 "data_min": a["min"], "data_max": a["max"]}[key]
            print(f"  {s}: [{', '.join(f'{float(t):.6g}' for t in v)}]")
    targets = getattr(ds, "targets", None)
    if targets is not None:
        t = np.asarray(targets)
        dist = t.mean(0) if t.ndim == 2 else np.bincount(t, minlength=ds.num_classes) / len(t)
        print(f"distribution: [{', '.join(f'{float(v):.6f}' for v in dist)}]  # all {len(t)} {args.split} samples")


if __name__ == "__main__":
    main()
