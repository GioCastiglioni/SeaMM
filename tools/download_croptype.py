"""Download CropTypeMapping (Rustowicz et al. 2019, re-released by SustainBench and used by PANGAEA) from the
Source Cooperative mirror: only the tiles of the official train/val/test splits, the S1 and S2 series with
their dates and the labels (PlanetScope is skipped). Arrays are stored compactly (S2 uint16, S1 VV/VH
float32, labels uint8) in the layout read by seamm.data.datasets.croptypemapping. Resumable: complete tiles
are skipped. Run it inside a job (scripts/download_croptype.sbatch).
  python tools/download_croptype.py --dest "$SEAMM_DATA/croptypemapping" --country southsudan
"""

import argparse
import io
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from seamm.data.remote import open_stream  # noqa: E402

MIRROR = {"southsudan": "https://data.source.coop/stanford/african-crops-south-sudan/original"}
SPLITS = "https://raw.githubusercontent.com/roserustowicz/crop-type-mapping/master/dataset_splits/{prefix}_{split}.txt"
SPLIT_PREFIX = {"southsudan": "ssudan"}
PARTITION = {"train": 0, "val": 1, "test": 2}


def fetch(url: str) -> bytes:
    with open_stream(url) as f:
        return f.read()


def split_ids(country: str) -> dict:
    out = {}
    for split in PARTITION:
        text = fetch(SPLITS.format(prefix=SPLIT_PREFIX[country], split=split)).decode()
        out[split] = [line.strip() for line in text.splitlines() if line.strip()]
    return out


def paths(dest: str, country: str, tid: str) -> dict:
    root = os.path.join(dest, country)
    return {"npz": os.path.join(root, "npy", f"{country}_{tid}.npz"),
            "s1": os.path.join(root, "s1", f"s1_{country}_{tid}.json"),
            "s2": os.path.join(root, "s2", f"s2_{country}_{tid}.json"),
            "truth": os.path.join(root, "truth", f"{country}_{tid}.npz")}


def write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def tile(dest: str, country: str, tid: str) -> dict:
    p = paths(dest, country, tid)
    if all(os.path.exists(v) for v in p.values()):
        return {"skipped": True}
    base = MIRROR[country]
    s2 = np.load(io.BytesIO(fetch(f"{base}/s2_npy/s2_{country}_{tid}.npy")))            # [10, H, W, T]
    s1 = np.load(io.BytesIO(fetch(f"{base}/s1_npy/s1_{country}_{tid}.npy")))[:2]        # VV, VH (RATIO dropped)
    label = np.load(io.BytesIO(fetch(f"{base}/truth_npy/{country}_64x64_{tid}_label.npy")))
    s2_meta, s1_meta = (fetch(f"{base}/{m}_npy/{m}_{country}_{tid}.json") for m in ("s2", "s1"))
    s2_int = bool(np.isfinite(s2).all() and (s2 == np.round(s2)).all() and s2.min() >= 0 and s2.max() <= 65535)
    s2 = s2.astype(np.uint16) if s2_int else s2.astype(np.float32)
    s1 = s1.astype(np.float32)
    write(p["npz"], npz_bytes(s2=s2, s1=s1))
    write(p["s2"], s2_meta)
    write(p["s1"], s1_meta)
    write(p["truth"], npz_bytes(truth=label.astype(np.uint8)))
    orbits = Counter(json.loads(s1_meta).get("orbits", []))
    return {"skipped": False, "s2_int": s2_int, "T2": s2.shape[-1], "T1": s1.shape[-1], "orbits": orbits,
            "s1_n": s1.size, "s1_out": int(((s1 < -50) | (s1 > 20) | ~np.isfinite(s1)).sum()),
            "labels": Counter(label.astype(int).ravel().tolist())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True, help="output root (files go to <dest>/<country>/...)")
    ap.add_argument("--country", default="southsudan", choices=sorted(MIRROR))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    ids = split_ids(args.country)
    print({k: len(v) for k, v in ids.items()}, flush=True)
    rows = [(tid, PARTITION[s]) for s, v in ids.items() for tid in v]
    csv = "id,partition\n" + "".join(f"{int(t)},{p}\n" for t, p in rows)
    write(os.path.join(args.dest, args.country, "list_eval_partition.csv"), csv.encode())

    t0, stats = time.time(), []
    with ThreadPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(lambda r: tile(args.dest, args.country, r[0]), rows), 1):
            stats.append(r)
            if k % 50 == 0 or k == len(rows):
                print(f"{k}/{len(rows)} tiles, {(time.time() - t0) / 60:.1f} min", flush=True)

    new = [s for s in stats if not s["skipped"]]
    if new:
        orbits, labels = Counter(), Counter()
        for s in new:
            orbits.update(s["orbits"])
            labels.update(s["labels"])
        print(f"new tiles {len(new)}; S2 integer-valued in {sum(s['s2_int'] for s in new)}; "
              f"S2 dates {min(s['T2'] for s in new)}-{max(s['T2'] for s in new)}; "
              f"S1 dates {min(s['T1'] for s in new)}-{max(s['T1'] for s in new)}; S1 orbits {dict(orbits)}", flush=True)
        out = sum(s["s1_out"] for s in new) / max(sum(s["s1_n"] for s in new), 1)
        print(f"S1 values outside [-50, 20] dB or non-finite: {100 * out:.4f} %", flush=True)
        print(f"label pixels by raw code: {dict(sorted(labels.items()))}", flush=True)


if __name__ == "__main__":
    main()
