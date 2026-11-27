"""Profile the SSL4EO-S12 v1.1 loader: per-stage cost, DataLoader throughput and shard download.

  stages      single process, local shards: time and bytes of every stage per sample, with keep_dtype
              on (int16 / float16, deferred normalisation) and off (float32, CPU normalisation).
  throughput  end-to-end DataLoader samples/s per worker count, peak RSS of the process tree and,
              with CUDA, host-to-device copy time of a pinned batch.
  download    fetch shards (S2L2A + S1GRD) from the Hugging Face URL, resumable, size-verified.
  http        raw transfer rate of 1..N connections: webdataset's curl pipe (anonymous) vs the
              python reader (seamm.data.remote) without and with $HF_TOKEN (never printed).
CUDA is used only inside a SLURM job. Shards are `<root>/<split>/{S2L2A,S1GRD}/ssl4eos12_shard_XXXXXX.tar`
(a local mirror or the HF URL). Run it on a compute node (scripts/profile_debug.sbatch), e.g.:
  python tools/profile_loader.py download --shards 1 2 --dest DIR
  python tools/profile_loader.py stages --root DIR --shards 1 2 --samples 192 --batch 64
  python tools/profile_loader.py throughput --root DIR --shards 1 2 --workers 2 4 8 --batch 64
Arguments after `--` are Hydra overrides of configs/pretrain.yaml.
"""

import argparse
import io
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from seamm.data.batch import to_model_input  # noqa: E402
from seamm.data.collate import collate_sits  # noqa: E402
from seamm.data.datasets import ssl4eo_web as W  # noqa: E402
from seamm.data.preprocessing import ensure_doy  # noqa: E402
from seamm.data.remote import HttpStream  # noqa: E402
from seamm.data.remote import download as fetch  # noqa: E402,F401  (the `download` subcommand)
from seamm.run import build_preprocessor  # noqa: E402
from seamm.utils.distributed import cuda_allowed  # noqa: E402
from seamm.utils.misc import build_loader  # noqa: E402

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
MB = 2**20


def load_cfg(overrides, keep_dtype: bool, http: str | None = None):
    """pretrain config with keep_dtype and the matching normalisation mode (deferred iff keep_dtype)."""
    with initialize_config_dir(CONFIGS, version_base=None):
        cfg = compose("pretrain", overrides=list(overrides))
    OmegaConf.set_struct(cfg, False)
    cfg.dataset.keep_dtype = bool(keep_dtype)
    if http is not None:
        cfg.dataset.http_opener = http
    for split in cfg.preprocessing:
        for op in cfg.preprocessing[split].get("ops", []):
            if str(op.get("_target_", "")).endswith("NormalizeMeanStd"):
                op["on_device"] = bool(keep_dtype)
    return cfg


def shard_names(ids):
    return [W.SHARD_NAME.format(int(i)) for i in ids]


def shard_groups(root: str, split: str, ids, sensors):
    base = root.rstrip("/")
    return [{"url": name, "index": k,
             "urls": {s: f"{base}/{split}/{W.SENSOR_DIRS[s]}/{name}" for s in sensors}}
            for k, name in enumerate(shard_names(ids))]


class ShardSubset(W.SSL4EOWeb):
    """SSL4EOWeb over an explicit list of shard ids (a partial local mirror)."""

    def __init__(self, shard_ids, **kw):
        self._ids = [int(i) for i in shard_ids]
        super().__init__(**kw)

    def shard_names(self):
        return shard_names(self._ids)


def make_dataset(cfg, root: str, split: str, ids, n_samples: int):
    d = OmegaConf.to_container(cfg.dataset, resolve=True)
    d.pop("_target_")
    d.update(root_path=root, n_samples={split: n_samples}, n_shards={split: len(ids)})
    ds = ShardSubset(ids, split=split, **d)
    ds.set_transform(build_preprocessor(cfg, split))
    return ds


def tensor_bytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(tensor_bytes(v) for v in obj.values())
    return 0


class Recorder:
    """Seconds and bytes (in, out) per named stage, in first-use order."""

    def __init__(self):
        self.t, self.b_in, self.b_out = OrderedDict(), {}, {}

    def add(self, name, seconds, b_in=0, b_out=0):
        self.t.setdefault(name, []).append(seconds)
        self.b_in.setdefault(name, []).append(b_in)
        self.b_out.setdefault(name, []).append(b_out)

    def rows(self):
        rows = []
        for name, ts in self.t.items():
            a = np.asarray(ts) * 1e3
            rows.append({"stage": name, "n": len(ts), "mean_ms": a.mean(), "p50_ms": np.percentile(a, 50),
                         "p90_ms": np.percentile(a, 90), "p99_ms": np.percentile(a, 99),
                         "mb_in": np.mean(self.b_in[name]) / MB, "mb_out": np.mean(self.b_out[name]) / MB,
                         "mb_per_s": np.mean(self.b_out[name]) / MB / max(float(np.mean(ts)), 1e-12)})
        return rows


class _Loaded:
    """In-memory copy of a zarr array (what `read_sensor` needs: indexing and attrs)."""

    def __init__(self, arr):
        self.a, self.attrs = np.asarray(arr[...]), dict(arr.attrs)

    def __getitem__(self, i):
        return self.a[i]

    @property
    def nbytes(self):
        return self.a.nbytes


class _LoadedGroup:
    def __init__(self, z):
        self.arrays = {k: _Loaded(z[k]) for k in z.array_keys()}

    def __getitem__(self, k):
        return self.arrays[k]

    def __contains__(self, k):
        return k in self.arrays

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.arrays.values())


def _op_names(ops):
    seen, names = {}, []
    for op in ops:
        n = type(op).__name__
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    return names


def profile_stages(cfg, root: str, split: str, ids, n_samples: int, batch: int) -> tuple[Recorder, dict]:
    """Run the loader chain sample by sample in this process and time every stage."""
    ds_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    sensors = [s for s in (W.OPTICAL, W.SAR) if s in ds_cfg["sensors"]]
    bands = {s: list(ds_cfg["bands"][s]) for s in sensors}
    keep, cloud = bool(ds_cfg["keep_dtype"]), bool(ds_cfg.get("cloud_frac", True))
    pre = build_preprocessor(cfg, split)
    names = _op_names(pre.ops)
    rec = Recorder()
    stream = W._zip_sensor_shards(shard_groups(root, split, ids, sensors), sensors,
                                  W.CountingHandler("profile", "raise"), lookahead=int(ds_cfg.get("key_lookahead", 16)))
    pending, n_done, wall0 = [], 0, time.perf_counter()
    while n_done < n_samples:
        t0 = time.perf_counter()
        try:
            members = next(stream)
        except StopIteration:
            break
        t1 = time.perf_counter()
        raw = sum(len(W._zarr_member(members[s])) for s in sensors)
        rec.add("tar_read", t1 - t0, 0, raw)

        stores = {s: _LoadedGroup(W.open_zarr_bytes(W._zarr_member(members[s]))) for s in sensors}
        t2 = time.perf_counter()
        rec.add("zarr_decode", t2 - t1, raw, sum(g.nbytes for g in stores.values()))

        sample = W.build_sample(stores, sensors, bands, cloud, keep)
        t3 = time.perf_counter()
        rec.add("format", t3 - t2, sum(g["bands"].nbytes for g in stores.values()), tensor_bytes(sample["image"]))

        pre.check(sample)
        sample = ensure_doy(sample)
        for name, op in zip(names, pre.ops):
            b_in, t = tensor_bytes(sample["image"]), time.perf_counter()
            sample = op(sample)
            rec.add(f"op:{name}", time.perf_counter() - t, b_in, tensor_bytes(sample["image"]))
        pending.append(sample)
        n_done += 1
        if len(pending) == batch:
            b_in, t = sum(tensor_bytes(s["image"]) for s in pending), time.perf_counter()
            out = collate_sits(pending)
            rec.add("collate(batch)", time.perf_counter() - t, b_in, tensor_bytes(out["image"]))
            pending = []
    wall = time.perf_counter() - wall0
    return rec, {"samples": n_done, "wall_s": wall, "keep_dtype": keep, "batch": batch}


def per_core_rate(rec: Recorder, batch: int) -> float:
    per_sample = sum(float(np.mean(ts)) / (batch if name.startswith("collate") else 1) for name, ts in rec.t.items())
    return 1.0 / per_sample if per_sample > 0 else float("nan")


def print_stage_report(rec: Recorder, info: dict) -> dict:
    mode = "keep_dtype ON (int16/float16, deferred normalisation)" if info["keep_dtype"] \
        else "keep_dtype OFF (float32, CPU normalisation)"
    print(f"\n== stages, {mode}: {info['samples']} samples, batch {info['batch']}")
    head = f"{'stage':<28}{'n':>5}{'mean ms':>10}{'p50':>9}{'p90':>9}{'p99':>9}{'MB in':>9}{'MB out':>9}{'MB/s out':>10}"
    print(head)
    for r in rec.rows():
        print(f"{r['stage']:<28}{r['n']:>5}{r['mean_ms']:>10.2f}{r['p50_ms']:>9.2f}{r['p90_ms']:>9.2f}"
              f"{r['p99_ms']:>9.2f}{r['mb_in']:>9.2f}{r['mb_out']:>9.2f}{r['mb_per_s']:>10.1f}")
    rate = per_core_rate(rec, info["batch"])
    print(f"whole chain on one core: {rate:.2f} samples/s ({1e3 / rate:.1f} ms per sample)", flush=True)
    return {**info, "samples_per_s_per_core": rate, "stages": rec.rows()}


def tree_rss_gib() -> float:
    p = psutil.Process()
    total = p.memory_info().rss
    for c in p.children(recursive=True):
        try:
            total += c.memory_info().rss
        except psutil.Error:
            pass
    return total / 2**30


class RssPeak:
    """Background sampler of the process-tree RSS."""

    def __init__(self, period: float = 0.25):
        self.period, self.peak, self._stop = period, 0.0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, tree_rss_gib())
            self._stop.wait(self.period)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, tree_rss_gib())


def profile_h2d(batch: dict, repeats: int = 10, device: str = "cuda"):
    """Pin + copy a collated batch to the GPU, then convert/normalise it as `to_model_input` does.
    Returns None outside a SLURM job or without CUDA."""
    if not cuda_allowed():
        return None
    dev = torch.device(device)

    def pin(o):
        if isinstance(o, torch.Tensor):
            return o.pin_memory()
        return {k: pin(v) for k, v in o.items()} if isinstance(o, dict) else o

    def move(o):
        if isinstance(o, torch.Tensor):
            return o.to(dev, non_blocking=True)
        return {k: move(v) for k, v in o.items()} if isinstance(o, dict) else o

    pin_t, copy_t, convert_t = [], [], []
    for i in range(repeats + 1):  # the first iteration warms up the allocator
        t = time.perf_counter()
        pinned = pin(batch)
        t_pin = time.perf_counter() - t
        torch.cuda.synchronize()
        t = time.perf_counter()
        on_dev = move(pinned)
        torch.cuda.synchronize()
        t_copy = time.perf_counter() - t
        t = time.perf_counter()
        to_model_input(on_dev, dev)
        torch.cuda.synchronize()
        t_conv = time.perf_counter() - t
        if i:
            pin_t.append(t_pin), copy_t.append(t_copy), convert_t.append(t_conv)
    nbytes = tensor_bytes(batch["image"])
    return {"batch_mb": nbytes / MB, "pin_ms": 1e3 * float(np.mean(pin_t)), "copy_ms": 1e3 * float(np.mean(copy_t)),
            "copy_gb_per_s": nbytes / 2**30 / float(np.mean(copy_t)), "to_model_input_ms": 1e3 * float(np.mean(convert_t))}


def run_throughput(cfg, root, split, ids, workers: int, batch: int, batches: int, warmup: int,
                   shuffle: tuple[int, int] | None = None):
    n_samples = batch * (warmup + batches + 1) * max(workers, 1)
    ds = make_dataset(cfg, root, split, ids, n_samples)
    if shuffle is not None:
        ds.shuffle_buffer, ds.shuffle_initial = shuffle
    ds.set_epoch(0)
    loader = build_loader(ds, batch_size=batch, train=True, num_workers=workers, collate_fn=collate_sits,
                          seed=int(cfg.seed), persistent_workers=False)
    last = None
    it = iter(loader)  # workers are forked here, before the sampler thread exists
    with RssPeak() as rss:
        t0 = time.perf_counter()
        for _ in range(warmup):
            last = next(it)
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(batches):
            last = next(it)
        dt = time.perf_counter() - t0
        del it
    del loader
    return {"workers": workers, "samples_per_s": batches * batch / dt, "warmup_s": first, "peak_rss_gib": rss.peak}, last


def cmd_stages(args, overrides):
    out = []
    for keep in _keep_modes(args.keep):
        cfg = load_cfg(overrides, keep)
        rec, info = profile_stages(cfg, args.root, args.split, args.shards, args.samples, args.batch)
        out.append(print_stage_report(rec, info))
    _dump(args, out)


def cmd_throughput(args, overrides):
    out = []
    for keep in _keep_modes(args.keep):
        cfg = load_cfg(overrides, keep, args.http)
        print(f"\n== throughput, keep_dtype {'ON' if keep else 'OFF'}, batch {args.batch}, "
              f"{args.batches} timed batches after {args.warmup} warm-up, reader {cfg.dataset.http_opener}",
              flush=True)
        shuffle = None if args.shuffle_buffer is None else (args.shuffle_buffer, args.shuffle_initial)
        runs, batch = [], None
        for w in args.workers:
            r, batch = run_throughput(cfg, args.root, args.split, args.shards, w, args.batch, args.batches,
                                      args.warmup, shuffle)
            runs.append(r)
            print(f"workers {w:3d}: {r['samples_per_s']:7.1f} samples/s  (warm-up {r['warmup_s']:5.1f} s, "
                  f"peak RSS {r['peak_rss_gib']:6.2f} GiB)", flush=True)
        h2d = profile_h2d(batch) if batch is not None else None
        if h2d is None:
            print("host-to-device copy: skipped (no CUDA)")
        else:
            print(f"host-to-device, pinned, batch of {h2d['batch_mb']:.0f} MB: pin {h2d['pin_ms']:.1f} ms, "
                  f"copy {h2d['copy_ms']:.1f} ms ({h2d['copy_gb_per_s']:.1f} GB/s), "
                  f"convert + normalise on GPU {h2d['to_model_input_ms']:.1f} ms", flush=True)
        out.append({"keep_dtype": keep, "batch": args.batch, "runs": runs, "h2d": h2d})
    _dump(args, out)


HTTP_MODES = ("curl", "python-anon", "python-token")


def token_state() -> str:
    return "present" if os.environ.get("HF_TOKEN", "").strip() else "absent"


def stream_rate(url: str, mode: str, seconds: float, chunk: int = 1 << 20) -> dict:
    """Read `url` for `seconds` (or to its end) and discard the bytes: raw transfer rate of one connection."""
    t0, got, first, raw, err = time.perf_counter(), 0, None, None, None
    try:
        if mode == "curl":
            f = W.wds.gopen(url)
        else:
            raw = HttpStream(url, auth=(mode == "python-token"))
            f = io.BufferedReader(raw, buffer_size=chunk)
        try:
            while time.perf_counter() - t0 < seconds:
                buf = f.read(chunk)
                if first is None:
                    first = time.perf_counter() - t0
                if not buf:
                    break
                got += len(buf)
        finally:
            try:
                f.close()
            except Exception:
                pass
    except Exception as exn:
        err = f"{type(exn).__name__}: {exn}"
    dt = time.perf_counter() - t0
    return {"mb": got / MB, "seconds": dt, "mb_per_s": got / MB / dt, "ttfb_s": first,
            "reconnects": raw.reconnects if raw is not None else None, "error": err}


def cmd_http(args, overrides):
    base = (args.url or _default_url()).rstrip("/")
    print(f"HF_TOKEN {token_state()}; {args.seconds:.0f} s per connection, sensor dir {W.SENSOR_DIRS[args.sensor]}",
          flush=True)
    out, ids = [], list(args.shards)
    for n in args.connections:
        for m, mode in enumerate(args.modes):
            if mode == "python-token" and token_state() == "absent":
                print(f"{mode:<13} x{n:<3}: skipped (no HF_TOKEN)", flush=True)
                continue
            # a different shard per (mode, connection) so no mode reads a file another one just warmed up
            urls = [f"{base}/{args.split}/{W.SENSOR_DIRS[args.sensor]}/"
                    f"{W.SHARD_NAME.format(ids[(m * n + k) % len(ids)])}" for k in range(n)]
            with ThreadPoolExecutor(n) as ex:
                rs = list(ex.map(lambda u: stream_rate(u, mode, args.seconds), urls))
            total, wall = sum(r["mb"] for r in rs), max(r["seconds"] for r in rs)
            ttfb = [r["ttfb_s"] for r in rs if r["ttfb_s"] is not None]
            errors = [r["error"] for r in rs if r["error"]]
            reconnects = sum(r["reconnects"] or 0 for r in rs)
            print(f"{mode:<13} x{n:<3}: {total / wall:7.1f} MB/s total, "
                  f"{float(np.mean([r['mb_per_s'] for r in rs])):6.1f} MB/s per connection, "
                  f"first byte {float(np.median(ttfb)) if ttfb else float('nan'):5.1f} s, "
                  f"reconnects {reconnects}, errors {len(errors)}", flush=True)
            for e in errors:
                print(f"    {e}", flush=True)
            out.append({"mode": mode, "connections": n, "mb_per_s_total": total / wall, "runs": rs})
    _dump(args, out)


def _default_url() -> str:
    return OmegaConf.load(os.path.join(CONFIGS, "dataset", "ssl4eo_web.yaml")).download_url


def cmd_download(args, overrides):
    print(f"HF_TOKEN {token_state()}", flush=True)
    base = (args.url or _default_url()).rstrip("/")
    for i in args.shards:
        for sensor in args.sensors:
            name = W.SHARD_NAME.format(int(i))
            fetch(f"{base}/{args.split}/{W.SENSOR_DIRS[sensor]}/{name}",
                  os.path.join(args.dest, args.split, W.SENSOR_DIRS[sensor], name), timeout=args.timeout)


def _keep_modes(keep: str):
    return {"on": [True], "off": [False], "both": [True, False]}[keep]


def _dump(args, out):
    if getattr(args, "json", None):
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=float)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, local=True):
        p.add_argument("--shards", type=int, nargs="+", default=[1, 2], help="shard ids (ssl4eos12_shard_XXXXXX)")
        p.add_argument("--split", default="train")
        if local:
            p.add_argument("--root", required=True, help="local mirror root or the HF resolve URL")
            p.add_argument("--keep", choices=["on", "off", "both"], default="both")
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--json", default=None, help="also write the results here")

    p = sub.add_parser("stages", help="per-stage timings in one process")
    common(p)
    p.add_argument("--samples", type=int, default=192)
    p.set_defaults(fn=cmd_stages)

    p = sub.add_parser("throughput", help="DataLoader samples/s per worker count")
    common(p)
    p.add_argument("--workers", type=int, nargs="+", default=[2, 4, 8, 12])
    p.add_argument("--batches", type=int, default=30, help="timed batches per worker count")
    p.add_argument("--warmup", type=int, default=3, help="batches before timing (shuffle buffer fill, worker start)")
    p.add_argument("--shuffle-buffer", type=int, default=None, help="default: dataset config")
    p.add_argument("--shuffle-initial", type=int, default=50)
    p.add_argument("--http", choices=["python", "curl"], default=None, help="shard reader (default: dataset config)")
    p.set_defaults(fn=cmd_throughput)

    p = sub.add_parser("http", help="raw transfer rate per connection: curl vs python reader, with/without token")
    common(p, local=False)
    p.add_argument("--url", default=None, help="default: download_url of configs/dataset/ssl4eo_web.yaml")
    p.add_argument("--sensor", choices=["optical", "sar"], default="optical")
    p.add_argument("--modes", nargs="+", choices=HTTP_MODES, default=list(HTTP_MODES))
    p.add_argument("--connections", type=int, nargs="+", default=[1, 8])
    p.add_argument("--seconds", type=float, default=45.0)
    p.add_argument("--json", default=None, help="also write the results here")
    p.set_defaults(fn=cmd_http)

    p = sub.add_parser("download", help="fetch shards (one connection per file, resumable)")
    common(p, local=False)
    p.add_argument("--dest", required=True)
    p.add_argument("--url", default=None, help="default: download_url of configs/dataset/ssl4eo_web.yaml")
    p.add_argument("--sensors", nargs="+", default=["optical", "sar"], choices=["optical", "sar"])
    p.add_argument("--timeout", type=float, default=60.0)
    p.set_defaults(fn=cmd_download)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    overrides = []
    if "--" in argv:
        k = argv.index("--")
        argv, overrides = argv[:k], argv[k + 1:]
    args = build_parser().parse_args(argv)
    args.fn(args, overrides)


if __name__ == "__main__":
    main()
