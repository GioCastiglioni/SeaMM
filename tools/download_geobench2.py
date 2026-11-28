"""Download GEO-Bench-2 datasets from Hugging Face (aialliance/<name>) into <dest>/<name>/.

Every file of the repo (the .tortilla parts, the README and the stats json) is fetched over one resumable,
size-verified connection; complete files are skipped, so the command can be rerun after a failure.
The total size is printed before anything is written. Run it inside a job (scripts/download_geobench2.sbatch).
  python tools/download_geobench2.py pastis benv2 --dest "$SEAMM_DATA/geobench2"
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from seamm.data.remote import MB, download, open_url  # noqa: E402

API = "https://huggingface.co/api/datasets/aialliance/{name}/tree/main"
RESOLVE = "https://huggingface.co/datasets/aialliance/{name}/resolve/main/{path}"


def list_files(name: str) -> list[tuple[str, int]]:
    with open_url(API.format(name=name), timeout=60) as r:
        tree = json.load(r)
    return [(f["path"], int(f.get("size", 0))) for f in tree if f.get("type") == "file"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="dataset repos under aialliance/, e.g. pastis benv2 so2sat")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--parallel", type=int, default=4, help="files downloaded at the same time")
    ap.add_argument("--dry-run", action="store_true", help="only list the files and the total size")
    args = ap.parse_args(argv)

    jobs, total = [], 0
    for name in args.names:
        for path, size in list_files(name):
            jobs.append((RESOLVE.format(name=name, path=path), os.path.join(args.dest, name, path)))
            total += size
            print(f"{name}/{path}: {size / MB:.0f} MB", flush=True)
    print(f"total {total / 2**30:.1f} GiB in {len(jobs)} files -> {args.dest}", flush=True)
    if args.dry_run:
        return
    with ThreadPoolExecutor(max(args.parallel, 1)) as ex:
        for f in [ex.submit(download, url, dest) for url, dest in jobs]:
            f.result()


if __name__ == "__main__":
    main()
