"""Minimal reader of GEO-Bench-2 `.tortilla` files (no tacoreader, no conversion).

Layout: an 18-byte header (magic b"#y", footer offset u64 LE, footer length u64 LE), the items, and a
Parquet footer with one row per item (`tortilla:id`, `tortilla:file_format`, `tortilla:data_split`,
`tortilla:offset`, `tortilla:length` and dataset metadata). An item of format "TORTILLA" is itself a
tortilla (one per sample) whose footer offset and item offsets are relative to its own start.

Objects only hold paths and tables; file descriptors are opened lazily per process, so they can be
pickled into DataLoader workers.
"""

from __future__ import annotations

import io
import os
import struct
from collections import OrderedDict

import numpy as np
import pandas as pd

MAGIC = b"#y"
HEADER_SIZE = 18
OFFSET, LENGTH, SPLIT, FORMAT = "tortilla:offset", "tortilla:length", "tortilla:data_split", "tortilla:file_format"
PART = "tortilla:part"


class TortillaFile:
    """One `.tortilla` file: `metadata` is its footer table; offsets are absolute in the file."""

    def __init__(self, path: str):
        self.path = str(path)
        self._fd, self._pid = None, None
        self.metadata = self.footer(0)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fd"], state["_pid"] = None, None
        return state

    def __del__(self):
        self.close()

    def close(self) -> None:
        if self._fd is not None and self._pid == os.getpid():
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd, self._pid = None, None

    def read_at(self, offset: int, length: int) -> bytes:
        if self._fd is None or self._pid != os.getpid():  # never reuse a descriptor inherited through fork
            self._fd, self._pid = os.open(self.path, os.O_RDONLY), os.getpid()
        data = os.pread(self._fd, int(length), int(offset))
        if len(data) != int(length):
            raise OSError(f"{self.path}: short read at {offset} ({len(data)} of {length} bytes); truncated file?")
        return data

    def footer(self, base: int = 0) -> pd.DataFrame:
        """Footer table of the tortilla starting at byte `base`, with offsets made absolute."""
        head = self.read_at(base, HEADER_SIZE)
        if head[:2] != MAGIC:
            raise ValueError(f"{self.path}: no tortilla header at byte {base} (got {head[:2]!r})")
        off, length = struct.unpack("<QQ", head[2:HEADER_SIZE])
        df = pd.read_parquet(io.BytesIO(self.read_at(base + off, length)))
        df[OFFSET] = df[OFFSET].astype(np.int64) + int(base)
        df[LENGTH] = df[LENGTH].astype(np.int64)
        return df


class Tortilla:
    """One or more tortilla parts read as a single table.

    `metadata` concatenates the parts' footers (column `tortilla:part` = index into `paths`). Inner
    footers of nested samples are parsed on demand and kept in a small per-process LRU cache.
    """

    def __init__(self, paths, cache_size: int = 256):
        paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
        if not paths:
            raise ValueError("Tortilla needs at least one file")
        self.paths = [str(p) for p in paths]
        self.files = [TortillaFile(p) for p in self.paths]
        tables = [f.metadata.assign(**{PART: k}) for k, f in enumerate(self.files)]
        self.metadata = pd.concat(tables, ignore_index=True)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        return state

    def __len__(self) -> int:
        return len(self.metadata)

    def _row(self, row: int) -> tuple[TortillaFile, int, str]:
        r = self.metadata.iloc[int(row)]
        return self.files[int(r[PART])], int(r[OFFSET]), str(r[FORMAT])

    def inner(self, row: int) -> pd.DataFrame:
        """Footer of the nested tortilla at `row` (absolute offsets)."""
        row = int(row)
        if row in self._cache:
            self._cache.move_to_end(row)
            return self._cache[row]
        f, offset, fmt = self._row(row)
        if fmt != "TORTILLA":
            raise ValueError(f"row {row} is a {fmt} item, not a nested tortilla")
        df = f.footer(offset)
        self._cache[row] = df
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return df

    def read_bytes(self, row: int, inner_index: int | None = None) -> bytes:
        """Bytes of item `inner_index` of the nested sample at `row` (or of the row itself if None)."""
        if inner_index is None:
            r = self.metadata.iloc[int(row)]
            return self.files[int(r[PART])].read_at(r[OFFSET], r[LENGTH])
        f = self.files[int(self.metadata.iloc[int(row)][PART])]
        it = self.inner(row).iloc[int(inner_index)]
        return f.read_at(it[OFFSET], it[LENGTH])

    def close(self) -> None:
        for f in self.files:
            f.close()


def read_hdf5(data: bytes, key: str = "data") -> np.ndarray:
    import h5py

    with h5py.File(io.BytesIO(data), "r") as h:
        return h[key][()]


def read_gtiff(data: bytes) -> np.ndarray:
    """[bands, H, W] array of an in-memory GeoTIFF."""
    import warnings

    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile(data) as mf, mf.open() as src:
            return src.read()
