"""HTTP(S) shard reader: one connection per file, resumed with a Range request after a dropped connection.

Hugging Face requests carry `Authorization: Bearer $HF_TOKEN` when HF_TOKEN is set. The token only lives in
this process's memory: it never goes on a command line (readable by every user of the node through ps)
or into a log or exception message, and it is not forwarded when a redirect leaves the original host
(HF answers with a presigned CDN URL that needs no token).
"""

from __future__ import annotations

import email.utils
import http.client
import io
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

AUTH_HOSTS = ("huggingface.co",)
RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def auth_headers(url: str, auth: bool = True) -> dict:
    token = os.environ.get("HF_TOKEN", "").strip() if auth else ""
    host = urlsplit(url).hostname or ""
    if token and any(host == h or host.endswith("." + h) for h in AUTH_HOSTS):
        return {"Authorization": f"Bearer {token}"}
    return {}


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(newurl).hostname != urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_SameHostAuth)


def open_url(url: str, start: int = 0, timeout: float = 60.0, method: str = "GET", auth: bool = True):
    headers = auth_headers(url, auth)
    if start:
        headers["Range"] = f"bytes={start}-"
    return _OPENER.open(urllib.request.Request(url, headers=headers, method=method), timeout=timeout)


def _retry_after(exn: urllib.error.HTTPError) -> float | None:
    value = exn.headers.get("Retry-After") if exn.headers is not None else None
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        when = email.utils.parsedate_to_datetime(value)
        return max(when.timestamp() - time.time(), 0.0) if when is not None else None


class HttpStream(io.RawIOBase):
    """Sequential reader of one URL. A connection that drops mid-body (timeout, reset, short read) or a
    retryable status (429, 5xx) reconnects from the current offset, up to `retries` times in a row with
    exponential backoff; other HTTP errors (401, 403, 404, ...) raise at once."""

    def __init__(self, url: str, timeout: float = 60.0, retries: int = 8, backoff: float = 2.0,
                 max_backoff: float = 60.0, auth: bool = True):
        super().__init__()
        self.url, self.timeout, self.retries, self.auth = url, timeout, retries, auth
        self.backoff, self.max_backoff = backoff, max_backoff
        self.pos, self.size, self.reconnects = 0, None, 0
        self._r = None

    def readable(self) -> bool:
        return True

    def _connect(self):
        r = open_url(self.url, self.pos, self.timeout, auth=self.auth)
        if self.pos and r.status != 206:  # the server ignored the range: skip what we already have
            left = self.pos
            while left:
                chunk = r.read(min(left, 1 << 20))
                if not chunk:
                    r.close()
                    raise http.client.IncompleteRead(b"", left)
                left -= len(chunk)
        if self.size is None and not self.pos:
            n = r.headers.get("Content-Length")
            self.size = int(n) if n is not None else None
        self._r = r

    def _drop(self):
        if self._r is not None:
            try:
                self._r.close()
            except Exception:
                pass
            self._r = None

    def readinto(self, b) -> int:
        failures = 0
        while True:
            delay = None
            try:
                if self._r is None:
                    self._connect()
                n = self._r.readinto(b)
                if n == 0 and self.size is not None and self.pos < self.size:
                    raise http.client.IncompleteRead(b"", self.size - self.pos)
                self.pos += n
                return n
            except urllib.error.HTTPError as exn:
                self._drop()
                if exn.code not in RETRY_STATUS or failures >= self.retries:
                    raise
                delay = _retry_after(exn)
            except (OSError, http.client.HTTPException):
                self._drop()
                if failures >= self.retries:
                    raise
            failures += 1
            self.reconnects += 1
            if delay is None:
                delay = self.backoff * 2 ** (failures - 1)
            time.sleep(min(delay, self.max_backoff))

    def close(self):
        self._drop()
        super().close()


def open_stream(url: str, buffer_size: int = 1 << 20, **kw) -> io.BufferedReader:
    return io.BufferedReader(HttpStream(url, **kw), buffer_size=buffer_size)


MB = 2**20


def remote_size(url: str, timeout: float = 60.0) -> int:
    with open_url(url, timeout=timeout, method="HEAD") as r:
        n = r.headers.get("Content-Length")
    if n is None:
        raise RuntimeError(f"no Content-Length for {url}")
    return int(n)


def download(url: str, dest: str, timeout: float = 60.0, chunk: int = 1 << 20, retries: int = 5,
             log_every_mb: int = 512) -> str:
    """Download `url` to `dest` over one sequential connection, resuming `dest.part`; skip a complete file."""
    expected = remote_size(url, timeout)
    if os.path.exists(dest) and os.path.getsize(dest) == expected:
        print(f"skip   {dest} ({expected / MB:.0f} MB, complete)", flush=True)
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    for attempt in range(retries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > expected:
            os.remove(part)
            have = 0
        if have < expected:
            try:
                with open_url(url, start=have, timeout=timeout) as r:
                    if have and r.status != 206:
                        have = 0  # the server ignored the range: start over
                    t0, got, next_log = time.perf_counter(), 0, log_every_mb * MB
                    with open(part, "ab" if have else "wb") as f:
                        while True:
                            buf = r.read(chunk)
                            if not buf:
                                break
                            f.write(buf)
                            got += len(buf)
                            if got >= next_log:
                                next_log += log_every_mb * MB
                                print(f"  {os.path.basename(dest)}: {(have + got) / MB:.0f}/{expected / MB:.0f} MB "
                                      f"({got / MB / (time.perf_counter() - t0):.1f} MB/s)", flush=True)
            except (OSError, http.client.HTTPException) as exn:
                print(f"  retry {attempt + 1}/{retries} after {type(exn).__name__}: {exn}", flush=True)
                time.sleep(min(2 ** attempt, 30))
                continue
        if os.path.getsize(part) == expected:
            os.replace(part, dest)
            print(f"done   {dest} ({expected / MB:.0f} MB)", flush=True)
            return dest
    raise RuntimeError(f"could not download {url} completely ({os.path.getsize(part) if os.path.exists(part) else 0} "
                       f"of {expected} bytes in {dest}.part)")
