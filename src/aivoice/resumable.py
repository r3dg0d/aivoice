"""Resumable, verified downloads for large model files.

* HTTPS only; a Hugging Face download must stay on Hugging Face hosts
  (including its CDN and Xet storage) through redirects.
* Data goes to ``<name>.part`` (mode 0600). An interrupted or cancelled
  download keeps the part file and resumes with an HTTP Range request; if the
  server ignores the range, the download restarts from zero.
* The finished file must match the published size and SHA-256 before it is
  renamed into place; a mismatch deletes the part file.
* Free disk space is checked before starting.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from aivoice.download import DownloadError, _hf
from aivoice.storage import private_dir

TIMEOUT = httpx.Timeout(60.0, connect=15.0)
CHUNK = 1 << 20
DISK_MARGIN = 1 << 30  # keep 1 GiB free


@dataclass
class Fetched:
    path: Path
    size: int
    sha256: str
    resumed_from: int
    skipped: bool  # the file was already complete and verified


def sha256_file(path: Path, on_progress: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    done = 0
    with path.open("rb") as fh:
        while chunk := fh.read(8 * CHUNK):
            h.update(chunk)
            done += len(chunk)
            if on_progress:
                on_progress(done)
    return h.hexdigest()


def fetch(
    url: str,
    dest: Path,
    *,
    size: int,
    sha256: str,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
    client: httpx.Client | None = None,
) -> Fetched:
    """Download ``url`` to ``dest`` (resuming a ``.part`` file), verified by size and SHA-256."""
    p = urlparse(url)
    if p.scheme != "https" or not p.hostname:
        raise DownloadError("only https:// downloads are allowed")
    if size <= 0 or len(sha256) != 64:
        raise DownloadError("a published size and SHA-256 are required")
    sha256 = sha256.lower()
    private_dir(dest.parent)
    if dest.is_symlink():
        raise DownloadError(f"{dest} is a symlink; refusing to use it")
    if dest.exists():
        if dest.stat().st_size == size and sha256_file(dest) == sha256:
            return Fetched(dest, size, sha256, 0, True)
        raise DownloadError(f"{dest.name} exists but does not match the published file")
    part = dest.with_name(dest.name + ".part")
    if part.is_symlink():
        raise DownloadError(f"{part} is a symlink; refusing to use it")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    free = shutil.disk_usage(dest.parent).free
    if free - (size - have) < DISK_MARGIN:
        raise DownloadError(
            f"not enough disk space: {(size - have) / 1e9:.1f} GB needed, "
            f"{free / 1e9:.1f} GB free in {dest.parent}"
        )
    start_host = p.hostname.lower()
    resumed_from = have
    c = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True, max_redirects=8)
    if have < size:
        headers = {"User-Agent": "aivoice"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with c.stream("GET", url, headers=headers) as resp:
                host = (resp.url.host or "").lower()
                if resp.url.scheme != "https":
                    raise DownloadError("download was redirected to a non-https URL")
                if _hf(start_host) and not _hf(host):
                    raise DownloadError(f"download redirected to unexpected host {host}")
                if have and resp.status_code == 200:
                    have = resumed_from = 0  # range ignored: start over
                elif have and resp.status_code != 206:
                    raise DownloadError(f"resume failed: HTTP {resp.status_code}")
                elif not have and resp.status_code != 200:
                    raise DownloadError(f"download failed: HTTP {resp.status_code}")
                flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
                flags |= os.O_APPEND if have else os.O_TRUNC
                fd = os.open(part, flags, 0o600)
                with os.fdopen(fd, "ab" if have else "wb") as fh:
                    for chunk in resp.iter_bytes(CHUNK):
                        if should_cancel():
                            raise DownloadError(
                                "download paused; run the same command to resume",
                                cancelled=True,
                            )
                        have += len(chunk)
                        if have > size:
                            raise DownloadError("the server sent more data than published")
                        fh.write(chunk)
                        if on_progress:
                            on_progress(have, size)
        except httpx.HTTPError as exc:
            raise DownloadError(
                f"download interrupted ({type(exc).__name__}); run the same command to resume"
            ) from exc
    if part.stat().st_size != size:
        raise DownloadError(
            f"incomplete download ({part.stat().st_size} of {size} bytes); "
            "run the same command to resume"
        )
    digest = sha256_file(part)
    if digest != sha256:
        part.unlink(missing_ok=True)
        raise DownloadError(f"SHA-256 mismatch for {dest.name}; the partial file was removed")
    os.replace(part, dest)
    return Fetched(dest, size, digest, resumed_from, False)
