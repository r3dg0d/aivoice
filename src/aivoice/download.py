"""Bounded, verifiable downloads.

* HTTPS only; Hugging Face downloads must stay on Hugging Face hosts through
  redirects. Google Drive share links are refused (they need an interactive
  confirmation page, which aivoice will not automate).
* A size limit is enforced before (declared size) and during the transfer.
* SHA-256 is checked against the provider's value when one exists; the
  computed hash is always recorded.
* Progress callback and cancellation; partial files are removed.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

from aivoice.storage import private_dir

TIMEOUT = httpx.Timeout(60.0, connect=15.0)
HF_HOSTS = ("huggingface.co", ".huggingface.co", ".hf.co")


class DownloadError(RuntimeError):
    def __init__(self, message: str, cancelled: bool = False) -> None:
        super().__init__(message)
        self.cancelled = cancelled


@dataclass
class Downloaded:
    path: Path
    size: int
    sha256: str
    verified: bool
    final_url: str


def _hf(host: str) -> bool:
    return host == "huggingface.co" or any(host.endswith(h) for h in HF_HOSTS[1:])


def normalize_link(url: str) -> str:
    """Accept user links; turn HF 'blob' page links into direct 'resolve' links."""
    p = urlparse(url.strip())
    if p.scheme != "https" or not p.hostname:
        raise DownloadError("only https:// links are accepted")
    host = p.hostname.lower()
    if host in ("drive.google.com", "docs.google.com"):
        raise DownloadError(
            "Google Drive links need an interactive confirmation page; download the file in "
            "your browser and use 'aivoice import-file' instead"
        )
    if host == "huggingface.co" and "/blob/" in p.path:
        return url.replace("/blob/", "/resolve/", 1)
    return url


def filename_from(url: str) -> str:
    name = unquote(urlparse(url).path.rsplit("/", 1)[-1]) or "download"
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[:120]


def download(
    url: str,
    dest_dir: Path,
    *,
    max_bytes: int,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
    client: httpx.Client | None = None,
) -> Downloaded:
    url = normalize_link(url)
    if expected_size is not None and expected_size > max_bytes:
        raise DownloadError(
            f"file is {expected_size / 1e6:.0f} MB, over the {max_bytes / 1e6:.0f} MB limit"
        )
    start_host = (urlparse(url).hostname or "").lower()
    private_dir(dest_dir)
    tmp = dest_dir / f".part-{secrets.token_hex(6)}"
    final = dest_dir / filename_from(url)
    c = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True, max_redirects=5)
    h = hashlib.sha256()
    got = 0
    try:
        with c.stream("GET", url, headers={"User-Agent": "aivoice"}) as resp:
            host = (resp.url.host or "").lower()
            if resp.url.scheme != "https":
                raise DownloadError("download was redirected to a non-https URL")
            if _hf(start_host) and not _hf(host):
                raise DownloadError(f"Hugging Face download redirected to unexpected host {host}")
            if resp.status_code != 200:
                raise DownloadError(f"download failed: HTTP {resp.status_code}")
            total = expected_size
            if total is None and resp.headers.get("content-length", "").isdigit():
                total = int(resp.headers["content-length"])
                if total > max_bytes:
                    raise DownloadError(
                        f"file is {total / 1e6:.0f} MB, over the {max_bytes / 1e6:.0f} MB limit"
                    )
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as fh:
                for chunk in resp.iter_bytes(1 << 20):
                    if should_cancel():
                        raise DownloadError("download cancelled", cancelled=True)
                    got += len(chunk)
                    if got > max_bytes:
                        raise DownloadError(f"download exceeded the {max_bytes / 1e6:.0f} MB limit")
                    h.update(chunk)
                    fh.write(chunk)
                    if on_progress:
                        on_progress(got, total)
            final_url = str(resp.url)
    except httpx.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"download failed: {type(exc).__name__}") from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    digest = h.hexdigest()
    if expected_size is not None and got != expected_size:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"size mismatch: expected {expected_size} bytes, got {got}")
    if expected_sha256 and digest != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise DownloadError("SHA-256 mismatch: the file is not what the provider published")
    os.replace(tmp, final)
    return Downloaded(final, got, digest, bool(expected_sha256), final_url)
