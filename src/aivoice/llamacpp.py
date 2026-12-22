"""Install the llama.cpp runtime that serves Drama 3.

One official ggml-org release build, pinned by size and SHA-256, plus the CUDA libraries that
ggml-org publishes next to it. Nothing is compiled and nothing outside aivoice's own data
directory changes. Only ``aivoice runtime install --yes`` downloads it.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aivoice.drama3.runtime import SERVER_BIN, Drama3Error, find_runtime, runtimes_root
from aivoice.resumable import fetch
from aivoice.storage import private_dir

BUILD = "b13132"
URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/"
CUDA13_DRIVER = 580  # first driver branch with CUDA 13


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    sha256: str


ASSETS: dict[tuple[str, str], tuple[Asset, Asset]] = {
    ("x86_64", "13.5"): (
        Asset(
            f"llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz",
            234641537,
            "d5036be2ef712a47d37339cd78d438a90d2e1d31a03fe4f14041e950eec86612",
        ),
        Asset(
            f"cudart-llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz",
            444080287,
            "9a8bdb4c5d36442f229bd8302f6e8cb5ab9f55b076dc89fdd16d297901386d77",
        ),
    ),
    ("x86_64", "12.8"): (
        Asset(
            f"llama-{BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            230758890,
            "bacf304de36f0c606f18c9d68a211365c3c9f238f2ff157c1c8adaf57e27a330",
        ),
        Asset(
            f"cudart-llama-{BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            594379619,
            "1bc9525a3df676369a8ab0dfd1e5978002f27b2da272af70e2fc0259f19f90cc",
        ),
    ),
    ("aarch64", "13.5"): (
        Asset(
            f"llama-{BUILD}-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            229634160,
            "390d9b6134a298be4598296fa15436595df3e7fc2e4f549baf24510028ce24eb",
        ),
        Asset(
            f"cudart-llama-{BUILD}-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            559873925,
            "32a1c7b0d03c7bb3c41365c979f586c0a4a4c3f7bd278fb6eb9f010886d29263",
        ),
    ),
}


def target() -> Path:
    return runtimes_root() / f"llama.cpp-{BUILD}"


def driver_major() -> int | None:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, read-only query
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"\s*(\d+)\.", out)
    return int(m.group(1)) if m else None


def choose() -> tuple[str, tuple[Asset, Asset]]:
    """The CUDA variant for this machine and driver."""
    driver = driver_major()
    if driver is None:
        raise Drama3Error("no NVIDIA driver found; Drama 3 needs an NVIDIA GPU (nvidia-smi)")
    cuda = "13.5" if driver >= CUDA13_DRIVER else "12.8"
    assets = ASSETS.get((platform.machine(), cuda))
    if assets is None:
        raise Drama3Error(f"no official CUDA {cuda} build for {platform.machine()}")
    return cuda, assets


def status() -> dict[str, Any]:
    out: dict[str, Any] = {"build": BUILD, "installed": False, "license": "llama.cpp, MIT"}
    try:
        out["server"] = str(find_runtime().server)
        out["installed"] = True
        return out
    except Drama3Error as exc:
        out["problem"] = str(exc)
    try:
        cuda, assets = choose()
        out.update({"cuda": cuda, "download_bytes": sum(a.size for a in assets)})
    except Drama3Error as exc:
        out["problem"] = str(exc)
    return out


def install(
    on_progress: Callable[[str, int, int | None], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> Path:
    dest = target()
    if any(dest.glob(f"*/{SERVER_BIN}")):
        return dest
    if dest.exists():
        raise Drama3Error(f"{dest} exists but has no {SERVER_BIN}; move it away first")
    _cuda, assets = choose()
    root = private_dir(runtimes_root())
    archives = []
    for a in assets:

        def report(got: int, total: int, name: str = a.name) -> None:
            if on_progress:
                on_progress(name, got, total)

        archive = root / "dl" / a.name
        fetch(
            URL + a.name,
            archive,
            size=a.size,
            sha256=a.sha256,
            on_progress=report,
            should_cancel=should_cancel,
        )
        archives.append(archive)
    with tempfile.TemporaryDirectory(dir=root, prefix=".unpack-") as tmp:
        staged = Path(tmp) / "runtime"
        staged.mkdir()
        for archive in archives:
            with tarfile.open(archive) as t:
                t.extractall(staged, filter="data")  # refuses links and paths that escape
        if not any(staged.glob(f"*/{SERVER_BIN}")):
            raise Drama3Error(f"the archive has no {SERVER_BIN}")
        staged.rename(dest)
    for archive in archives:
        archive.unlink()
    return dest


def uninstall() -> bool:
    dest = target()
    if not dest.is_dir() or dest.is_symlink():
        return False
    shutil.rmtree(dest)
    return True
