"""Safe extraction of model ZIP archives.

Only ``.pth`` and ``.index`` members are extracted, by content into flat
names: absolute paths, ``..`` components, symlinks, encrypted members, too
many members, oversized members and implausible compression ratios (ZIP
bombs) are refused. Other archive formats are not supported.
"""

from __future__ import annotations

import os
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from aivoice.providers.base import kind_of
from aivoice.storage import private_dir

MAX_MEMBERS = 2000
MAX_MEMBER_BYTES = 3 * 1024**3
MAX_TOTAL_BYTES = 6 * 1024**3
MAX_RATIO = 200


class ArchiveError(ValueError):
    pass


@dataclass
class Extracted:
    models: list[Path]
    indexes: list[Path]
    skipped: list[str]


def _check(info: zipfile.ZipInfo) -> None:
    name = info.filename
    p = PurePosixPath(name)
    if name.startswith("/") or "\\" in name or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        raise ArchiveError(f"unsafe path in archive: {name!r}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ArchiveError(f"archive contains a symlink: {name!r}")
    if info.flag_bits & 0x1:
        raise ArchiveError("encrypted archives are not supported")
    if info.file_size > MAX_MEMBER_BYTES:
        raise ArchiveError(f"{name!r} is larger than 3 GiB")
    if info.compress_size and info.file_size / max(info.compress_size, 1) > MAX_RATIO:
        raise ArchiveError(f"{name!r} has an implausible compression ratio (possible ZIP bomb)")


def extract(archive: Path, dest: Path) -> Extracted:
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile:
        raise ArchiveError("not a ZIP archive (only .zip is supported)") from None
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_MEMBERS:
            raise ArchiveError("archive has too many members")
        for i in infos:
            _check(i)
        if sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
            raise ArchiveError("archive expands to more than 6 GiB")
        private_dir(dest)
        out = Extracted([], [], [])
        used: set[str] = set()
        for i in infos:
            if i.is_dir():
                continue
            kind = kind_of(i.filename)
            if kind not in ("model", "index"):
                out.skipped.append(i.filename)
                continue
            base = "".join(
                c if c.isalnum() or c in "._-" else "_" for c in PurePosixPath(i.filename).name
            )[:100]
            name, n = base, 1
            while name in used:
                n += 1
                name = f"{n}-{base}"
            used.add(name)
            target = dest / name
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            written = 0
            with zf.open(i) as src, os.fdopen(fd, "wb") as dst:
                while chunk := src.read(1 << 20):
                    written += len(chunk)
                    if written > i.file_size or written > MAX_MEMBER_BYTES:
                        raise ArchiveError(f"{i.filename!r} expands beyond its declared size")
                    dst.write(chunk)
            (out.models if kind == "model" else out.indexes).append(target)
        return out
