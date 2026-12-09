"""Private, atomic file storage under XDG directories.

Directories are created 0700 and files written 0600 through a temporary file
in the same directory followed by an atomic rename. Symlinked directories are
refused so another local user cannot redirect writes.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
from pathlib import Path
from typing import Any

APP = "aivoice"


class StorageError(RuntimeError):
    """A storage location is unsafe or could not be written."""


def _xdg(var: str, fallback: str) -> Path:
    value = os.environ.get(var)
    if value and os.path.isabs(value):
        return Path(value)
    return Path.home() / fallback


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / APP


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / APP


def cache_dir() -> Path:
    return _xdg("XDG_CACHE_HOME", ".cache") / APP


def private_dir(path: Path) -> Path:
    """Create ``path`` (and parents) with mode 0700; refuse symlinks."""
    if path.is_symlink():
        raise StorageError(f"{path} is a symlink; refusing to use it")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise StorageError(f"{path} is not a directory")
    if st.st_uid != os.getuid():
        raise StorageError(f"{path} is owned by another user")
    if st.st_mode & 0o077:
        os.chmod(path, 0o700)
    return path


def write_private(path: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``path`` with mode 0600."""
    directory = private_dir(path.parent)
    tmp = directory / f".{path.name}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if path.is_symlink():
            raise StorageError(f"{path} is a symlink; refusing to replace it")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json(path: Path, obj: Any) -> None:
    write_private(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())


def read_json(path: Path) -> Any:
    if path.is_symlink():
        raise StorageError(f"{path} is a symlink; refusing to read it")
    with path.open("rb") as fh:
        return json.load(fh)


def append_line(path: Path, line: str) -> None:
    """Append one line (JSONL ledgers) with mode 0600."""
    private_dir(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(line.rstrip("\n") + "\n")
        fh.flush()
        os.fsync(fh.fileno())
