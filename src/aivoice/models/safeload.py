"""Read PyTorch ``.pth`` checkpoints without PyTorch and without running code.

A ``.pth`` file is a ZIP archive holding a pickle (``data.pkl``) plus one raw
byte file per tensor storage. Unpickling normally lets the file name any
Python callable, which is how malicious model files execute code. This reader
uses a restricted unpickler that resolves only the handful of names a plain
tensor checkpoint needs (rebuild a tensor, the storage dtypes, OrderedDict);
everything else raises ``UnsafeCheckpoint``. Tensors become NumPy arrays.

The legacy (pre-ZIP, PyTorch < 1.6) format is refused rather than guessed at.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_PICKLE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
MAX_TENSORS = 20_000

_STORAGE_DTYPES: dict[str, np.dtype[Any]] = {
    "HalfStorage": np.dtype("<f2"),
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "BFloat16Storage": np.dtype("<u2"),  # kept as raw bits; tagged bf16 below
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}


class UnsafeCheckpoint(ValueError):
    """The file is not a plain tensor checkpoint (or tries to run code)."""


@dataclass(frozen=True)
class _StorageType:
    name: str

    @property
    def dtype(self) -> np.dtype[Any]:
        return _STORAGE_DTYPES[self.name]


@dataclass
class Tensor:
    array: np.ndarray[Any, Any]
    bf16: bool = False


class _Storage:
    def __init__(self, data: bytes, stype: _StorageType) -> None:
        self.array = np.frombuffer(data, dtype=stype.dtype)
        self.bf16 = stype.name == "BFloat16Storage"


def _rebuild_tensor_v2(
    storage: _Storage,
    offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> Tensor:
    if not isinstance(storage, _Storage):
        raise UnsafeCheckpoint("tensor without a storage")
    if not all(isinstance(x, int) and x >= 0 for x in (offset, *size, *stride)):
        raise UnsafeCheckpoint("invalid tensor geometry")
    base = storage.array
    itemsize = base.dtype.itemsize
    if size:
        last = offset + sum((s - 1) * st for s, st in zip(size, stride, strict=True) if s > 0)
        if any(s == 0 for s in size):
            return Tensor(np.zeros(size, dtype=base.dtype), storage.bf16)
        if last >= base.size:
            raise UnsafeCheckpoint("tensor reads past its storage")
    elif offset >= base.size:
        raise UnsafeCheckpoint("tensor reads past its storage")
    view = np.lib.stride_tricks.as_strided(
        base[offset:],
        shape=size,
        strides=tuple(s * itemsize for s in stride),
        writeable=False,
    )
    return Tensor(np.ascontiguousarray(view), storage.bf16)


def _rebuild_parameter(
    data: Tensor, requires_grad: bool = False, backward_hooks: Any = None
) -> Tensor:
    if not isinstance(data, Tensor):
        raise UnsafeCheckpoint("parameter without tensor data")
    return data


_ALLOWED: dict[tuple[str, str], Any] = {
    ("collections", "OrderedDict"): OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
    **{("torch", name): _StorageType(name) for name in _STORAGE_DTYPES},
}


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, data: bytes, zf: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(io.BytesIO(data))
        self._zf = zf
        self._prefix = prefix
        self._storages: dict[str, _Storage] = {}
        self._loaded = 0

    def find_class(self, module: str, name: str) -> Any:
        try:
            return _ALLOWED[(module, name)]
        except KeyError:
            raise UnsafeCheckpoint(
                f"checkpoint references {module}.{name}; refusing to load"
            ) from None

    def persistent_load(self, pid: Any) -> _Storage:
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise UnsafeCheckpoint("unexpected persistent reference")
        _, stype, key, _location, numel = pid
        if not isinstance(stype, _StorageType) or not isinstance(key, str) or not key.isdigit():
            raise UnsafeCheckpoint("invalid storage reference")
        if key not in self._storages:
            if len(self._storages) >= MAX_TENSORS:
                raise UnsafeCheckpoint("too many tensors")
            info = self._zf.getinfo(f"{self._prefix}data/{key}")
            self._loaded += info.file_size
            if self._loaded > MAX_TOTAL_BYTES:
                raise UnsafeCheckpoint("checkpoint larger than the 4 GiB limit")
            raw = self._zf.read(info)
            if isinstance(numel, int) and len(raw) < numel * stype.dtype.itemsize:
                raise UnsafeCheckpoint("storage shorter than declared")
            self._storages[key] = _Storage(raw, stype)
        return self._storages[key]


def load_checkpoint(path: str) -> Any:
    """Return the checkpoint object with tensors as ``Tensor`` (NumPy-backed)."""
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise UnsafeCheckpoint(
            "not a ZIP-format PyTorch checkpoint (the legacy pre-1.6 format is not supported)"
        ) from None
    with zf:
        pkls = [n for n in zf.namelist() if n.endswith("/data.pkl") and n.count("/") == 1]
        if len(pkls) != 1:
            raise UnsafeCheckpoint("checkpoint has no single data.pkl")
        info = zf.getinfo(pkls[0])
        if info.file_size > MAX_PICKLE_BYTES:
            raise UnsafeCheckpoint("checkpoint metadata is unreasonably large")
        prefix = pkls[0][: -len("data.pkl")]
        try:
            return _RestrictedUnpickler(zf.read(info), zf, prefix).load()
        except UnsafeCheckpoint:
            raise
        except (
            pickle.UnpicklingError,
            TypeError,
            ValueError,
            KeyError,
            EOFError,
            AttributeError,
            IndexError,
            RecursionError,
            zipfile.BadZipFile,
        ) as exc:
            raise UnsafeCheckpoint(f"malformed checkpoint: {type(exc).__name__}") from None


def plain(obj: Any, depth: int = 0) -> Any:
    """Convert non-tensor values to JSON-safe data (tensors are dropped)."""
    if depth > 20:
        raise UnsafeCheckpoint("metadata nested too deeply")
    if isinstance(obj, Tensor):
        return None
    if isinstance(obj, dict):
        return {str(k): plain(v, depth + 1) for k, v in obj.items() if not isinstance(v, Tensor)}
    if isinstance(obj, list | tuple):
        return [plain(v, depth + 1) for v in obj]
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    return repr(obj)[:200]


def tensors(obj: Any, prefix: str = "") -> dict[str, Tensor]:
    """Flatten nested dicts of tensors to ``{"a.b.c": Tensor}``."""
    out: dict[str, Tensor] = {}
    if isinstance(obj, Tensor):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(tensors(v, f"{prefix}.{k}" if prefix else str(k)))
    return out
