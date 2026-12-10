"""Read the metadata header of a GGUF file without loading any tensor data.

Only the key/value section and the tensor names are parsed; nothing is
executed and the reader stops at the first malformed field. Large arrays
(tokenizer vocabularies) are skipped, not materialised.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

_MAGIC = b"GGUF"
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_STRING, _ARRAY = 8, 9
_MAX_STR = 1 << 20  # 1 MiB per string
_MAX_ITEMS = 1 << 24
_KEEP_ARRAY = 64  # arrays longer than this are summarised


class GGUFError(ValueError):
    pass


@dataclass
class GGUFInfo:
    version: int
    metadata: dict[str, Any]
    tensor_count: int
    tensor_names: list[str] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    def has_prefix(self, prefix: str) -> bool:
        return any(n.startswith(prefix) for n in self.tensor_names)


def _read(fh: IO[bytes], fmt: str) -> Any:
    size = struct.calcsize(fmt)
    raw = fh.read(size)
    if len(raw) != size:
        raise GGUFError("truncated GGUF header")
    return struct.unpack(fmt, raw)[0]


def _string(fh: IO[bytes]) -> str:
    n = _read(fh, "<Q")
    if n > _MAX_STR:
        raise GGUFError("GGUF string too long")
    raw = fh.read(n)
    if len(raw) != n:
        raise GGUFError("truncated GGUF string")
    return raw.decode("utf-8", "replace")


def _skip(fh: IO[bytes], vtype: int) -> None:
    if vtype == _STRING:
        n = _read(fh, "<Q")
        if n > _MAX_STR:
            raise GGUFError("GGUF string too long")
        fh.seek(n, 1)
    elif vtype in _SCALARS:
        fh.seek(struct.calcsize(_SCALARS[vtype]), 1)
    else:
        raise GGUFError(f"unexpected GGUF value type {vtype}")


def _value(fh: IO[bytes], vtype: int) -> Any:
    if vtype == _STRING:
        return _string(fh)
    if vtype in _SCALARS:
        return _read(fh, _SCALARS[vtype])
    if vtype == _ARRAY:
        etype = _read(fh, "<I")
        n = _read(fh, "<Q")
        if n > _MAX_ITEMS:
            raise GGUFError("GGUF array too long")
        if etype == _ARRAY:
            raise GGUFError("nested GGUF arrays are not supported")
        if n <= _KEEP_ARRAY:
            return [_value(fh, etype) for _ in range(n)]
        for _ in range(n):
            _skip(fh, etype)
        return {"array_len": n}
    raise GGUFError(f"unknown GGUF value type {vtype}")


def read_gguf(path: Path, tensor_names: bool = True) -> GGUFInfo:
    with path.open("rb") as fh:
        return parse_gguf(fh, tensor_names, name=path.name)


def read_gguf_bytes(data: bytes, tensor_names: bool = True) -> GGUFInfo:
    """Parse a header prefix (for example the first MiB fetched with an HTTP range request).

    Raises :class:`GGUFError` if the prefix is too short to hold the whole header.
    """
    return parse_gguf(io.BytesIO(data), tensor_names, name="header")


def parse_gguf(fh: IO[bytes], tensor_names: bool = True, name: str = "file") -> GGUFInfo:
    if fh.read(4) != _MAGIC:
        raise GGUFError(f"{name} is not a GGUF file")
    version = _read(fh, "<I")
    if version not in (2, 3):
        raise GGUFError(f"unsupported GGUF version {version}")
    n_tensors = _read(fh, "<Q")
    n_kv = _read(fh, "<Q")
    if n_kv > 100_000 or n_tensors > 1_000_000:
        raise GGUFError("implausible GGUF header")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        key = _string(fh)
        meta[key] = _value(fh, _read(fh, "<I"))
    names: list[str] = []
    if tensor_names:
        for _ in range(n_tensors):
            names.append(_string(fh))
            n_dims = _read(fh, "<I")
            if n_dims > 8:
                raise GGUFError("implausible tensor rank")
            skip = 8 * n_dims + 4 + 8
            if len(fh.read(skip)) != skip:
                raise GGUFError("truncated GGUF header")
    return GGUFInfo(version, meta, n_tensors, names)
