"""Minimal safetensors reader/writer (NumPy only).

safetensors is a plain format: an 8-byte little-endian header length, a JSON
header naming each tensor's dtype, shape and byte range, then raw data. It
cannot carry code, which is why converted models are stored this way.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from aivoice.storage import write_private

_DTYPES = {
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U8": "u1",
    "BOOL": "?",
    "BF16": "<u2",
}
_NAMES = {np.dtype(v).str: k for k, v in _DTYPES.items() if k != "BF16"}
MAX_HEADER = 100 * 1024 * 1024


class SafetensorsError(ValueError):
    pass


def encode(
    tensors: dict[str, tuple[np.ndarray[Any, Any], bool]], metadata: dict[str, str]
) -> bytes:
    """tensors: name -> (array, is_bf16)."""
    header: dict[str, Any] = {"__metadata__": metadata}
    chunks, offset = [], 0
    for name in sorted(tensors):
        arr, bf16 = tensors[name]
        arr = np.ascontiguousarray(arr)
        dtype = "BF16" if bf16 else _NAMES.get(arr.dtype.str)
        if dtype is None:
            raise SafetensorsError(f"{name}: unsupported dtype {arr.dtype}")
        data = arr.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + b"".join(chunks)


def write(
    path: Path, tensors: dict[str, tuple[np.ndarray[Any, Any], bool]], metadata: dict[str, str]
) -> None:
    write_private(path, encode(tensors, metadata))


def read_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        head = fh.read(8)
        if len(head) != 8:
            raise SafetensorsError("file too short")
        (n,) = struct.unpack("<Q", head)
        if n > MAX_HEADER:
            raise SafetensorsError("header too large")
        header: dict[str, Any] = json.loads(fh.read(n))
    return header


def load(path: Path) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, str]]:
    header = read_header(path)
    data = path.read_bytes()
    base = 8 + struct.unpack("<Q", data[:8])[0]
    meta = header.pop("__metadata__", {}) or {}
    out = {}
    for name, info in header.items():
        a, b = info["data_offsets"]
        if not 0 <= a <= b <= len(data) - base:
            raise SafetensorsError(f"{name}: data outside the file")
        dt = np.dtype(_DTYPES[info["dtype"]])
        arr = np.frombuffer(data, dtype=dt, count=(b - a) // dt.itemsize, offset=base + a)
        out[name] = arr.reshape(info["shape"])
    return out, {str(k): str(v) for k, v in meta.items()}
