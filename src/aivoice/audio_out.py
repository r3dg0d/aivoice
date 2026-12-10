"""Write audio files atomically (never through a symlink, never half-written)."""

from __future__ import annotations

import os
import secrets
import wave
from pathlib import Path

import numpy as np


def to_pcm(audio: np.ndarray, bits: int) -> bytes:
    x = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if bits == 16:
        return (np.round(x * 32767.0)).astype("<i2").tobytes()
    if bits == 24:
        v = np.round(x.astype(np.float64) * 8388607.0).astype("<i4")
        b = v.view(np.uint8).reshape(-1, 4)[:, :3]
        return b.tobytes()
    raise ValueError("bits must be 16 or 24")


def write_wav(
    path: Path, audio: np.ndarray, rate: int, bits: int = 16, overwrite: bool = False
) -> None:
    path = Path(path)
    if path.is_symlink():
        raise OSError(f"{path} is a symlink; refusing to write through it")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (use --force to replace it)")
    directory = path.parent if str(path.parent) else Path(".")
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f".{path.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh, wave.open(fh, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(bits // 8)
            w.setframerate(rate)
            w.writeframes(to_pcm(audio, bits))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
