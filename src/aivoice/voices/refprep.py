"""Prepare a voice reference clip: decode, check, trim silence, normalise.

Only leading and trailing silence is trimmed, never speech, so the
transcript stays exact. Checks report what usually spoils a clone: too short
or too long, background noise, clipping and a low source sample rate.

Measured on an RTX 4090 (synthetic voices, indicative): warm time to first
audio grows ~0.35 s per second of reference (1.9 s at 2.8 s, 3.2 s at 7 s,
4.4 s at 10 s), and the 10 s reference gave the closest clone. So 8-12 s is
recommended for narration; the model reads at most 30 s.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

RATE = 44100
MIN_S = 3.0
MAX_S = 30.0
LONG_S = 15.0
RECOMMENDED = (8.0, 12.0)
MAX_INPUT_S = 120.0
TARGET_RMS_DB = -20.0
PEAK_CEILING = 10 ** (-1.0 / 20)


class ReferenceError(ValueError):
    pass


@dataclass
class Analysis:
    duration_s: float
    source_rate: int
    peak_dbfs: float
    speech_dbfs: float
    noise_dbfs: float
    snr_db: float
    clipped_fraction: float
    trimmed_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-9)))


def _wav(path: Path) -> tuple[np.ndarray, int] | None:
    """PCM WAV via the standard library; None if it needs ffmpeg."""
    try:
        with wave.open(str(path)) as w:
            ch, width, rate, n = (
                w.getnchannels(),
                w.getsampwidth(),
                w.getframerate(),
                w.getnframes(),
            )
            if n > MAX_INPUT_S * rate:
                raise ReferenceError(f"the clip is longer than {MAX_INPUT_S:.0f} s")
            raw = w.readframes(n)
    except (wave.Error, EOFError):
        return None
    if width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / (1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2**31
    else:
        return None
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x.astype(np.float32), rate


def _ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise ReferenceError(
            f"{path.name}: only 44.1 kHz PCM WAV can be read without ffmpeg; install ffmpeg "
            "or convert the clip to WAV"
        )
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell; the file is only decoded
            [
                exe,
                "-nostdin",
                "-v",
                "error",
                "-t",
                str(MAX_INPUT_S),
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            timeout=120,
            check=True,
        ).stdout
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.decode(errors="replace").strip().splitlines()
        raise ReferenceError(
            f"{path.name}: cannot decode ({msg[-1] if msg else 'ffmpeg failed'})"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ReferenceError(f"{path.name}: decoding timed out") from exc
    return np.frombuffer(out, "<f4").copy(), RATE


def load(path: Path) -> tuple[np.ndarray, int]:
    """Mono float32 at 44.1 kHz, plus the source sample rate."""
    if not path.is_file():
        raise ReferenceError(f"{path} is not a file")
    got = _wav(path)
    if got is not None and got[1] == RATE:
        return got
    source_rate = got[1] if got is not None else 0
    x, _ = _ffmpeg(path)
    return x, source_rate or RATE


def analyse(x: np.ndarray, source_rate: int = RATE) -> Analysis:
    hop = RATE // 50  # 20 ms
    n = len(x) // hop
    if n < 10:
        raise ReferenceError("the clip is too short")
    frames = x[: n * hop].reshape(n, hop)
    rms_db = 20 * np.log10(np.maximum(np.sqrt((frames.astype(np.float64) ** 2).mean(1)), 1e-9))
    speech = float(np.percentile(rms_db, 90))
    noise = float(np.percentile(rms_db, 10))
    a = Analysis(
        duration_s=len(x) / RATE,
        source_rate=source_rate,
        peak_dbfs=_db(float(np.abs(x).max())),
        speech_dbfs=speech,
        noise_dbfs=noise,
        snr_db=speech - noise,
        clipped_fraction=float((np.abs(x) >= 0.999).mean()),
    )
    return a


def trim(x: np.ndarray, pad_s: float = 0.15) -> np.ndarray:
    """Remove leading and trailing silence (35 dB under the speech level), keeping padding."""
    hop = RATE // 50
    n = len(x) // hop
    if n < 10:
        return x
    frames = x[: n * hop].reshape(n, hop)
    rms_db = 20 * np.log10(np.maximum(np.sqrt((frames.astype(np.float64) ** 2).mean(1)), 1e-9))
    active = np.flatnonzero(rms_db > np.percentile(rms_db, 90) - 35)
    if active.size == 0:
        return x
    pad = int(pad_s * RATE)
    start = max(0, active[0] * hop - pad)
    end = min(len(x), (active[-1] + 1) * hop + pad)
    return x[start:end]


def normalise(x: np.ndarray, speech_dbfs: float) -> np.ndarray:
    gain = 10 ** ((TARGET_RMS_DB - speech_dbfs) / 20)
    y = x * gain
    peak = float(np.abs(y).max()) if y.size else 0.0
    if peak > PEAK_CEILING:
        y = y * (PEAK_CEILING / peak)
    out: np.ndarray = y.astype(np.float32)
    return out


def prepare(x: np.ndarray, source_rate: int = RATE) -> tuple[np.ndarray, Analysis]:
    """Check, trim and normalise; raises :class:`ReferenceError` for unusable clips."""
    if x.size == 0 or not np.isfinite(x).all():
        raise ReferenceError("the clip is empty or damaged")
    before = analyse(x, source_rate)
    if before.speech_dbfs < -55:
        raise ReferenceError("the clip is (nearly) silent")
    y = trim(x)
    a = analyse(y, source_rate)
    a.trimmed_s = before.duration_s - a.duration_s
    if a.duration_s < MIN_S:
        raise ReferenceError(
            f"{a.duration_s:.1f} s of speech; a reference needs at least {MIN_S:.0f} s "
            f"({RECOMMENDED[0]:.0f}-{RECOMMENDED[1]:.0f} s recommended)"
        )
    if a.duration_s > MAX_S:
        raise ReferenceError(
            f"{a.duration_s:.1f} s of speech; the model reads only the first {MAX_S:.0f} s, which "
            "would no longer match the transcript. Use a shorter clip "
            f"({RECOMMENDED[0]:.0f}-{RECOMMENDED[1]:.0f} s recommended)"
        )
    if a.duration_s > LONG_S:
        a.warnings.append(
            f"{a.duration_s:.0f} s reference: each request spends ~{0.35 * a.duration_s:.0f} s "
            "reading it; 8-12 s is usually enough"
        )
    elif a.duration_s < RECOMMENDED[0]:
        a.warnings.append(
            f"short reference ({a.duration_s:.1f} s): faster, but the voice may be matched less "
            "closely; 8-12 s is recommended"
        )
    if a.snr_db < 25:
        a.warnings.append(
            f"background noise is high (speech {a.snr_db:.0f} dB above the noise floor); "
            "the clone may copy the noise"
        )
    if a.clipped_fraction > 0.001:
        a.warnings.append(f"{a.clipped_fraction:.1%} of samples are clipped (distortion)")
    if 0 < source_rate < 22050:
        a.warnings.append(f"low source sample rate ({source_rate} Hz): the clone may sound dull")
    return normalise(y, a.speech_dbfs), a
