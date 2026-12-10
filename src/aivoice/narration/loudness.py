"""Loudness measurement (ITU-R BS.1770-4 / EBU R128), true peak and a peak limiter.

* Integrated loudness: K-weighting (the standard's two biquads, derived for
  the actual sample rate), 400 ms blocks with 75 % overlap, absolute gate at
  -70 LUFS and relative gate at -10 LU. Mono: channel weight 1.0. The IIR
  filters are applied as their impulse responses (8192 taps, decayed far
  below -100 dB) with FFT convolution, so long files are fast without SciPy.
* True peak: 4x oversampling with a windowed-sinc interpolator (BS.1770-4
  Annex 2 approach).
* Limiter: look-ahead gain reduction on 1 ms blocks computed from the true
  peak, with smooth release, so the result stays under the ceiling.

Validated against ffmpeg's ``ebur128`` filter in the tests and on real output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BLOCK = 1 << 18
IR_LEN = 8192
OVERSAMPLE = 4
_TAPS_PER_PHASE = 48


def _biquad_ir(
    b: tuple[float, float, float], a: tuple[float, float], n: int = IR_LEN
) -> np.ndarray:
    """Impulse response of a biquad (a0 = 1), computed exactly by recursion."""
    y = np.zeros(n)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(n):
        x0 = 1.0 if i == 0 else 0.0
        v = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
        y[i] = v
        x2, x1, y2, y1 = x1, x0, y1, v
    return y


def k_weighting_ir(rate: int) -> np.ndarray:
    """Impulse response of the BS.1770 K-weighting (shelf + RLB high-pass) at ``rate``."""
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / rate)
    vh = 10 ** (gain_db / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf_b = (
        (vh + vb * k / q + k * k) / a0,
        2 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
    )
    shelf_a = (2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0)
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / rate)
    a0 = 1 + k / q + k * k
    hp_b = (1.0, -2.0, 1.0)
    hp_a = (2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0)
    return np.convolve(_biquad_ir(shelf_b, shelf_a), _biquad_ir(hp_b, hp_a))[:IR_LEN]


def fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Overlap-add FFT convolution, output length len(x) (causal, like lfilter)."""
    n = len(x)
    m = len(h)
    nfft = 1 << (BLOCK + m - 1).bit_length()
    hf = np.fft.rfft(h, nfft)
    out = np.zeros(n + m - 1)
    for start in range(0, n, BLOCK):
        seg = x[start : start + BLOCK].astype(np.float64)
        y = np.fft.irfft(np.fft.rfft(seg, nfft) * hf, nfft)[: len(seg) + m - 1]
        out[start : start + len(y)] += y
    return out[:n]


def integrated_loudness(x: np.ndarray, rate: int) -> float:
    """Integrated loudness in LUFS (``-inf`` for silence)."""
    y = fft_convolve(np.asarray(x, np.float64), k_weighting_ir(rate))
    block, step = int(0.4 * rate), int(0.1 * rate)
    if len(y) < block:
        return float("-inf")
    sq = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(0, len(y) - block + 1, step)
    z = (sq[starts + block] - sq[starts]) / block
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(z)
    z = z[lj > -70]
    if z.size == 0:
        return float("-inf")
    rel = -0.691 + 10 * math.log10(z.mean()) - 10
    with np.errstate(divide="ignore"):
        keep = z[-0.691 + 10 * np.log10(z) > rel]
    return -0.691 + 10 * math.log10(keep.mean()) if keep.size else float("-inf")


def _interpolator() -> np.ndarray:
    n = OVERSAMPLE * _TAPS_PER_PHASE
    t = (np.arange(n) - (n - 1) / 2) / OVERSAMPLE
    return (np.sinc(t) * np.kaiser(n, 8.0)).astype(np.float64)


def oversample(x: np.ndarray) -> np.ndarray:
    up = np.zeros(len(x) * OVERSAMPLE)
    up[::OVERSAMPLE] = x
    h = _interpolator()
    y = fft_convolve(np.concatenate([up, np.zeros(len(h))]), h)
    delay = (len(h) - 1) // 2
    return y[delay : delay + len(up)]


def true_peak_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return float("-inf")
    peak = float(np.abs(oversample(np.asarray(x, np.float64))).max())
    return 20 * math.log10(peak) if peak > 0 else float("-inf")


def limit(
    x: np.ndarray,
    rate: int,
    ceiling_dbtp: float,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
) -> np.ndarray:
    """Keep the true peak under ``ceiling_dbtp`` with look-ahead gain reduction."""
    ceiling = 10 ** (ceiling_dbtp / 20)
    xs = np.asarray(x, np.float64)
    bl = max(1, rate // 1000)
    nb = -(-len(xs) // bl)
    tp = np.abs(oversample(xs))
    pad = nb * bl * OVERSAMPLE - len(tp)
    peaks = (
        np.concatenate([tp, np.zeros(max(0, pad))])[: nb * bl * OVERSAMPLE].reshape(nb, -1).max(1)
    )
    need = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-12))
    look = max(1, int(lookahead_ms * rate / 1000 / bl))
    # each block also prepares for the loudest block within the look-ahead window
    padded = np.concatenate([need, np.ones(look)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, look + 1)[:nb]
    target = windows.min(axis=1)
    rel = math.exp(-1.0 / max(1.0, release_ms * rate / 1000 / bl))
    gain = np.empty(nb)
    g = 1.0
    for i in range(nb):  # 1 ms blocks: ~60k iterations per minute
        t = target[i]
        g = t if t < g else t + (g - t) * rel
        gain[i] = g
    edges = np.minimum(np.concatenate([[gain[0]], gain]), np.concatenate([gain, [gain[-1]]]))
    pos = np.arange(nb + 1) * bl
    env: np.ndarray = np.interp(np.arange(len(xs)), pos, edges)
    out: np.ndarray = (xs * env).astype(np.float32)
    return out


@dataclass
class Mastered:
    audio: np.ndarray
    input_lufs: float
    output_lufs: float
    gain_db: float
    true_peak_dbtp: float
    limited: bool

    def to_json(self) -> dict[str, float | bool]:
        return {
            "input_lufs": round(self.input_lufs, 2),
            "output_lufs": round(self.output_lufs, 2),
            "gain_db": round(self.gain_db, 2),
            "true_peak_dbtp": round(self.true_peak_dbtp, 2),
            "limited": self.limited,
        }


def master(
    x: np.ndarray, rate: int, target_lufs: float = -16.0, ceiling_dbtp: float = -1.0
) -> Mastered:
    """Normalise to ``target_lufs`` and keep the true peak under ``ceiling_dbtp``."""
    if not -40 <= target_lufs <= -5:
        raise ValueError("target loudness must be -40 to -5 LUFS")
    if not -9 <= ceiling_dbtp <= 0:
        raise ValueError("true-peak ceiling must be -9 to 0 dBTP")
    before = integrated_loudness(x, rate)
    if not math.isfinite(before):
        raise ValueError("the audio is silent; nothing to normalise")
    src = np.asarray(x, np.float64)
    base_gain = target_lufs - before
    gain_db = base_gain
    limited = False
    y = (src * 10 ** (gain_db / 20)).astype(np.float32)
    for attempt in range(4):
        if true_peak_dbfs(y) > ceiling_dbtp + 0.05:
            y = limit(y, rate, ceiling_dbtp)
            limited = True
            if true_peak_dbfs(y) > ceiling_dbtp + 0.05:  # inter-sample overshoot: tighten
                y = limit(y, rate, ceiling_dbtp - 0.3)
        miss = target_lufs - integrated_loudness(y, rate)
        # limiting removes a little loudness: add it back, at most 3 dB in total
        if abs(miss) <= 0.1 or not limited or attempt == 3:
            break
        new_gain = min(gain_db + miss, base_gain + 3.0)
        if new_gain <= gain_db + 0.01:
            break
        gain_db = new_gain
        y = (src * 10 ** (gain_db / 20)).astype(np.float32)
    if true_peak_dbfs(y) > ceiling_dbtp + 0.05:  # never return an unlimited signal
        y = limit(y, rate, ceiling_dbtp - 0.3)
        limited = True
    return Mastered(y, before, integrated_loudness(y, rate), gain_db, true_peak_dbfs(y), limited)
