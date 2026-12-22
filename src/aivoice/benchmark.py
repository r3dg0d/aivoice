"""``aivoice benchmark``: measure Drama 3 on this machine with synthetic speech only.

The cloning reference is the benchmark's own first take, so no recording of a person is used.
"""

from __future__ import annotations

import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from aivoice.drama3.backend import wav_bytes
from aivoice.drama3.catalog import probe_hardware
from aivoice.drama3.client import Drama3Client, Reference
from aivoice.drama3.text import frame_budget

TEXTS = (
    "The old lighthouse keeper climbed the spiral stairs every evening, counting each step as "
    "the wind howled outside.",
    "Every morning the harbour filled with fishing boats, and the gulls argued loudly over the "
    "scraps.",
    "By the time the last train left, only a stray cat and a flickering lamp were still awake.",
)


class VramPeak(threading.Thread):
    """Samples used VRAM (whole GPU, so it includes other programs)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak: int | None = None
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            hw = probe_hardware()
            if hw.vram_total and hw.vram_free is not None:
                self.peak = max(self.peak or 0, hw.vram_total - hw.vram_free)
            self.stop.wait(0.3)


def rss_bytes(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) << 10
    except (OSError, ValueError):
        pass
    return None


def _case(
    client: Drama3Client, ref: Reference | None, runs: int, step: Callable[[str], None], name: str
) -> tuple[dict[str, Any], list[tuple[str, np.ndarray, int]]]:
    ttfa, speed, takes = [], [], []
    for i in range(runs):
        step(f"{name} {i + 1}/{runs}")
        text = TEXTS[i % len(TEXTS)]
        s = client.synthesize(text, ref, 1000 + i, frame_budget(text))
        ttfa.append(s.ttfa_s)
        speed.append(s.duration_s / s.seconds)
        takes.append((text, s.audio, s.sample_rate))
    return {
        "runs": runs,
        "first_audio_s": round(statistics.median(ttfa), 2),
        "first_audio_range_s": [round(min(ttfa), 2), round(max(ttfa), 2)],
        "times_real_time": round(statistics.median(speed), 2),
    }, takes


def run(
    client: Drama3Client,
    pid: int,
    load_s: float | None,
    runs: int = 3,
    clone: bool = True,
    ears: Any = None,
    step: Callable[[str], None] = lambda _s: None,
) -> dict[str, Any]:
    vram = VramPeak()
    vram.start()
    try:
        step("first sentence")
        t0 = time.monotonic()
        first = client.synthesize(TEXTS[0], None, 1, frame_budget(TEXTS[0]))
        first_s = time.monotonic() - t0
        out: dict[str, Any] = {
            "load_s": None if load_s is None else round(load_s, 1),
            "first_sentence_s": round(first_s, 1),
        }
        out["plain"], takes = _case(client, None, runs, step, "no voice")
        if clone:
            ref = Reference(wav_bytes(first.audio, first.sample_rate), TEXTS[0])
            out["cloned"], more = _case(client, ref, runs, step, "cloned voice")
            out["cloned"]["reference_s"] = round(first.duration_s, 1)
            takes += more
    finally:
        vram.stop.set()
        vram.join(timeout=5)
    rss = rss_bytes(pid)
    out["vram_peak_gb"] = round(vram.peak / 1e9, 1) if vram.peak else None
    out["server_ram_gb"] = round(rss / 1e9, 1) if rss else None
    if ears is not None:
        from aivoice.asr import compare

        step("checking the words")
        rates = [compare(t, ears.transcribe(a, r)).error_rate for t, a, r in takes]
        out["word_error_rate"] = round(sum(rates) / len(rates), 3)
    return out


def nvidia_driver() -> str | None:
    from aivoice.llamacpp import driver_major

    try:
        major = driver_major()
    except (OSError, subprocess.SubprocessError):
        return None
    return str(major) if major else None
