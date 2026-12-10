"""Record a reference from a microphone through PipeWire (``pw-record``).

The user reads one of the passages below aloud; its text becomes the
transcript (or they read their own text and pass it). Each passage takes
roughly 8-12 seconds at a natural pace, the length recommended for cloning.
Audio stays on this machine.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Callable

import numpy as np

from aivoice.voices.refprep import RATE

PASSAGES = [
    "On quiet mornings I like to walk down to the river, watch the light change on the water, "
    "and plan the day before anyone else is awake.",
    "The workshop smelled of sawdust and coffee. Every tool had its place on the wall, and "
    "every unfinished project had a story behind it.",
    "When the train finally pulled into the station, the platform was empty except for a "
    "single bench, a flickering lamp, and a cat asleep in the corner.",
    "Good stories rarely start where you expect. They begin with a small decision, a missed "
    "turn, or a door that someone forgot to lock.",
]
MAX_RECORD_S = 30.0


class RecordError(RuntimeError):
    pass


def record(
    seconds: float,
    target: str | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    on_level: Callable[[float, float], None] | None = None,
) -> np.ndarray:
    """Capture ``seconds`` of mono float32 audio at 44.1 kHz (stops early if ``should_stop``)."""
    if not 3 <= seconds <= MAX_RECORD_S:
        raise RecordError(f"recording length must be 3 to {MAX_RECORD_S:.0f} s")
    exe = shutil.which("pw-record")
    if exe is None:
        raise RecordError("pw-record (PipeWire) is not available")
    argv = [exe, "--raw", "--rate", str(RATE), "--channels", "1", "--format", "f32"]
    if target:
        argv += ["--target", target]
    argv.append("-")
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if proc.stdout is None:
        raise RecordError("could not read from pw-record")
    need = int(seconds * RATE) * 4
    buf = bytearray()
    err: list[bytes] = []
    reader = threading.Thread(
        target=lambda: err.append(proc.stderr.read() if proc.stderr else b""), daemon=True
    )
    reader.start()
    t0 = time.monotonic()
    try:
        while len(buf) < need:
            if should_stop():
                break
            chunk = proc.stdout.read1(min(65536, need - len(buf)))  # type: ignore[attr-defined]
            if not chunk:
                break
            buf += chunk
            if on_level:
                end = len(buf) // 4 * 4
                tail = np.frombuffer(bytes(buf[max(0, end - RATE // 10 * 4) : end]), "<f4")
                if tail.size:
                    level = 20 * np.log10(max(float(np.sqrt(np.mean(tail**2))), 1e-9))
                    on_level(time.monotonic() - t0, round(level, 1))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
    usable = len(buf) // 4 * 4
    if usable < RATE * 4:
        msg = b"".join(err).decode(errors="replace").strip()
        raise RecordError("no audio was captured" + (f": {msg}" if msg else ""))
    return np.frombuffer(bytes(buf[:usable]), "<f4").copy()
