"""EXPERIMENTAL live voice: microphone -> speech recognition -> Drama 3 -> virtual microphone.

Drama 3 has no speech-to-speech mode, so this is a cascade: each utterance is recognised as
text once you pause, and that text is spoken again. Your timing, emotion and any
non-speech sound are lost, and there is a delay of seconds, not milliseconds.

* The virtual microphone is a ``pw-loopback`` pair owned by this process: aivoice plays into
  ``aivoice_sink`` and other applications record from ``aivoice_mic``. PipeWire removes both
  when the process ends; children also get a parent-death signal so a crash leaves nothing.
* Capture continues while a reply is being spoken; utterances queue up in order.
* Everything stays on this machine; audio is held in memory only and never written to disk.
"""

from __future__ import annotations

import collections
import contextlib
import fcntl
import json
import queue
import select
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import IO, Any, Protocol

import numpy as np

from aivoice.asr import RATE as ASR_RATE
from aivoice.audio.devices import (
    VIRTUAL_MIC,
    VIRTUAL_SINK,
    check_route,
    defaults,
    list_devices,
)
from aivoice.drama3.client import Reference
from aivoice.drama3.runtime import Drama3Error
from aivoice.drama3.text import frame_budget

OUT_RATE = 44100
BLOCK = OUT_RATE // 50  # 20 ms
_F_SETPIPE_SZ = 1031


class LiveError(RuntimeError):
    pass


class Synth(Protocol):
    def stream(
        self,
        text: str,
        reference: Reference | None = None,
        seed: int | None = None,
        n_predict: int | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]: ...


class Ears(Protocol):
    def transcribe(self, audio: np.ndarray, rate: int) -> str: ...


class Splitter(Protocol):
    window: int
    min_silence_s: float

    def feed(self, block: np.ndarray) -> list[np.ndarray]: ...

    @property
    def speaking(self) -> bool: ...


def _exe(name: str) -> list[str]:
    p = shutil.which(name)
    if not p:
        raise LiveError(f"{name} not found; PipeWire tools are required")
    guard = shutil.which("setpriv")  # child dies with us, even if we are killed
    return [guard, "--pdeathsig", "TERM", p] if guard else [p]


def _stop(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()


@contextlib.contextmanager
def virtual_mic() -> Iterator[None]:
    if any(d.name == VIRTUAL_MIC for d in list_devices()):
        raise LiveError("another aivoice live session already owns the virtual microphone")
    proc = subprocess.Popen(  # noqa: S603 - fixed argv
        [
            *_exe("pw-loopback"),
            "-m",
            "[ MONO ]",
            "-c",
            "1",
            "-l",
            "0",
            "--capture-props",
            f"node.name={VIRTUAL_SINK} media.class=Audio/Sink "
            f'node.description="aivoice (internal)" audio.rate={OUT_RATE} node.passive=true',
            "--playback-props",
            f"node.name={VIRTUAL_MIC} media.class=Audio/Source "
            f'node.description="AI Voice microphone" audio.rate={OUT_RATE}',
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while not any(d.name == VIRTUAL_MIC for d in list_devices()):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise LiveError("could not create the virtual microphone")
            time.sleep(0.1)
        yield
    finally:
        _stop(proc)


def _pw(tool: str, target: str, rate: int, name: str) -> subprocess.Popen[bytes]:
    record = tool == "pw-record"
    p = subprocess.Popen(  # noqa: S603 - fixed argv
        [
            *_exe(tool),
            "--raw",
            "--target",
            target,
            "--rate",
            str(rate),
            "--channels",
            "1",
            "--format",
            "f32",
            "--latency",
            "20ms",
            "-P",
            f"node.name={name}",
            "-",
        ],
        stdin=subprocess.DEVNULL if record else subprocess.PIPE,
        stdout=subprocess.PIPE if record else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    if p.stdin is not None:  # a default 64 KiB pipe would hide 0.37 s of audio
        with contextlib.suppress(OSError):
            fcntl.fcntl(p.stdin, _F_SETPIPE_SZ, 4096)
    return p


class Speaker:
    """Feeds the output streams in real time: queued speech, silence otherwise."""

    def __init__(self, sinks: list[IO[bytes]]) -> None:
        self._sinks = sinks
        # (audio, callback for when its first block goes out)
        self._chunks: collections.deque[tuple[np.ndarray, Callable[[float], None] | None]]
        self._chunks = collections.deque()
        self._lock = threading.Lock()
        self.muted = False
        self.failed = False
        self.stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t.start()

    def join(self) -> None:
        self.stop.set()
        self._t.join(timeout=2)

    def put(self, audio: np.ndarray, first: Callable[[float], None] | None = None) -> None:
        """Queue audio; ``first`` is called when its first block goes out."""
        with self._lock:
            self._chunks.append((np.asarray(audio, np.float32), first))

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()

    @property
    def pending_s(self) -> float:
        with self._lock:
            return sum(len(c) for c, _ in self._chunks) / OUT_RATE

    def _next(self) -> np.ndarray:
        out, n = np.zeros(BLOCK, np.float32), 0
        marks: list[Callable[[float], None]] = []
        with self._lock:
            while n < BLOCK and self._chunks:
                c, mark = self._chunks.popleft()
                if mark:
                    marks.append(mark)
                k = min(len(c), BLOCK - n)
                out[n : n + k] = c[:k]
                n += k
                if k < len(c):
                    self._chunks.appendleft((c[k:], None))
        for started in marks:
            started(time.monotonic())
        return np.zeros(BLOCK, np.float32) if self.muted else out

    def _run(self) -> None:
        while not self.stop.is_set():
            data = np.clip(self._next(), -1, 1).astype("<f4").tobytes()
            try:
                for s in self._sinks:  # blocks until PipeWire took the previous audio
                    view = memoryview(data)
                    while view:
                        view = view[s.write(view) or 0 :]
            except (OSError, ValueError):
                self.failed = not self.stop.is_set()
                return


@dataclass
class Live:
    synth: Synth
    ears: Ears
    splitter: Splitter
    emit: Callable[[dict[str, Any]], None]
    reference: Reference | None = None
    muted: bool = False
    latencies: list[float] = field(default_factory=list)
    utterances: int = 0

    def __post_init__(self) -> None:
        self._q: queue.Queue[tuple[np.ndarray, float] | None] = queue.Queue()
        self._halt = threading.Event()

    def _work(self, speaker: Speaker) -> None:
        while (item := self._q.get()) is not None:
            audio, ended = item
            if self._halt.is_set() or self.muted:
                continue
            try:
                t0 = time.monotonic()
                # "<|" would be read as a control token; recognised speech never needs it
                text = self.ears.transcribe(audio, ASR_RATE).replace("<|", "").replace("|>", "")
                asr_s = time.monotonic() - t0
                if not any(ch.isalnum() for ch in text):
                    continue
                self.utterances += 1
                n = self.utterances
                self.emit({"event": "heard", "n": n, "text": text, "asr_s": round(asr_s, 3)})

                def first(t: float, n: int = n, ended: float = ended) -> None:
                    self.latencies.append(t - ended)
                    self.emit({"event": "speaking", "n": n, "latency_s": round(t - ended, 2)})

                mark: Callable[[float], None] | None = first
                for rate, chunk in self.synth.stream(
                    text, self.reference, None, frame_budget(text)
                ):
                    if rate != OUT_RATE:
                        raise LiveError(f"unexpected sample rate {rate}")
                    if self._halt.is_set() or self.muted:
                        break
                    speaker.put(chunk, mark)
                    mark = None
            except (Drama3Error, LiveError) as exc:
                self.emit({"event": "problem", "message": str(exc)})

    def _command(self, line: str, speaker: Speaker) -> bool:
        """Handle a control line; returns False to stop."""
        try:
            cmd = json.loads(line)
        except ValueError:
            return True
        if not isinstance(cmd, dict):
            return True
        if cmd.get("cmd") == "stop":
            return False
        if cmd.get("cmd") == "mute":
            self.muted = speaker.muted = bool(cmd.get("on"))
            if self.muted:
                speaker.clear()
            self.emit({"event": "muted", "on": self.muted})
        return True

    def run(
        self,
        capture: IO[bytes],
        speaker: Speaker,
        stop: threading.Event,
        control: IO[bytes] | None = None,
        seconds: float | None = None,
    ) -> None:
        worker = threading.Thread(target=self._work, args=(speaker,), daemon=True)
        worker.start()
        need = self.splitter.window * 4
        buf = b""
        t0 = last = heard = time.monotonic()
        try:
            while not stop.is_set() and not (seconds and time.monotonic() - t0 > seconds):
                if speaker.failed:
                    raise LiveError("the virtual microphone stopped")
                fds = [capture, control] if control else [capture]
                ready = select.select(fds, [], [], 0.2)[0]
                if control in ready and control is not None:
                    line = control.readline()
                    # the controlling program went away: never keep listening unattended
                    if not line or not self._command(line.decode(errors="replace"), speaker):
                        break
                now = time.monotonic()
                if capture not in ready:
                    if now - heard > 5:
                        raise LiveError("the microphone is not sending audio")
                    continue
                data = capture.read(need - len(buf))
                if not data:
                    raise LiveError("the microphone stopped")
                heard = now
                buf += data
                if len(buf) < need:
                    continue
                block, buf = np.frombuffer(buf, "<f4"), b""
                for utterance in self.splitter.feed(block):
                    if not self.muted:
                        self._q.put((utterance, time.monotonic() - self.splitter.min_silence_s))
                if now - last >= 0.2:
                    last = now
                    rms = float(np.sqrt(np.mean(block**2)))
                    self.emit(
                        {
                            "event": "status",
                            "level_dbfs": round(20 * np.log10(max(rms, 1e-6)), 1),
                            "listening": self.splitter.speaking,
                            "queued": self._q.qsize(),
                            "speaking_s": round(speaker.pending_s, 1),
                            "muted": self.muted,
                        }
                    )
        finally:
            self._halt.set()
            self._q.put(None)
            worker.join(timeout=5)


def session(
    live: Live,
    input_name: str | None,
    monitor: str | None = None,
    seconds: float | None = None,
    control: bool = False,
) -> dict[str, Any]:
    """Run until stopped; creates and removes the virtual microphone."""
    devices = list_devices()
    before = defaults(devices)
    source = input_name or before["input"]
    if not source:
        raise LiveError("no microphone found; choose one with --input (aivoice devices)")
    problems = check_route(devices, source, monitor)
    if problems:
        raise LiveError("; ".join(problems))
    stop = threading.Event()
    old = {s: signal.signal(s, lambda *_: stop.set()) for s in (signal.SIGINT, signal.SIGTERM)}
    t0 = time.monotonic()
    procs: list[subprocess.Popen[bytes]] = []
    try:
        with virtual_mic():
            try:
                outs = [_pw("pw-play", VIRTUAL_SINK, OUT_RATE, "aivoice_output")]
                procs += outs
                if monitor:
                    outs.append(_pw("pw-play", monitor, OUT_RATE, "aivoice_monitor"))
                    procs.append(outs[-1])
                rec = _pw("pw-record", source, ASR_RATE, "aivoice_capture")
                procs.append(rec)
                speaker = Speaker([p.stdin for p in outs if p.stdin])
                speaker.muted = live.muted
                speaker.start()
                live.emit({"event": "started", "input": source, "microphone": VIRTUAL_MIC})
                try:
                    if rec.stdout is None:
                        raise LiveError("could not open the microphone")
                    ctl = open(0, "rb", buffering=0, closefd=False) if control else None
                    live.run(rec.stdout, speaker, stop, ctl, seconds)
                finally:
                    speaker.join()
            finally:
                for p in procs:
                    _stop(p)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    after = list_devices()
    restored = []
    for kind in ("input", "output"):  # put the system default back if the new device took it
        want = before[kind]
        dev = next((d for d in after if d.name == want), None)
        if dev and defaults(after)[kind] != want and (wp := shutil.which("wpctl")):
            subprocess.run([wp, "set-default", str(dev.id)], check=False, timeout=5)  # noqa: S603
            restored.append(kind)
    lat = sorted(live.latencies)
    return {
        "experimental": True,
        "seconds": round(time.monotonic() - t0, 1),
        "utterances": live.utterances,
        "latency_s": {
            "median": round(lat[len(lat) // 2], 2),
            "min": round(lat[0], 2),
            "max": round(lat[-1], 2),
        }
        if lat
        else None,
        "virtual_mic_removed": not any(d.name == VIRTUAL_MIC for d in after),
        "defaults_restored": restored,
    }
