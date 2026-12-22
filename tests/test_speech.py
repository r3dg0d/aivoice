from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aivoice import asr, live
from aivoice.audio.devices import check_route, defaults, monitor_warning, parse
from aivoice.drama3 import server
from aivoice.drama3.runtime import Drama3Error, find_runtime, find_weights, load_drama3_settings
from aivoice.narration import project as proj
from tests.helpers import run_json

# ---- comparing script and transcript ---------------------------------------------------


@pytest.mark.parametrize(
    ("script", "heard"),
    [
        ("The harbour, the colour grey.", "the harbor the color gray"),
        ("Seventeen steps, 1,250 miles.", "17 steps one thousand two hundred fifty miles"),
        ("The lighthouse keeper", "the light house keeper"),
        ("Don\u2019t realise it", "Don't realize it."),
    ],
)
def test_compare_ignores_spelling(script: str, heard: str) -> None:
    c = asr.compare(script, heard)
    assert c.ok and c.differences == [] and c.error_rate == 0


def test_compare_reports_real_differences() -> None:
    c = asr.compare("We watched the lights of the city.", "We watched the kites of the city.")
    assert c.differences == [{"script": "lights", "heard": "kites"}] and not c.ok
    assert asr.compare("Say all of this.", "").error_rate == 1.0
    assert asr.compare("Short.", "Short. And then it kept talking.").error_rate > 1


# ---- commands --------------------------------------------------------------------------


def test_asr_needs_confirmation_and_reports_missing(
    env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, doc = run_json(["asr", "install"], capsys)
    assert rc == 3 and doc["download_bytes"] == sum(f[2] for f in asr.FILES)
    rc, doc = run_json(["asr", "transcribe", "x.wav"], capsys)
    assert rc != 0
    with pytest.raises(asr.ASRError, match="not installed"):
        asr.Recognizer()


class FakeEars:
    said: dict[int, str]

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)

    def transcribe(self, audio: np.ndarray, rate: int) -> str:
        return self.texts.pop(0)


def test_narrate_check_flags_wrong_words(
    env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = env / "s.txt"
    script.write_text(
        "The storm [sighs] reached us.\n\n<|speaker:1|> <whisper>Who is there?</whisper>"
    )
    run_json(["narrate", "new", "C", "--script", str(script)], capsys)
    run_json(["narrate", "render", "C"], capsys)
    ears = FakeEars("The storm reached us.", "Who is bear?")
    monkeypatch.setattr(asr, "Recognizer", lambda: ears)
    rc, doc = run_json(["narrate", "check", "C"], capsys)
    assert rc == 0 and doc["flagged"] == [2]
    first, second = doc["results"]  # type: ignore[misc]
    assert first["ok"] and second["differences"] == [{"script": "there", "heard": "bear"}]
    p = proj.load("C")  # stored with the take, and the take itself is still current
    assert p.segments[1]["takes"][0]["check"]["heard"] == "Who is bear?"
    assert p.summary()["ready"] == 2


# ---- devices ---------------------------------------------------------------------------


def _node(i: int, name: str, mclass: str, desc: str) -> dict[str, Any]:
    props = {"media.class": mclass, "node.name": name, "node.description": desc}
    return {"id": i, "type": "PipeWire:Interface:Node", "info": {"props": props}}


def test_devices_and_route() -> None:
    devs = parse(
        [
            _node(1, "mic", "Audio/Source", "USB Microphone"),
            _node(2, "speakers", "Audio/Sink", "Desk Speakers"),
            _node(3, "cans", "Audio/Sink", "Headphones"),
            _node(4, "aivoice_mic", "Audio/Source", "AI Voice microphone"),
            {
                "type": "PipeWire:Interface:Metadata",
                "props": {"metadata.name": "default"},
                "metadata": [{"key": "default.audio.source", "value": {"name": "mic"}}],
            },
        ]
    )
    assert defaults(devs) == {"input": "mic", "output": None}
    assert check_route(devs, "mic", "cans") == []
    assert "feed back" in check_route(devs, "aivoice_mic", None)[0]
    assert "not present" in check_route(devs, "gone", None)[0]
    assert monitor_warning(devs, "speakers") and monitor_warning(devs, "cans") is None


# ---- live pipeline (no PipeWire: plain pipes) --------------------------------------------


class FakeSplitter:
    """A block of ones ends an utterance."""

    window = 512
    min_silence_s = 0.0
    speaking = False

    def feed(self, block: np.ndarray) -> list[np.ndarray]:
        return [block] if block[0] == 1 else []


class FakeSynth:
    def __init__(self) -> None:
        self.asked: list[tuple[str, Any]] = []

    def stream(
        self, text: str, reference: Any = None, seed: Any = None, n_predict: Any = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        self.asked.append((text, reference))
        if "FAIL" in text:
            raise Drama3Error("model said no")
        yield live.OUT_RATE, np.full(live.BLOCK * 2, 0.5, np.float32)


class Rig:
    def __init__(self, *heard: str) -> None:
        self.events: list[dict[str, Any]] = []
        self.synth = FakeSynth()
        self.live = live.Live(self.synth, FakeEars(*heard), FakeSplitter(), self.events.append)
        r, self.mic = os.pipe()
        cr, self.ctl = os.pipe()
        sr, sw = os.pipe()
        self.played = bytearray()
        self.speaker = live.Speaker([open(sw, "wb", buffering=0)])
        threading.Thread(target=self._drain, args=(sr,), daemon=True).start()
        self.speaker.start()
        self.error: BaseException | None = None
        self.t = threading.Thread(target=self._run, args=(open(r, "rb", 0), open(cr, "rb", 0)))
        self.t.start()

    def _drain(self, fd: int) -> None:
        while data := os.read(fd, 65536):
            self.played += data
            time.sleep(0.002)  # roughly paced, like a device

    def _run(self, mic: Any, ctl: Any) -> None:
        try:
            self.live.run(mic, self.speaker, threading.Event(), ctl)
        except live.LiveError as exc:
            self.error = exc

    def say(self) -> None:
        os.write(self.mic, np.ones(512, "<f4").tobytes())

    def until(self, event: str, n: int = 1) -> None:
        end = time.monotonic() + 5
        while sum(e["event"] == event for e in self.events) < n:
            assert time.monotonic() < end, f"no {event}: {self.events}"
            time.sleep(0.01)

    def close(self) -> None:
        self.t.join(5)
        self.speaker.join()
        assert not self.t.is_alive()

    def loud(self) -> bool:
        n = len(self.played) // 4 * 4
        return bool((np.frombuffer(bytes(self.played[:n]), "<f4") > 0.4).any())


def test_live_speaks_what_it_hears_and_stops_when_controller_goes() -> None:
    rig = Rig("Hello <|speaker:3|> there.", "...", "FAIL now", "Still here.")
    for _ in range(4):
        rig.say()
    rig.until("speaking", 2)
    os.close(rig.ctl)  # the widget died: listening must end
    rig.close()
    texts = [t for t, _r in rig.synth.asked]
    assert texts == ["Hello speaker:3 there.", "FAIL now", "Still here."]  # no control tokens
    assert [e["message"] for e in rig.events if e["event"] == "problem"] == ["model said no"]
    assert rig.live.utterances == 3 and len(rig.live.latencies) == 2 and rig.loud()


def test_live_mute_is_silent_and_drops_speech() -> None:
    rig = Rig("Never spoken.", "Now audible.")
    os.write(rig.ctl, b'not json\n{"cmd": "mute", "on": true}\n')
    rig.until("muted")
    rig.say()
    time.sleep(0.2)
    assert rig.synth.asked == [] and not rig.loud()
    os.write(rig.ctl, b'{"cmd": "mute", "on": false}\n')
    rig.until("muted", 2)
    rig.say()
    rig.until("speaking")
    os.write(rig.ctl, b'{"cmd": "stop"}\n')
    rig.close()
    assert rig.error is None and rig.live.utterances == 1


def test_live_reports_a_lost_microphone() -> None:
    rig = Rig()
    os.close(rig.mic)
    rig.close()
    assert "microphone stopped" in str(rig.error)


# ---- server start while another command is loading it ------------------------------------


def test_start_waits_for_a_server_that_is_still_loading(env: Path) -> None:
    rt, w, s = find_runtime(), find_weights(), load_drama3_settings()
    first = threading.Thread(target=server.start, args=(rt, w, s))
    first.start()
    while server.read_state() is None:
        time.sleep(0.005)
    st = server.start(rt, w, s)
    assert server.Drama3Client(Path(st.socket)).health()
    first.join()


def test_sigterm_while_loading_leaves_no_server(env: Path) -> None:
    child_env = {**os.environ, "FAKE_LLAMA_LOAD": "30"}
    child_env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    argv = [sys.executable, "-m", "aivoice.cli", "--json", "tts", "--text", "Hi.", "-o", "x.wav"]
    p = subprocess.Popen(argv, env=child_env, cwd=env, stdout=subprocess.PIPE)  # noqa: S603
    end = time.monotonic() + 10
    while (st := server.read_state()) is None and time.monotonic() < end:
        time.sleep(0.02)
    assert st is not None and st.owned()
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 130 and json.loads(out)["code"] == "cancelled"
    assert not st.owned() and server.read_state() is None
