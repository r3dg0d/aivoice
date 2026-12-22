from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from aivoice import jobs
from aivoice.narration import direction as dirn
from aivoice.narration import export as exp
from aivoice.narration import loudness as L
from aivoice.narration import project as proj
from tests.helpers import requests_sent, run_json

RATE = 44100
SCRIPT = (
    "The storm reached the harbour after midnight. Rain hammered the roofs.\n\n"
    "<|speaker:1|> Did you hear that? <|speaker:0|> Nobody answered.\n\n"
    "By morning the pier was empty. <|speaker:1|> I told you so."
)


def sine(freq: float, db: float, seconds: float, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (10 ** (db / 20) * np.sin(2 * np.pi * freq * t + phase)).astype(np.float64)


# ---- loudness ------------------------------------------------------------------


def test_loudness_reference_sine_and_gating() -> None:
    assert abs(L.integrated_loudness(sine(997, -20, 10), RATE) - (-23.01)) < 0.05
    # gating: 40 s of silence around the tone are ignored. Only the 6 blocks that
    # partly overlap the tone's edges (75/50/25 % filled, above both gates) count
    # beside the 97 full ones: -23.01 + 10*log10(100/103) = -23.138 LUFS.
    padded = np.concatenate([np.zeros(RATE * 20), sine(997, -20, 10), np.zeros(RATE * 20)])
    assert abs(L.integrated_loudness(padded, RATE) - (-23.01 + 10 * math.log10(100 / 103))) < 0.02
    assert L.integrated_loudness(np.zeros(RATE * 5), RATE) == float("-inf")
    # K-weighting: low frequencies count less, presence frequencies more
    assert L.integrated_loudness(sine(60, -20, 5), RATE) < -23.5
    assert L.integrated_loudness(sine(4000, -20, 5), RATE) > -22.0


def test_true_peak_sees_intersample_peaks() -> None:
    x = sine(RATE / 4, 0, 1, phase=math.pi / 4)  # samples land at +-0.707
    assert abs(float(np.abs(x).max()) - 0.7071) < 1e-3
    assert abs(L.true_peak_dbfs(x)) < 0.2  # the real waveform reaches 0 dBFS


def test_master_hits_target_under_ceiling() -> None:
    rng = np.random.default_rng(1)
    env = np.repeat(rng.uniform(0.05, 1.0, 200), RATE // 20)
    x = (0.3 * rng.standard_normal(len(env)) * env).astype(np.float32)
    for target, ceiling in ((-16.0, -1.0), (-23.0, -1.0), (-14.0, -2.0)):
        m = L.master(x, RATE, target, ceiling)
        assert abs(m.output_lufs - target) <= 0.15
        assert m.true_peak_dbtp <= ceiling + 0.1
    extreme = L.master(x, RATE, -6.0, -1.0)  # unreachable: stays under the ceiling, reports it
    assert extreme.true_peak_dbtp <= -0.9 and extreme.output_lufs < -6.5
    with pytest.raises(ValueError):
        L.master(np.zeros(RATE * 3, np.float32), RATE)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_loudness_matches_ffmpeg(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    env = np.repeat(rng.uniform(0.02, 1.0, 120), RATE // 10)
    x = np.clip(0.2 * rng.standard_normal(len(env)) * env, -1, 1).astype(np.float32)
    f = tmp_path / "x.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    out = subprocess.run(  # noqa: S603 - fixed argv
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-i",
            str(f),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    ff_i = float(out.rsplit("I:", 1)[1].split()[0])
    q = np.frombuffer(f.read_bytes()[44:], "<i2").astype(np.float32) / 32768
    assert abs(L.integrated_loudness(q, RATE) - ff_i) < 0.15


# ---- direction ----------------------------------------------------------------------


def test_direction_checks() -> None:
    assert dirn.check("Well [sighs] fine. Promise me <whisper>you won't tell her</whisper>.") == []
    for bad, msg in (
        ("[unclosed", "unbalanced"),
        ("[a [b] c]", "nested"),
        ("<whisper>a<slow>b</slow></whisper>", "nested"),
        ("<whisper>open", "not closed"),
        ("[]", "empty"),
    ):
        with pytest.raises(dirn.DirectionError, match=msg):
            dirn.check(bad)
    assert dirn.check("[happier versus previous] Again.")  # warns: needs previous takes
    with pytest.raises(dirn.DirectionError, match="relative"):
        dirn.check_style("softer than previous")
    assert dirn.check_style("[ quietly,  with dread ]") == "quietly, with dread"
    assert dirn.apply_style("<|speaker:1|> Hello.", "warm") == "<|speaker:1|> [warm] Hello."
    assert dirn.spoken("<|speaker:1|> Well [sighs] fine, <whisper>you win</whisper> (really).") == (
        "Well fine, you win (really)."
    )


# ---- subtitles / audio export ---------------------------------------------------------


def test_cues_and_subtitle_formats() -> None:
    long = "First sentence is here. " + "This part keeps going with many words, " * 4 + "the end."
    cs = exp.cues([(0.0, 2.0, "Hello [laughs] there.", "Narrator"), (2.5, 12.0, long, None)])
    assert cs[0].text == "Narrator: Hello there." and (cs[0].start, cs[0].end) == (0.0, 2.0)
    # the label counts toward the two-line limit (a real 125-character opening line)
    real = (
        "The lighthouse on Carrow Point had been dark for eleven years when Elsie Marsh "
        "climbed its stairs with a borrowed key and a thermos of tea."
    )
    labelled = exp.cues([(0.0, 5.0, real, "Narrator")])
    assert all(len(line) <= exp.LINE for c in labelled for line in c.text.split("\n"))
    assert labelled[0].text.startswith("Narrator: ")
    later = cs[1:]
    assert later[0].start == 2.5 and later[-1].end == 12.0
    assert all(len(line) <= exp.LINE for c in later for line in c.text.split("\n"))
    assert all(a.end == b.start for a, b in itertools.pairwise(later))
    s = exp.srt(cs)
    assert s.startswith("1\n00:00:00,000 --> 00:00:02,000\nNarrator: Hello there.\n")
    v = exp.vtt(cs)
    assert v.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n")


def test_write_audio(tmp_path: Path) -> None:
    x = sine(440, -6, 1).astype(np.float32)
    assert exp.write_audio(tmp_path / "a.wav", x, RATE, 24) == "wav"
    with wave.open(str(tmp_path / "a.wav")) as w:
        assert w.getsampwidth() == 3
    with pytest.raises(exp.ExportError):
        exp.write_audio(tmp_path / "a.mp3", x, RATE)
    if shutil.which("flac") or shutil.which("ffmpeg"):
        tool = exp.write_audio(tmp_path / "a.flac", x, RATE, 24)
        assert tool in ("flac", "ffmpeg") and (tmp_path / "a.flac").read_bytes()[:4] == b"fLaC"


# ---- projects (fake Drama 3 server) -----------------------------------------------------


def test_project_render_edit_regen_flow(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = env / "s.txt"
    script.write_text(SCRIPT)
    rc, doc = run_json(
        [
            "narrate",
            "new",
            "Story",
            "--script",
            str(script),
            "--seed",
            "100",
            "--speaker-name",
            "0=Narrator",
            "--speaker-name",
            "1=Mira",
        ],
        capsys,
    )
    assert rc == 0 and doc["summary"]["segments"] == 5 and doc["summary"]["missing"] == 5
    assert [s["speaker"] for s in doc["segments"]] == [0, 1, 0, 0, 1]

    rc, doc = run_json(["narrate", "render", "Story"], capsys)
    assert rc == 0 and len(doc["takes"]) == 5 and doc["summary"]["ready"] == 5
    sent = requests_sent(env)
    # each speaker's first take becomes its anchor; later segments use it
    assert "speaker_ref_b64" not in sent[0] and "speaker_ref_b64" not in sent[1]
    assert sent[2]["speaker_ref_text"] == sent[0]["input"]
    assert sent[4]["speaker_ref_text"] == sent[1]["input"]
    assert sent[1]["input"].startswith("<|speaker:1|> ")
    seeds = [t["seed"] for t in doc["takes"]]
    assert seeds == [100 + 1000 * i + 1 for i in range(5)]  # reproducible with --seed

    rc, doc = run_json(["narrate", "render", "Story"], capsys)
    assert rc == 0 and doc["takes"] == []  # nothing pending

    # edit one segment: only it becomes stale
    rc, doc = run_json(
        ["narrate", "edit", "Story", "4", "--text", "By dawn [sighs] the pier was empty."], capsys
    )
    assert rc == 0
    p = proj.load("Story")
    assert [p.status(s) for s in p.segments] == ["ready"] * 3 + ["stale", "ready"]
    rc, doc = run_json(["narrate", "export", "Story", "-o", str(env / "x.wav")], capsys)
    assert rc == 2 and "stale" in doc["message"]

    # regen with a direction: new take 2, style prefix sent, selected
    rc, doc = run_json(
        ["narrate", "regen", "Story", "4", "--direction", "tired, almost whispering"], capsys
    )
    assert rc == 0 and doc["takes"][0]["n"] == 2
    assert requests_sent(env)[-1]["input"].startswith("[tired, almost whispering] By dawn [sighs]")
    p = proj.load("Story")
    assert p.summary()["ready"] == 5
    # going back to take 1 makes it stale again (it has the old text)
    rc, _ = run_json(["narrate", "select", "Story", "4", "1"], capsys)
    assert proj.load("Story").status(proj.load("Story").find("4")) == "stale"
    run_json(["narrate", "select", "Story", "4", "2"], capsys)

    # re-cast speaker 1 from its last segment: its other segment becomes stale
    rc, doc = run_json(["narrate", "anchor", "Story", "--speaker", "1", "--segment", "5"], capsys)
    assert rc == 0 and doc["summary"]["stale"] == 1
    run_json(["narrate", "render", "Story"], capsys)
    assert requests_sent(env)[-1]["speaker_ref_text"].endswith("I told you so.")

    # export: mastered audio + subtitles that follow the segment timings
    out, srt = env / "story.wav", env / "story.srt"
    rc, doc = run_json(
        [
            "narrate",
            "export",
            "Story",
            "-o",
            str(out),
            "--srt",
            str(srt),
            "--subtitle-speakers",
            "--lufs",
            "-18",
        ],
        capsys,
    )
    assert rc == 0, doc
    assert (
        abs(doc["loudness"]["output_lufs"] + 18) <= 0.15
        and doc["loudness"]["true_peak_dbtp"] <= -0.9
    )
    text = srt.read_text()
    assert "Narrator: The storm reached" in text and "Mira: Did you hear that?" in text
    assert "[sighs]" not in text and "<|speaker" not in text
    with wave.open(str(out)) as w:
        assert abs(w.getnframes() / RATE - doc["duration_s"]) < 0.01


def test_project_lock_and_voice_assignment(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tests.test_voices import speechlike, write_wav

    clip = write_wav(env / "v.wav", speechlike(9.0))
    run_json(
        [
            "voices",
            "create",
            "Voice A",
            "--audio",
            str(clip),
            "--transcript",
            "Hi.",
            "--consent",
            "self",
        ],
        capsys,
    )
    script = env / "s.txt"
    script.write_text(SCRIPT)
    run_json(["narrate", "new", "P2", "--script", str(script), "--voice", "1=Voice A"], capsys)
    run_json(["narrate", "render", "P2"], capsys)
    sent = requests_sent(env)
    assert sent[1]["speaker_ref_text"] == "<|speaker:1|> Hi."  # profile voice for speaker 1
    p = proj.load("P2")
    assert "1" not in p.data["anchors"] and "0" in p.data["anchors"]
    rc, doc = run_json(["narrate", "voice", "P2", "--speaker", "1", "--none"], capsys)
    assert doc["summary"]["stale"] == 2

    with p.lock():
        rc, doc = run_json(["narrate", "edit", "P2", "1", "--text", "Changed."], capsys)
        assert rc == 3 and doc["code"] == "busy"


# ---- background jobs ----------------------------------------------------------------------


def test_jobs_run_and_cancel(
    env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = env / "s.txt"
    script.write_text(SCRIPT)
    run_json(["narrate", "new", "J", "--script", str(script)], capsys)
    rc, doc = run_json(["jobs", "submit", "--", "narrate", "render", "J"], capsys)
    assert rc == 0 and doc["state"] in ("running", "done")
    st = jobs.wait(doc["id"], 60)
    assert st["state"] == "done", st
    assert st["result"]["kind"] == "aivoice.narrate.rendered" and len(st["result"]["takes"]) == 5
    assert st["progress"] is not None

    rc, doc = run_json(["jobs", "submit", "--", "voices", "delete", "x", "--yes"], capsys)
    assert rc == 2 and "cannot run as a job" in doc["message"]

    monkeypatch.setenv("FAKE_LLAMA_DELAY", "1.0")
    rc, doc = run_json(["jobs", "submit", "--", "narrate", "render", "J", "--all"], capsys)
    jid = doc["id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ev = jobs.status(jid)["progress"]
        if ev and ev.get("event") == "segment":
            break
        time.sleep(0.2)
    rc, doc = run_json(["jobs", "cancel", jid], capsys)
    assert doc["signalled"] is True
    st = jobs.wait(jid, 60)
    assert st["state"] == "cancelled"
    p = proj.load("J")
    assert p.summary()["ready"] == 5  # finished takes were saved; the project is consistent
    rc, doc = run_json(["jobs", "list"], capsys)
    assert {j["id"] for j in doc["jobs"]} >= {jid}


def test_job_lost_state(env: Path) -> None:
    d = jobs.jobs_root() / "20260101-000000-abcdef"
    d.mkdir(parents=True)
    (d / "job.json").write_text(
        json.dumps(
            {
                "id": d.name,
                "argv": ["tts"],
                "created_at": time.time(),
                "pid": 999999,
                "start_time": 1,
            }
        )
    )
    assert jobs.status(d.name)["state"] == "lost"
    assert jobs.cancel(d.name) is False


def test_doctor_reports_local_state(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, doc = run_json(["doctor"], capsys)
    assert rc == 0 and doc["kind"] == "aivoice.doctor" and doc["ok"]
    names = {c["name"]: c for c in doc["checks"]}
    assert names["runtime"]["ok"] and names["weights"]["ok"] and names["voice cloning"]["ok"]
    assert doc["server"]["running"] is False and doc["attribution"] == "Built with Fish Audio"
