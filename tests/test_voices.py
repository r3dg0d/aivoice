from __future__ import annotations

import shutil
import stat
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

from aivoice.voices import profiles, record, refprep
from tests.helpers import requests_sent, run_json

RATE = 44100


def speechlike(
    seconds: float, lead: float = 1.0, tail: float = 1.0, noise: float = 1e-4
) -> np.ndarray:
    """Voiced harmonic bursts with short pauses, surrounded by quiet noise."""
    rng = np.random.default_rng(0)
    t = np.arange(int(0.5 * RATE)) / RATE
    tone = sum((0.4 / k) * np.sin(2 * np.pi * 140 * k * t) for k in range(1, 10))
    burst = (tone * np.minimum(1, np.minimum(t, 0.5 - t) / 0.02)).astype(np.float32)
    gap = np.zeros(int(0.1 * RATE), np.float32)
    n = max(1, int(seconds / 0.6))
    body = np.concatenate([np.concatenate([burst, gap]) for _ in range(n)])
    x = np.concatenate([np.zeros(int(lead * RATE)), body, np.zeros(int(tail * RATE))]).astype(
        np.float32
    )
    return x + (noise * rng.standard_normal(len(x))).astype(np.float32)


def write_wav(
    path: Path, x: np.ndarray, rate: int = RATE, width: int = 2, channels: int = 1
) -> Path:
    data = np.repeat(x[:, None], channels, axis=1).reshape(-1)
    if width == 2:
        raw = (np.clip(data, -1, 1) * 32767).astype("<i2").tobytes()
    else:
        v = (np.clip(data, -1, 1) * 8388607).astype("<i4")
        raw = v.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(raw)
    return path


# ---- reference preparation ---------------------------------------------------


def test_prepare_trims_only_silence_and_normalises() -> None:
    x = speechlike(9.0)
    y, a = refprep.prepare(x)
    assert 1.6 < a.trimmed_s < 2.0  # ~1 s each side minus 0.15 s padding
    assert 8.5 < a.duration_s < 9.6
    assert a.warnings == []
    rms_active = refprep.analyse(y).speech_dbfs
    assert abs(rms_active - refprep.TARGET_RMS_DB) < 1.0
    assert np.abs(y).max() <= refprep.PEAK_CEILING + 1e-6


def test_prepare_rejects_and_warns() -> None:
    with pytest.raises(refprep.ReferenceError, match="at least"):
        refprep.prepare(speechlike(1.5))
    with pytest.raises(refprep.ReferenceError, match="first 30 s"):
        refprep.prepare(speechlike(33.0))
    with pytest.raises(refprep.ReferenceError, match="silent"):
        refprep.prepare(np.zeros(RATE * 5, np.float32))
    _y, a = refprep.prepare(speechlike(5.0))
    assert any("short reference" in w for w in a.warnings)
    _y, a = refprep.prepare(speechlike(18.0))
    assert any("8-12 s" in w for w in a.warnings)
    _y, a = refprep.prepare(speechlike(9.0, noise=0.05))
    assert any("noise" in w for w in a.warnings)
    loud = np.clip(speechlike(9.0) * 4, -1, 1)
    _y, a = refprep.prepare(loud)
    assert any("clipped" in w for w in a.warnings)
    _y, a = refprep.prepare(speechlike(9.0), source_rate=16000)
    assert any("sample rate" in w for w in a.warnings)


def test_load_wav_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x = speechlike(4.0)
    for width, ch in ((2, 1), (3, 2)):
        y, rate = refprep.load(
            write_wav(tmp_path / f"w{width}{ch}.wav", x, width=width, channels=ch)
        )
        assert rate == RATE and len(y) == len(x)
        assert np.abs(y - x).max() < 1e-3
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(refprep.ReferenceError, match="ffmpeg"):
        refprep.load(write_wav(tmp_path / "r16.wav", x, rate=16000))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_load_resamples_with_ffmpeg(tmp_path: Path) -> None:
    x = speechlike(4.0)
    y, rate = refprep.load(write_wav(tmp_path / "r16.wav", x, rate=16000))
    seconds = len(x) / 16000  # the samples were written as 16 kHz
    assert rate == 16000 and abs(len(y) / RATE - seconds) < 0.05


# ---- profiles -------------------------------------------------------------------


@pytest.fixture
def voices_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path


def test_consent_rules() -> None:
    with pytest.raises(profiles.ProfileError):
        profiles.consent_record("maybe", None)
    with pytest.raises(profiles.ProfileError, match="consent-note"):
        profiles.consent_record("permission", "  ")
    assert profiles.consent_record("synthetic", None)["basis"] == "synthetic"
    c = profiles.consent_record("permission", "Alex agreed by email, 2026-12-01")
    assert c["basis"] == "permission" and c["statement"] and c["confirmed_at"].endswith("Z")


def test_profile_create_is_private_and_validated(voices_env: Path) -> None:
    c = profiles.consent_record("self", None)
    with pytest.raises(profiles.ProfileError, match="transcript"):
        profiles.create("Me", speechlike(9), RATE, "   ", c, {})
    with pytest.raises(profiles.ProfileError, match="speaker tags"):
        profiles.create("Me", speechlike(9), RATE, "<|speaker:1|> hi", c, {})
    with pytest.raises(profiles.ProfileError):
        profiles.create("../evil", speechlike(9), RATE, "hello", c, {})
    p = profiles.create("My Voice", speechlike(9), RATE, "Hello  there.", c, {"kind": "file"})
    assert p.dir.name == "my-voice" and p.transcript == "Hello there."
    assert stat.S_IMODE(p.dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(p.reference_path.stat().st_mode) == 0o600
    with wave.open(str(p.reference_path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
    with pytest.raises(profiles.ProfileError, match="exists"):
        profiles.create("My Voice", speechlike(9), RATE, "x", c, {})
    assert profiles.get("my voice").name == "My Voice"


def test_export_import_and_delete(voices_env: Path) -> None:
    c = profiles.consent_record("self", None)
    profiles.create("Narrator", speechlike(9), RATE, "A line.", c, {})
    profiles.set_default("Narrator")
    out = profiles.export("Narrator", voices_env / "n.zip")
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    imported = profiles.import_zip(
        out, profiles.consent_record("permission", "my own export"), name="Narrator 2"
    )
    assert imported.transcript == "A line." and len(imported.data["consent_history"]) == 2
    bad = voices_env / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("profile.json", "{}")
        z.writestr("reference.wav", b"x")
        z.writestr("../evil.sh", "rm -rf /")
    with pytest.raises(profiles.ProfileError, match="unexpected files"):
        profiles.import_zip(bad, c)
    profiles.delete("Narrator")
    assert profiles.default_name() is None
    assert [p.name for p in profiles.all_profiles()] == ["Narrator 2"]


# ---- recording (fake pw-record) ----------------------------------------------------


def fake_pw_record(bin_dir: Path, seconds_available: float | None = None) -> None:
    bin_dir.mkdir(exist_ok=True)
    limit = "None" if seconds_available is None else str(seconds_available)
    script = bin_dir / "pw-record"
    script.write_text(
        f"""#!{sys.executable}
import sys, numpy as np
assert "--raw" in sys.argv and sys.argv[-1] == "-"
rate = int(sys.argv[sys.argv.index("--rate") + 1])
limit = {limit}
t = np.arange(rate // 10) / rate
chunk = (0.3 * np.sin(2 * np.pi * 150 * t)).astype("<f4").tobytes()
sent = 0.0
try:
    while limit is None or sent < limit:
        sys.stdout.buffer.write(chunk); sys.stdout.buffer.flush(); sent += 0.1
except BrokenPipeError:
    pass
"""
    )
    script.chmod(0o755)


def test_record_with_fake_pipewire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pw_record(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}")
    levels: list[float] = []
    x = record.record(4.0, on_level=lambda t, db: levels.append(db))
    assert len(x) == 4 * RATE and levels and max(levels) > -20
    stop_after = iter(range(1000))
    # one read returns 0.1 to 0.37 s of audio, so 16 reads are 1.6 to 5.9 s
    x = record.record(10.0, should_stop=lambda: next(stop_after) > 15)
    assert 0 < len(x) < 10 * RATE
    with pytest.raises(record.RecordError):
        record.record(1.0)


def test_record_reports_missing_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pw_record(tmp_path / "bin", seconds_available=0.0)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}")
    with pytest.raises(record.RecordError, match="no audio"):
        record.record(4.0)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(record.RecordError, match="not available"):
        record.record(4.0)


# ---- CLI with the fake Drama 3 server --------------------------------------------------


def test_voices_cli_and_tts_integration(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clip = write_wav(env / "me.wav", speechlike(9.0))
    rc, doc = run_json(
        [
            "voices",
            "create",
            "Me",
            "--audio",
            str(clip),
            "--transcript",
            "Hello there.",
            "--consent",
            "self",
        ],
        capsys,
    )
    assert rc == 0 and doc["consent"]["basis"] == "self"
    rc, doc = run_json(["voices", "check", "--audio", str(clip)], capsys)
    assert rc == 0 and doc["warnings"] == []
    rc, doc = run_json(
        [
            "voices",
            "create",
            "Them",
            "--audio",
            str(clip),
            "--transcript",
            "Hi.",
            "--consent",
            "permission",
        ],
        capsys,
    )
    assert rc == 2 and "consent-note" in doc["message"]
    run_json(
        [
            "voices",
            "create",
            "Them",
            "--audio",
            str(clip),
            "--transcript",
            "Hi.",
            "--consent",
            "permission",
            "--consent-note",
            "Sam agreed in writing",
        ],
        capsys,
    )

    # default voice is used by tts automatically (consent was recorded with the profile)
    rc, doc = run_json(["voices", "use", "Me"], capsys)
    assert rc == 0 and doc["default"] == "Me"
    rc, doc = run_json(["tts", "--text", "One line.", "-o", str(env / "a.wav")], capsys)
    assert rc == 0 and doc["voices"] == {"0": "voice:Me"}
    sent = requests_sent(env)
    assert sent[-1]["speaker_ref_text"] == "Hello there." and sent[-1]["speaker_ref_b64"]

    # per-speaker voices; speaker 1's transcript carries its tag
    rc, doc = run_json(
        [
            "tts",
            "--text",
            "Narration. <|speaker:1|> A reply.",
            "-o",
            str(env / "b.wav"),
            "--voice",
            "1=Them",
        ],
        capsys,
    )
    # the default voice still narrates speaker 0 when another speaker gets a voice
    assert rc == 0 and doc["voices"] == {"0": "voice:Me", "1": "voice:Them"}
    last_two = requests_sent(env)[-2:]
    assert last_two[0]["speaker_ref_text"] == "Hello there."
    assert last_two[1]["speaker_ref_text"] == "<|speaker:1|> Hi."

    # --voice none: no default voice, no reference
    rc, doc = run_json(
        ["tts", "--text", "Plain.", "-o", str(env / "c.wav"), "--voice", "none"], capsys
    )
    assert rc == 0 and doc["voices"] == {} and "speaker_ref_b64" not in requests_sent(env)[-1]

    rc, doc = run_json(["voices", "preview", "Me"], capsys)
    assert rc == 0 and Path(doc["output"]).parent.name == "me"
    assert stat.S_IMODE(Path(doc["output"]).stat().st_mode) == 0o600

    rc, doc = run_json(["voices", "delete", "Me"], capsys)
    assert rc == 3
    rc, doc = run_json(["voices", "delete", "Me", "--yes"], capsys)
    assert rc == 0
    rc, doc = run_json(["voices", "list"], capsys)
    assert [v["name"] for v in doc["voices"]] == ["Them"] and doc["default"] is None


def test_voices_record_cli(
    env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pw_record(env / "bin")
    monkeypatch.setenv("PATH", f"{env / 'bin'}")

    # a continuous tone is "speech" to the checks; the point is the plumbing
    rc, doc = run_json(
        ["voices", "record", "Mic", "--seconds", "9", "--passage", "1", "--consent", "self"], capsys
    )
    assert rc == 0, doc
    assert doc["reference"]["transcript"] == record.PASSAGES[1]
    assert doc["source"]["kind"] == "recording"
