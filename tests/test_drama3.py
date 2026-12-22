from __future__ import annotations

import json
import os
import struct
import sys
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from aivoice.cli import main
from aivoice.drama3 import server
from aivoice.drama3.runtime import (
    Drama3Error,
    find_runtime,
    find_weights,
    load_drama3_settings,
)
from aivoice.drama3.text import SPEAKER_RE, frame_budget, segment
from aivoice.models.gguf import GGUFError, read_gguf

FAKE = Path(__file__).with_name("fakellama.py")


# ---- tiny GGUF writer ------------------------------------------------------


def _s(v: str) -> bytes:
    b = v.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, kv: dict[str, object], tensors: list[str]) -> None:
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += _s(k)
        if isinstance(v, bool):
            out += struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            out += struct.pack("<II", 4, v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_s(x) for x in v)
        else:
            out += struct.pack("<I", 8) + _s(str(v))
    for name in tensors:
        out += _s(name) + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<IQ", 0, 0)
    path.write_bytes(out)


def make_weights(root: Path, clone: bool = True) -> None:
    d = root / "drama3" / "ggml"
    d.mkdir(parents=True)
    write_gguf(
        d / "drama-3-Q4_K_M.gguf",
        {"general.architecture": "qwen35moe", "general.name": "drama-3", "general.file_type": 15},
        ["blk.0.x"],
    )
    write_gguf(
        d / "mmproj-drama-3-BF16.gguf",
        {"general.architecture": "clip", "clip.gen.audio.projector_type": "drama3_gen"},
        ["a.gen.code.embd"],
    )
    if clone:
        e = root / "drama3" / "local"
        e.mkdir(parents=True)
        write_gguf(
            e / "mmproj-drama-3-enc-BF16.gguf",
            {
                "general.architecture": "clip",
                "clip.gen.audio.projector_type": "drama3_gen",
                "clip.has_audio_encoder": True,
                "general.tags": ["a", "b"],
            },
            ["a.gen.code.embd", "a.codec.enc.entry.weight"],
        )


def make_runtime(root: Path) -> Path:
    b = root / "runtimes" / "llama.cpp-b1" / "llama-b1"
    b.mkdir(parents=True)
    srv = b / "llama-server"
    srv.write_text(
        f"#!{sys.executable}\nimport runpy; runpy.run_path({str(FAKE)!r}, run_name='__main__')\n"
    )
    srv.chmod(0o755)
    cud = root / "runtimes" / "llama.cpp-b1" / "cudart-llama-b1"
    cud.mkdir()
    (cud / "libcudart.so.13").write_bytes(b"")
    return srv


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    # short base path: UNIX socket paths are limited to ~108 bytes
    for var, sub in (
        ("XDG_DATA_HOME", "d"),
        ("XDG_CACHE_HOME", "c"),
        ("XDG_CONFIG_HOME", "f"),
        ("XDG_RUNTIME_DIR", "r"),
    ):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.delenv("NIX_LD_LIBRARY_PATH", raising=False)
    make_runtime(tmp_path / "d" / "aivoice")
    make_weights(tmp_path / "d" / "aivoice")
    yield tmp_path
    server.stop()


def requests_sent(base: Path) -> list[dict[str, object]]:
    p = base / "requests.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def run_json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, object]]:
    rc = main(["--json", *argv])
    out = capsys.readouterr().out.strip().splitlines()
    return rc, json.loads(out[-1]) if out else {}


# ---- unit ------------------------------------------------------------------


def test_gguf_reader(tmp_path: Path) -> None:
    p = tmp_path / "x.gguf"
    write_gguf(
        p, {"general.name": "drama-3", "n": 7, "flag": True, "tags": ["a"]}, ["a.codec.w", "b"]
    )
    info = read_gguf(p)
    assert info.get("general.name") == "drama-3" and info.get("n") == 7 and info.get("flag") is True
    assert info.get("tags") == ["a"] and info.has_prefix("a.codec.") and info.tensor_count == 2
    (tmp_path / "bad.gguf").write_bytes(b"GGML" + b"\0" * 20)
    with pytest.raises(GGUFError):
        read_gguf(tmp_path / "bad.gguf")
    (tmp_path / "trunc.gguf").write_bytes(p.read_bytes()[:30])
    with pytest.raises(GGUFError):
        read_gguf(tmp_path / "trunc.gguf")


def test_segment_carries_speaker_and_paragraphs() -> None:
    text = (
        "<|speaker:1|> First line here. Second line follows.\n\n"
        "Third paragraph without a tag. " + "Long sentence words. " * 40
    )
    segs = segment(text, max_chars=200)
    assert segs[0].text.startswith("<|speaker:1|>") and segs[0].paragraph_end
    assert all(s.text.startswith("<|speaker:1|>") and s.speaker == 1 for s in segs)
    assert all(len(SPEAKER_RE.sub("", s.text).strip()) <= 200 for s in segs)
    assert segs[-1].paragraph_end and not segs[1].paragraph_end
    joined = " ".join(SPEAKER_RE.sub("", s.text).strip() for s in segs)
    assert joined.split() == SPEAKER_RE.sub("", text).split()  # nothing lost or reordered
    with pytest.raises(ValueError):
        segment("   \n\n ")


def test_segment_splits_at_speaker_changes() -> None:
    segs = segment("Narration first. <|speaker:2|> [whispers] A line. <|speaker:0|> Back again.")
    assert [(s.speaker, s.text) for s in segs] == [
        (0, "<|speaker:0|> Narration first."),
        (2, "<|speaker:2|> [whispers] A line."),
        (0, "<|speaker:0|> Back again."),
    ]
    assert [s.paragraph_end for s in segs] == [False, False, True]
    with pytest.raises(ValueError, match="speaker:15"):
        segment("<|speaker:16|> Too many.")


def test_frame_budget_is_generous_and_bounded() -> None:
    assert frame_budget("Hi.") >= 80  # at least 4 s
    assert frame_budget("x" * 600) * 2048 / 44100 >= 600 / 15 * 2
    assert frame_budget("x" * 100000) == 3000


def test_discovery_prefers_cloning_mmproj(env: Path) -> None:
    rt = find_runtime()
    assert rt.server.name == "llama-server"
    assert any(d.name.startswith("cudart") for d in rt.lib_dirs)
    assert "cudart" in rt.env({})["LD_LIBRARY_PATH"]
    w = find_weights()
    assert w.can_clone and w.mmproj.name == "mmproj-drama-3-enc-BF16.gguf"


def test_discovery_rejects_wrong_files(env: Path) -> None:
    cfg = env / "f" / "aivoice"
    cfg.mkdir()
    other = env / "other.gguf"
    write_gguf(other, {"general.name": "llama-3", "general.architecture": "llama"}, [])
    (cfg / "config.toml").write_text(f'[drama3]\nmodel = "{other}"\n')
    with pytest.raises(Drama3Error, match="not a Drama 3"):
        find_weights(load_drama3_settings())
    (cfg / "config.toml").write_text("[drama3]\nctx = 99999\n")
    with pytest.raises(Drama3Error):
        load_drama3_settings()


# ---- server lifecycle -------------------------------------------------------


def test_server_start_reuse_stop(env: Path) -> None:
    rt, w = find_runtime(), find_weights()
    s = load_drama3_settings()
    st = server.start(rt, w, s)
    sock = Path(st.socket)
    assert sock.exists() and st.owned() and st.build == "fake-1"
    assert oct(sock.parent.stat().st_mode & 0o777) == "0o700"
    assert server.start(rt, w, s).pid == st.pid  # reused
    stat = server.status()
    assert stat["running"] and stat["healthy"]
    assert server.stop()
    assert not server.status()["running"] and not sock.exists()
    assert not server.stop()


def test_stop_never_signals_unrelated_process(env: Path) -> None:
    rt, w, s = find_runtime(), find_weights(), load_drama3_settings()
    st = server.start(rt, w, s)
    real_pid = st.pid
    # forge the state: same pid but a different start time (PID reuse)
    raw = json.loads((server.run_dir() / server.STATE_NAME).read_text())
    raw["start_time"] += 1
    (server.run_dir() / server.STATE_NAME).write_text(json.dumps(raw))
    assert not server.stop()  # refuses: not provably ours
    os.kill(real_pid, 0)  # still alive
    os.kill(real_pid, 15)


def test_server_refuses_wrong_model(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LLAMA_MODEL", "/elsewhere/other.gguf")
    with pytest.raises(Drama3Error, match="server reports model"):
        server.start(find_runtime(), find_weights(), load_drama3_settings())
    assert server.read_state() is None


def test_server_load_failure_reports_log(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LLAMA_FAIL", "1")
    with pytest.raises(Drama3Error, match="fake failure"):
        server.start(find_runtime(), find_weights(), load_drama3_settings(), timeout_s=10)


def test_server_args_are_private() -> None:
    from aivoice.drama3.runtime import Drama3Settings, Runtime, Weights

    a = server.server_args(
        Runtime(Path("/b"), ()),
        Weights(Path("/m.gguf"), Path("/p.gguf"), True, None),
        Drama3Settings(),
        Path("/r/s.sock"),
    )
    assert a[a.index("--host") + 1] == "/r/s.sock"
    assert "--offline" in a and "--no-webui" in a
    assert "--port" not in a


# ---- CLI end to end ----------------------------------------------------------


def test_tts_cli_end_to_end(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = env / "out.wav"
    rc, doc = run_json(
        [
            "tts",
            "--text",
            "Hello there. This is a test.\n\nNew paragraph.",
            "-o",
            str(out),
            "--seed",
            "5",
            "--max-chars",
            "50",
        ],
        capsys,
    )
    assert rc == 0, doc
    assert doc["kind"] == "aivoice.tts" and doc["attribution"] == "Built with Fish Audio"
    assert doc["cloned"] is False and doc["server_started"] is True
    assert len(doc["segments"]) == 2  # type: ignore[arg-type]
    with wave.open(str(out)) as w:
        assert w.getframerate() == 44100 and w.getsampwidth() == 2
        n = w.getnframes()
    assert abs(n / 44100 - doc["duration_s"]) < 0.01  # type: ignore[operator]
    sent = requests_sent(env)
    assert [r["seed"] for r in sent] == [5, 6]
    # voice anchoring: speaker 0's first take is the reference for its later segment
    assert "speaker_ref_b64" not in sent[0]
    assert sent[1]["speaker_ref_text"] == sent[0]["input"] and sent[1]["speaker_ref_b64"]
    assert [sg["reference"] for sg in doc["segments"]] == [None, "anchor:0"]  # type: ignore[union-attr]
    assert all(r["stream"] and r["response_format"] == "pcm" and "n_predict" in r for r in sent)
    assert server.read_state() is None  # ephemeral server stopped
    # refuses to overwrite
    rc, doc = run_json(["tts", "--text", "Hi.", "-o", str(out)], capsys)
    assert rc == 2 and doc["code"] == "error"


def test_tts_no_anchor(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, doc = run_json(
        [
            "tts",
            "--text",
            "One. <|speaker:1|> Two. <|speaker:0|> Three.",
            "-o",
            str(env / "a.wav"),
            "--no-anchor",
        ],
        capsys,
    )
    assert rc == 0 and not any("speaker_ref_b64" in r for r in requests_sent(env))
    rc, doc = run_json(
        ["tts", "--text", "One. <|speaker:1|> Two. <|speaker:0|> Three.", "-o", str(env / "b.wav")],
        capsys,
    )
    refs = [sg["reference"] for sg in doc["segments"]]  # type: ignore[union-attr]
    assert refs == [None, None, "anchor:0"]


def test_tts_clone_requires_consent(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref = env / "ref.wav"
    with wave.open(str(ref), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(np.zeros(4410, "<i2").tobytes())
    args = [
        "tts",
        "--text",
        "Hi.",
        "-o",
        str(env / "c.wav"),
        "--ref",
        str(ref),
        "--ref-text",
        "Hello.",
    ]
    rc, doc = run_json(args, capsys)
    assert rc == 3 and doc["code"] == "consent"
    assert requests_sent(env) == []  # nothing generated, server never started
    rc, doc = run_json([*args, "--consent", "--bits", "24"], capsys)
    assert rc == 0 and doc["cloned"] is True
    sent = requests_sent(env)
    assert sent[0]["speaker_ref_text"] == "Hello." and sent[0]["speaker_ref_b64"]
    with wave.open(str(env / "c.wav")) as w:
        assert w.getsampwidth() == 3


def test_tts_refuses_clone_without_encoder(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import shutil

    shutil.rmtree(env / "d" / "aivoice" / "drama3" / "local")
    ref = env / "ref.wav"
    ref.write_bytes(b"RIFF")
    rc, doc = run_json(
        [
            "tts",
            "--text",
            "Hi.",
            "-o",
            str(env / "c.wav"),
            "--ref",
            str(ref),
            "--ref-text",
            "x",
            "--consent",
        ],
        capsys,
    )
    assert rc == 3 and "codec encoder" in str(doc["message"])


def test_tts_server_error_is_reported(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, doc = run_json(["tts", "--text", "FAIL please.", "-o", str(env / "x.wav")], capsys)
    assert rc == 1 and "bad input" in str(doc["message"])
    assert not (env / "x.wav").exists()


def test_drama3_cli_status_start_stop(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, doc = run_json(["drama3", "status"], capsys)
    assert rc == 0 and doc["server"] == {"running": False} and doc["weights"]["can_clone"]  # type: ignore[index]
    rc, doc = run_json(["drama3", "start"], capsys)
    assert rc == 0 and doc["pid"]
    rc, doc = run_json(["tts", "--text", "Reuse.", "-o", str(env / "r.wav")], capsys)
    assert rc == 0 and doc["server_started"] is False
    assert server.read_state() is not None  # a server we did not start here stays up
    rc, doc = run_json(["drama3", "stop"], capsys)
    assert rc == 0 and doc["stopped"] is True
