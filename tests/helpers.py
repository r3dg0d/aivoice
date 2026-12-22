"""Shared test helpers: tiny GGUF files, a fake llama.cpp runtime, CLI JSON runner."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

from aivoice.cli import main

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


def requests_sent(base: Path) -> list[dict[str, object]]:
    p = base / "requests.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def run_json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, object]]:
    rc = main(["--json", *argv])
    out = capsys.readouterr().out.strip().splitlines()
    return rc, json.loads(out[-1]) if out else {}


# ---- unit ------------------------------------------------------------------
