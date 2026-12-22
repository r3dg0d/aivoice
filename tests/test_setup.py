from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from aivoice import cloning_decoder, llamacpp
from aivoice.drama3 import store
from aivoice.drama3.runtime import Drama3Error, find_runtime
from tests.helpers import run_json, write_gguf


def _tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """A pretend GitHub release; returns {asset name: bytes}, editable by the test."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(llamacpp, "driver_major", lambda: 620)
    monkeypatch.setattr(llamacpp.platform, "machine", lambda: "x86_64")
    files = {
        "llama.tar.gz": _tar({"llama-b1/llama-server": b"#!/bin/sh\n"}),
        "cudart.tar.gz": _tar({"cudart-llama-b1/libcudart.so.13": b"x"}),
    }
    assets = tuple(
        llamacpp.Asset(n, len(d), hashlib.sha256(d).hexdigest()) for n, d in files.items()
    )
    monkeypatch.setattr(llamacpp, "ASSETS", {("x86_64", "13.5"): assets})
    real = httpx.Client

    def client(**kw: Any) -> httpx.Client:
        return real(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, content=files[r.url.path.rsplit("/", 1)[1]])
            ),
            **kw,
        )

    monkeypatch.setattr(httpx, "Client", client)
    return files


def test_runtime_install_asks_first_then_works(
    release: dict[str, bytes], capsys: pytest.CaptureFixture[str]
) -> None:
    rc, doc = run_json(["runtime", "install"], capsys)
    assert rc == 3 and doc["installed"] is False
    assert doc["download_bytes"] == sum(map(len, release.values()))
    assert not llamacpp.target().exists()
    rc, doc = run_json(["runtime", "install", "--yes"], capsys)
    assert rc == 0 and doc["installed"] is True
    rt = find_runtime()
    assert rt.server == llamacpp.target() / "llama-b1" / "llama-server"
    assert any(d.name.startswith("cudart-") for d in rt.lib_dirs)
    left = [p.name for p in llamacpp.target().parent.rglob("*") if p.name.endswith(".gz")]
    assert left == []  # archives are removed after unpacking
    rc, _ = run_json(["runtime", "remove"], capsys)
    assert rc == 3 and llamacpp.target().exists()
    rc, doc = run_json(["runtime", "remove", "--yes"], capsys)
    assert rc == 0 and doc["removed"] and not llamacpp.target().exists()


def test_runtime_rejects_tampered_and_escaping_archives(
    release: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = release["llama.tar.gz"]
    release["llama.tar.gz"] = good[:-1] + b"X"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        llamacpp.install()
    evil = _tar({"llama-b1/llama-server": b"x", "../../escape": b"x"})
    release["llama.tar.gz"] = evil
    old = llamacpp.ASSETS[("x86_64", "13.5")]
    pinned = llamacpp.Asset("llama.tar.gz", len(evil), hashlib.sha256(evil).hexdigest())
    monkeypatch.setattr(llamacpp, "ASSETS", {("x86_64", "13.5"): (pinned, old[1])})
    with pytest.raises(tarfile.FilterError):
        llamacpp.install()
    assert not llamacpp.target().exists() and not list(tmp_path.rglob("escape"))


def test_runtime_variant_follows_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llamacpp.platform, "machine", lambda: "x86_64")
    for driver, cuda in ((620, "13.5"), (580, "13.5"), (570, "12.8")):
        monkeypatch.setattr(llamacpp, "driver_major", lambda d=driver: d)
        assert llamacpp.choose()[0] == cuda
    monkeypatch.setattr(llamacpp, "driver_major", lambda: None)
    with pytest.raises(Drama3Error, match="NVIDIA"):
        llamacpp.choose()


def test_benchmark_with_fake_server(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, doc = run_json(["benchmark", "--runs", "2"], capsys)
    assert rc == 0, doc
    assert doc["plain"]["runs"] == 2 and doc["cloned"]["reference_s"] > 0  # type: ignore[index]
    assert doc["load_s"] is not None and doc["server_ram_gb"] is not None
    sent = [json.loads(x) for x in (env / "requests.jsonl").read_text().splitlines()]
    assert len(sent) == 5 and ["speaker_ref_b64" in r for r in sent] == [False] * 3 + [True] * 2


def test_cloning_decoder_converts_only_our_shards(
    env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    template = env / "enc.gguf"
    write_gguf(
        template,
        {
            "general.architecture": "clip",
            "clip.gen.audio.projector_type": "drama3_gen",
            "clip.has_audio_encoder": True,
        },
        ["a.codec.enc"],
    )
    conv = env / "llama"
    conv.mkdir()
    (conv / "convert_hf_to_gguf.py").write_text(
        "import json, shutil, sys, pathlib\n"
        "view = pathlib.Path(sys.argv[1])\n"
        "m = json.loads((view / 'model.safetensors.index.json').read_text())['weight_map']\n"
        "assert m == {'a': 'model-00014-of-00015.safetensors'}, m\n"
        f"shutil.copy({str(template)!r}, sys.argv[sys.argv.index('--outfile') + 1])\n"
    )

    def fake_download(dest: Path) -> None:
        dest.mkdir(parents=True)
        for n in (*cloning_decoder.SMALL, *cloning_decoder.LARGE):
            (dest / n).write_text("{}")
        weights = {
            "a": "model-00014-of-00015.safetensors",
            "b": "model-00007-of-00015.safetensors",
        }
        (dest / cloning_decoder.INDEX).write_text(json.dumps({"weight_map": weights}))

    monkeypatch.setattr(cloning_decoder, "download", fake_download)
    assert cloning_decoder.main(["--converter", str(conv)]) == 3  # asks first
    assert not cloning_decoder.source_dir().exists()
    assert cloning_decoder.main(["--converter", str(conv), "--yes"]) == 0, sys.stderr
    pkg = next(p for p in store.packages() if p.manifest["label"] == "local")
    assert pkg.files[0]["can_clone"]
    assert pkg.manifest["provenance"]["source_revision"] == cloning_decoder.REVISION
    assert not cloning_decoder.source_dir().exists()  # the 9.9 GB download is cleaned up
