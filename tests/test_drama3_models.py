from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from aivoice.cli import main
from aivoice.download import DownloadError
from aivoice.drama3 import catalog, store
from aivoice.drama3.runtime import Drama3Error, find_weights
from aivoice.resumable import fetch
from tests.test_drama3 import write_gguf

SHA = "a" * 40


def gguf_bytes(tmp: Path, kv: dict[str, object], tensors: list[str], pad: int = 0) -> bytes:
    p = tmp / "x.gguf"
    write_gguf(p, kv, tensors)
    return p.read_bytes() + b"\0" * pad


class FakeHub:
    """Hugging Face API + file server (Range aware) for one test."""

    def __init__(self, tmp: Path) -> None:
        backbone = {"general.architecture": "qwen35moe", "general.name": "drama-3"}
        enc = {
            "general.architecture": "clip",
            "clip.gen.audio.projector_type": "drama3_gen",
            "clip.has_audio_encoder": True,
        }
        dec = {"general.architecture": "clip", "clip.gen.audio.projector_type": "drama3_gen"}
        self.files: dict[str, dict[str, bytes]] = {
            "ggml-org/drama-3-GGUF": {
                "drama-3-Q4_K_M.gguf": gguf_bytes(tmp, backbone, ["blk.0.a"], 3000),
                "drama-3-Q8_0-00001-of-00002.gguf": gguf_bytes(tmp, backbone, ["blk.0.a"], 100),
                "drama-3-Q8_0-00002-of-00002.gguf": b"\0" * 200,
                "mmproj-drama-3-BF16.gguf": gguf_bytes(tmp, dec, ["a.gen.x"], 500),
                "README.md": b"# readme",
            },
            "someone/Drama-3-GGUF": {
                "drama-3-Q4_K_M.gguf": gguf_bytes(tmp, backbone, ["blk.0.a"], 2000),
                "mmproj-drama-3-enc-BF16.gguf": gguf_bytes(tmp, enc, ["a.gen.x", "a.codec.e"], 400),
            },
        }
        self.cards = {
            "ggml-org/drama-3-GGUF": (
                {"license": "other", "base_model": ["fishaudio/drama-3"]},
                "other",
            ),
            "someone/Drama-3-GGUF": ({"license": "apache-2.0"}, "apache-2.0"),
        }
        self.requests: list[httpx.Request] = []
        self.ignore_range = False
        self.corrupt: set[str] = set()

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        path = req.url.path
        if path == "/api/models":
            items = [
                {
                    "id": rid,
                    "downloads": 10 if rid.startswith("ggml") else 99,
                    "tags": ["gguf", "base_model:quantized:fishaudio/drama-3", f"license:{lic}"],
                }
                for rid, (_c, lic) in self.cards.items()
            ]
            items.append({"id": "mlx-community/drama-3-4bit", "tags": ["mlx", "license:other"]})
            return httpx.Response(200, json=items)
        m = re.fullmatch(r"/api/models/([^/]+/[^/]+)", path)
        if m:
            rid = m.group(1)
            if rid not in self.files:
                return httpx.Response(404)
            card, lic = self.cards[rid]
            sib = []
            for name, data in self.files[rid].items():
                if name.endswith(".gguf"):
                    sib.append(
                        {
                            "rfilename": name,
                            "size": len(data),
                            "lfs": {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
                        }
                    )
                else:
                    sib.append({"rfilename": name, "size": len(data)})
            sib.append({"rfilename": "../escape.gguf", "size": 1})
            return httpx.Response(
                200,
                json={
                    "id": rid,
                    "sha": SHA,
                    "tags": ["gguf", f"license:{lic}", "base_model:quantized:fishaudio/drama-3"],
                    "cardData": card,
                    "siblings": sib,
                    "gated": False,
                },
            )
        m = re.fullmatch(r"/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/(.+)", path)
        if m and m.group(2) == SHA:
            data = self.files[m.group(1)][m.group(3)]
            if m.group(3) in self.corrupt:
                data = data[:-1] + b"X"
            rng = req.headers.get("range")
            if rng and not self.ignore_range:
                start, _, end = rng.removeprefix("bytes=").partition("-")
                s0, e0 = int(start), int(end) if end else len(data) - 1
                return httpx.Response(206, content=data[s0 : e0 + 1])
            return httpx.Response(200, content=data)
        return httpx.Response(404)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    for var in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR"):
        (tmp_path / var).mkdir()
        monkeypatch.setenv(var, str(tmp_path / var))
    gen = tmp_path / "gen"
    gen.mkdir()
    fake = FakeHub(gen)
    real = httpx.Client

    def client(*a: Any, **kw: Any) -> httpx.Client:
        kw.pop("transport", None)
        return real(*a, transport=httpx.MockTransport(fake.handler), **kw)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setattr(
        catalog,
        "probe_hardware",
        lambda: catalog.Hardware(24 << 30, 18 << 30, 32 << 30, 24 << 30, "GPU"),
    )
    yield fake


def run_json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    rc = main(["--json", *argv])
    out = capsys.readouterr().out.strip().splitlines()
    return rc, json.loads(out[-1]) if out else {}


# ---- catalogue ---------------------------------------------------------------


def test_search_labels_and_licence_conflicts(
    hub: FakeHub, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, doc = run_json(["models", "search"], capsys)
    assert rc == 0
    hits = {h["id"]: h for h in doc["hits"]}
    assert hits["fishaudio/drama-3"]["label"] == "official"  # base model always listed
    assert not hits["fishaudio/drama-3"]["runnable"]
    assert hits["ggml-org/drama-3-GGUF"]["label"] == "llama.cpp"
    assert hits["someone/Drama-3-GGUF"]["label"] == "community"
    assert hits["someone/Drama-3-GGUF"]["license_conflict"] is True
    assert hits["ggml-org/drama-3-GGUF"]["license_conflict"] is False
    assert hits["mlx-community/drama-3-4bit"]["runnable"] is False
    order = [h["label"] for h in doc["hits"]]
    assert order == sorted(order, key={"official": 0, "llama.cpp": 1, "community": 2}.get)


def test_info_groups_quants_shards_and_probes_cloning(
    hub: FakeHub, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, doc = run_json(["models", "info", "ggml-org/drama-3-GGUF"], capsys)
    assert rc == 0
    bb = {v["name"]: v for v in doc["backbones"]}
    assert set(bb) == {"Q4_K_M", "Q8_0"} and len(bb["Q8_0"]["files"]) == 2
    assert [m["can_clone"] for m in doc["mmprojs"]] == [False]
    assert any("cannot clone" in n for n in doc["notes"])
    assert all(".." not in f["path"] for v in doc["backbones"] for f in v["files"])
    assert doc["estimates"]["Q4_K_M"]["kind"] == "estimate"
    # cloning support was read with a Range request, not a full download
    assert any(r.headers.get("range", "").startswith("bytes=0-") for r in hub.requests)
    rc, doc = run_json(["models", "info", "someone/Drama-3-GGUF"], capsys)
    assert doc["mmprojs"][0]["can_clone"] is True
    assert any("does not apply" in n for n in doc["notes"]) and any(
        "community" in n for n in doc["notes"]
    )


def test_estimates() -> None:
    hw = catalog.Hardware(24 << 30, 18 << 30, 32 << 30, 24 << 30, "GPU")
    e = catalog.estimate(20_000_000_000, 3_000_000_000, hw)
    assert e["fits"] and e["experts_in_ram_gb"] > 0 and "RAM" in e["verdict"]
    assert catalog.estimate(5_000_000_000, 1, hw)["verdict"] == "fits entirely on the GPU"
    small = catalog.Hardware(8 << 30, 6 << 30, 32 << 30, 24 << 30, "GPU")
    assert catalog.estimate(20_000_000_000, 1, small)["fits"] is False
    lowram = catalog.Hardware(24 << 30, 18 << 30, 16 << 30, 8 << 30, "GPU")
    assert "RAM" in catalog.estimate(20_000_000_000, 1, lowram)["verdict"]
    assert catalog.estimate(1, 1, catalog.Hardware())["fits"] is None


# ---- downloads ---------------------------------------------------------------


def _blob(hub: FakeHub, name: str) -> tuple[str, bytes]:
    data = hub.files["ggml-org/drama-3-GGUF"][name]
    return f"https://huggingface.co/ggml-org/drama-3-GGUF/resolve/{SHA}/{name}", data


def test_fetch_resumes_with_range(hub: FakeHub, tmp_path: Path) -> None:
    url, data = _blob(hub, "drama-3-Q4_K_M.gguf")
    dest = tmp_path / "XDG_DATA_HOME" / "dl" / "f.gguf"
    dest.parent.mkdir(parents=True)
    (dest.parent / "f.gguf.part").write_bytes(data[:1000])
    got = fetch(url, dest, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert got.resumed_from == 1000 and dest.read_bytes() == data
    assert hub.requests[-1].headers["range"] == "bytes=1000-"
    again = fetch(url, dest, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert again.skipped


def test_fetch_restarts_when_range_ignored_and_rejects_bad_hash(
    hub: FakeHub, tmp_path: Path
) -> None:
    url, data = _blob(hub, "drama-3-Q4_K_M.gguf")
    d = tmp_path / "XDG_DATA_HOME" / "dl"
    d.mkdir(parents=True)
    (d / "f.gguf.part").write_bytes(b"garbage" * 10)
    hub.ignore_range = True
    got = fetch(url, d / "f.gguf", size=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert got.resumed_from == 0 and (d / "f.gguf").read_bytes() == data
    hub.corrupt.add("drama-3-Q4_K_M.gguf")
    with pytest.raises(DownloadError, match="SHA-256 mismatch"):
        fetch(url, d / "g.gguf", size=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert not (d / "g.gguf.part").exists() and not (d / "g.gguf").exists()


def test_fetch_checks_disk_space(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    url, data = _blob(hub, "drama-3-Q4_K_M.gguf")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(1, 1, 10))  # type: ignore[attr-defined]
    with pytest.raises(DownloadError, match="disk space"):
        fetch(url, tmp_path / "XDG_DATA_HOME" / "f.gguf", size=len(data), sha256="0" * 64)


def test_fetch_cancel_keeps_part(hub: FakeHub, tmp_path: Path) -> None:
    url, data = _blob(hub, "drama-3-Q4_K_M.gguf")
    dest = tmp_path / "XDG_DATA_HOME" / "c.gguf"
    with pytest.raises(DownloadError) as exc:
        fetch(
            url,
            dest,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            should_cancel=lambda: True,
        )
    assert exc.value.cancelled


# ---- CLI flow ------------------------------------------------------------------


def test_download_use_list_remove_flow(hub: FakeHub, capsys: pytest.CaptureFixture[str]) -> None:
    rc, doc = run_json(["models", "download", "ggml-org/drama-3-GGUF"], capsys)
    assert rc == 3 and doc["kind"] == "aivoice.models.plan"  # needs --yes
    assert doc["backbone"]["name"] == "Q4_K_M" and doc["license_conflict"] is False
    assert not any("/resolve/" in str(r.url) and "range" not in r.headers for r in hub.requests)

    rc, doc = run_json(["models", "download", "ggml-org/drama-3-GGUF", "--yes", "--use"], capsys)
    assert rc == 0, doc
    pkg = doc["package"]
    assert pkg["label"] == "llama.cpp" and pkg["revision"] == SHA
    roles = {f["role"]: f for f in pkg["files"]}
    assert roles["mmproj"]["can_clone"] is False and roles["backbone"]["variant"] == "Q4_K_M"
    assert doc["active"]["backbone"]["variant"] == "Q4_K_M"

    w = find_weights()  # the backend now uses exactly the active selection
    assert w.model.name == "drama-3-Q4_K_M.gguf" and not w.can_clone

    # a second package: community needs explicit opt-in
    rc, doc = run_json(
        ["models", "download", "someone/Drama-3-GGUF", "--yes", "--quant", "none"], capsys
    )
    assert rc == 1 and "community" in doc["message"]
    rc, doc = run_json(
        [
            "models",
            "download",
            "someone/Drama-3-GGUF",
            "--yes",
            "--quant",
            "none",
            "--allow-community",
        ],
        capsys,
    )
    assert rc == 0
    community = doc["package"]["key"]

    # mix: backbone from ggml-org, cloning mmproj from the community package
    rc, doc = run_json(["models", "use", "ggml-org", "--mmproj-package", community], capsys)
    assert rc == 0 and doc["active"]["mmproj"]["can_clone"] is True
    assert find_weights().can_clone

    rc, doc = run_json(["models", "list"], capsys)
    active = [f for p in doc["packages"] for f in p["files"] if f["active"]]
    assert {f["role"] for f in active} == {"backbone", "mmproj"}

    rc, doc = run_json(["models", "verify"], capsys)
    assert rc == 0 and doc["ok"]

    # removal: plan without --yes, refused while active
    rc, doc = run_json(["models", "remove", community], capsys)
    assert rc == 3
    rc, doc = run_json(["models", "remove", community, "--yes"], capsys)
    assert rc == 1 and "active" in doc["message"]
    rc, doc = run_json(["models", "use", "ggml-org"], capsys)  # back to its own mmproj
    assert rc == 0 and doc["active"]["mmproj"]["can_clone"] is False
    rc, doc = run_json(["models", "remove", community, "--yes"], capsys)
    assert rc == 0 and doc["bytes"] > 0
    assert all(p.key != community for p in store.packages())


def test_tamper_and_missing_active_are_reported(
    hub: FakeHub, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, doc = run_json(["models", "download", "ggml-org/drama-3-GGUF", "--yes", "--use"], capsys)
    assert rc == 0
    path = Path(doc["active"]["backbone"]["path"])
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    rc, doc = run_json(["models", "verify"], capsys)
    assert rc == 1 and not doc["ok"]
    path.unlink()
    with pytest.raises(Drama3Error, match="will not substitute"):
        find_weights()


def test_import_local_converted_mmproj(
    hub: FakeHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "mmproj-enc.gguf"
    write_gguf(
        src,
        {
            "general.architecture": "clip",
            "clip.gen.audio.projector_type": "drama3_gen",
            "clip.has_audio_encoder": True,
        },
        ["a.codec.enc"],
    )
    rc, doc = run_json(
        [
            "models",
            "import",
            str(src),
            "--name",
            "drama3-encoder",
            "--source-repo",
            "fishaudio/drama-3",
            "--converter",
            "llama.cpp b1",
        ],
        capsys,
    )
    assert rc == 0
    pkg = doc["package"]
    assert pkg["label"] == "local" and pkg["files"][0]["can_clone"] is True
    assert pkg["provenance"]["source_repo"] == "fishaudio/drama-3"
    assert src.exists()  # copied, not moved
    bad = tmp_path / "other.gguf"
    write_gguf(bad, {"general.architecture": "llama", "general.name": "llama-3"}, [])
    rc, doc = run_json(["models", "import", str(bad), "--name", "x"], capsys)
    assert rc == 1 and "not a Drama 3" in doc["message"]
