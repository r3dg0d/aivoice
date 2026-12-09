from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from aivoice import __version__
from aivoice.archive import ArchiveError, extract
from aivoice.cli import main
from aivoice.download import DownloadError, download, normalize_link
from aivoice.providers.hf import HuggingFace

from .fakepth import rvc_checkpoint, write_pth

REV = "a" * 40


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return tmp_path


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any, str]:
    rc = main(["--json", *argv])
    cap = capsys.readouterr()
    lines = [x for x in cap.out.splitlines() if x.startswith("{")]
    return rc, json.loads(lines[-1]) if lines else None, cap.err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and __version__ in capsys.readouterr().out


# ---- fake Hugging Face ------------------------------------------------------------


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    pth = tmp_path / "src.pth"
    write_pth(pth, rvc_checkpoint("v2", True, 40000))
    model = pth.read_bytes()
    index = b"IwFl" + (768).to_bytes(4, "little") + (100).to_bytes(8, "little") + b"\0" * 64
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Voice/voice.pth", model)
        zf.writestr("Voice/added_IVF1_Flat.index", index)
        zf.writestr("Voice/readme.txt", "hi")
    archive = buf.getvalue()
    files = {"voice.pth": model, "added.index": index, "pack.zip": archive, "sample.wav": b"RIFF"}
    state: dict[str, Any] = {"files": files, "gets": [], "tamper": False}

    def sib(path: str) -> dict[str, Any]:
        data = files[path]
        return {
            "rfilename": path,
            "size": len(data),
            "lfs": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
        }

    def handler(req: httpx.Request) -> httpx.Response:
        state["gets"].append(str(req.url))
        path = req.url.path
        if path == "/api/models":
            params = req.url.params.get_list("filter")
            assert "rvc" in params
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "alice/fictional-narrator-rvc",
                        "tags": ["rvc", "license:mit", "en", "rvc-v2"],
                        "downloads": 50,
                        "likes": 3,
                    },
                    {"id": "bob/untagged", "tags": ["rvc"], "downloads": 9},
                ],
                headers={"Link": '<https://huggingface.co/api/models?cursor=x>; rel="next"'},
            )
        if path.startswith("/api/models/"):
            repo = path[len("/api/models/") :]
            sibs = [
                sib(p)
                for p in (
                    ["pack.zip", "sample.wav"]
                    if repo.endswith("zip")
                    else ["voice.pth", "added.index", "sample.wav"]
                )
            ]
            return httpx.Response(
                200,
                json={
                    "id": repo,
                    "sha": REV,
                    "author": repo.split("/")[0],
                    "cardData": {"license": "mit"},
                    "tags": ["rvc"],
                    "siblings": sibs,
                },
            )
        if f"/resolve/{REV}/" in path:
            name = path.rsplit("/", 1)[-1]
            data = files[name]
            if state["tamper"]:
                data = data[:-1] + b"X"
            return httpx.Response(200, content=data, headers={"content-length": str(len(data))})
        return httpx.Response(404)

    real = httpx.Client

    def client(*a: Any, **kw: Any) -> httpx.Client:
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    monkeypatch.setattr("aivoice.providers.hf.httpx.Client", client)
    monkeypatch.setattr("aivoice.download.httpx.Client", client)
    return state


def test_search_and_info(capsys: pytest.CaptureFixture[str], fake_hf: dict[str, Any]) -> None:
    rc, out, _ = run(capsys, "search", "narrator", "--language", "en")
    assert (
        rc == 0
        and out["hits"][0]["license"] == "mit"
        and out["hits"][0]["architecture_hint"] == "v2"
    )
    assert out["next_cursor"].startswith("https://huggingface.co/")
    rc, out, _ = run(capsys, "search", "--licensed-only")
    assert [h["id"] for h in out["hits"]] == ["alice/fictional-narrator-rvc"]
    rc, out, _ = run(capsys, "info", "alice/fictional-narrator-rvc")
    kinds = {f["path"]: f["kind"] for f in out["files"]}
    assert kinds == {"voice.pth": "model", "added.index": "index", "sample.wav": "sample"}
    assert all(f["sha256"] and f"/resolve/{REV}/" in f["url"] for f in out["files"])


def test_install_needs_yes_then_verifies_and_converts(
    capsys: pytest.CaptureFixture[str], fake_hf: dict[str, Any]
) -> None:
    rc, out, _ = run(capsys, "install", "alice/fictional-narrator-rvc")
    assert (
        rc == 3 and "--yes" in out["message"] and not any("/resolve/" in u for u in fake_hf["gets"])
    )
    rc, out, err = run(capsys, "install", "alice/fictional-narrator-rvc", "--yes", "--progress")
    assert rc == 0, err
    assert out["report"]["architecture"] == "SynthesizerTrnMs768NSFsid" and out["has_index"]
    src = out["source"]
    assert (
        src["revision"] == REV
        and src["license"] == "mit"
        and all(f["verified"] for f in src["files"])
    )
    path = Path(out["path"])
    assert (path / "model.safetensors").exists() and not list(path.glob("*.pth"))
    assert '"event": "download"' in err
    rc, out, _ = run(capsys, "favorite", out["name"], "on")
    assert out["favorite"]
    rc, out, _ = run(capsys, "list")
    assert len(out["models"]) == 1
    name = out["models"][0]["name"]
    rc, out, _ = run(capsys, "delete", name)
    assert rc == 3
    rc, out, _ = run(capsys, "delete", name, "--yes")
    assert rc == 0 and not Path(out["path"]).exists()


def test_install_from_archive(capsys: pytest.CaptureFixture[str], fake_hf: dict[str, Any]) -> None:
    rc, out, err = run(capsys, "install", "alice/voice-zip", "--yes")
    assert rc == 0, err
    assert out["has_index"] and out["report"]["version"] == "v2"


def test_tampered_download_is_rejected(
    capsys: pytest.CaptureFixture[str], fake_hf: dict[str, Any]
) -> None:
    fake_hf["tamper"] = True
    rc, out, _ = run(capsys, "install", "alice/fictional-narrator-rvc", "--yes")
    assert rc == 3 and "SHA-256 mismatch" in out["message"]
    rc, out, _ = run(capsys, "list")
    assert out["models"] == []


def test_import_file_refuses_incompatible(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    p = tmp_path / "other.pth"
    import numpy as np

    write_pth(p, {"weight": {"fc.weight": np.zeros((2, 2), "<f4")}})
    rc, out, _ = run(capsys, "import-file", str(p))
    assert rc == 3 and "not a compatible RVC model" in out["message"]


def test_index_dimension_must_match(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    p = tmp_path / "v1.pth"
    write_pth(p, rvc_checkpoint("v1", True, 40000))
    idx = tmp_path / "x.index"
    idx.write_bytes(b"IwFl" + (768).to_bytes(4, "little") + (1).to_bytes(8, "little"))
    rc, out, _ = run(capsys, "import-file", str(p), "--index", str(idx))
    assert rc == 3 and "different model version" in out["message"]


# ---- download and archive safety --------------------------------------------------


def test_link_rules() -> None:
    assert (
        normalize_link("https://huggingface.co/a/b/blob/main/x.pth")
        == "https://huggingface.co/a/b/resolve/main/x.pth"
    )
    with pytest.raises(DownloadError, match="Google Drive"):
        normalize_link("https://drive.google.com/file/d/abc/view")
    with pytest.raises(DownloadError, match="https"):
        normalize_link("http://example.com/x.pth")


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_download_limits_and_cancel(tmp_path: Path) -> None:
    big = b"x" * 5000
    c = _client(lambda r: httpx.Response(200, content=big))
    with pytest.raises(DownloadError, match="limit"):
        download("https://example.com/a.pth", tmp_path, max_bytes=100, expected_size=5000, client=c)
    with pytest.raises(DownloadError, match="limit"):
        download("https://example.com/a.pth", tmp_path, max_bytes=100, client=c)
    with pytest.raises(DownloadError, match="cancelled"):
        download(
            "https://example.com/a.pth",
            tmp_path,
            max_bytes=10**6,
            should_cancel=lambda: True,
            client=c,
        )
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".part")]


def test_hf_redirect_off_platform_is_refused(tmp_path: Path) -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.host == "huggingface.co":
            return httpx.Response(302, headers={"Location": "https://evil.example/x.pth"})
        return httpx.Response(200, content=b"x")

    with pytest.raises(DownloadError, match="unexpected host"):
        download(
            "https://huggingface.co/a/b/resolve/main/x.pth",
            tmp_path,
            max_bytes=10**6,
            client=_client(handler),
        )


def _zip(entries: dict[str, bytes], tmp_path: Path, symlink: str | None = None) -> Path:
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for n, d in entries.items():
            zf.writestr(n, d)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "/etc/passwd")
    return p


def test_archive_safety(tmp_path: Path) -> None:
    with pytest.raises(ArchiveError, match="unsafe path"):
        extract(_zip({"../evil.pth": b"x"}, tmp_path), tmp_path / "o1")
    with pytest.raises(ArchiveError, match="symlink"):
        extract(_zip({"a.pth": b"x"}, tmp_path, symlink="link.pth"), tmp_path / "o2")
    with pytest.raises(ArchiveError, match="compression ratio"):
        extract(_zip({"bomb.pth": b"\0" * 5_000_000}, tmp_path), tmp_path / "o3")
    ex = extract(
        _zip({"d/m.pth": b"m" * 10, "d/added_x.index": b"i", "notes.txt": b"t"}, tmp_path),
        tmp_path / "o4",
    )
    assert [p.name for p in ex.models] == ["m.pth"] and ex.skipped == ["notes.txt"]


def test_hf_details_rejects_bad_ids() -> None:
    hf = HuggingFace(client=_client(lambda r: httpx.Response(500)))
    with pytest.raises(Exception, match="invalid"):
        hf.details("../../etc")
