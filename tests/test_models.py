from __future__ import annotations

import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from aivoice.models import safetensors_io
from aivoice.models.convert import convert
from aivoice.models.inspect import inspect_index, inspect_model
from aivoice.models.safeload import Tensor, UnsafeCheckpoint, load_checkpoint, tensors

from .fakepth import rvc_checkpoint, write_pth


def _shapes(ckpt: dict) -> tuple[dict, dict]:  # type: ignore[type-arg]
    w = ckpt["weight"]
    return ({k: tuple(v.shape) for k, v in w.items()}, {k: v.dtype.name for k, v in w.items()})


# ---- restricted reader ---------------------------------------------------------


def test_reads_tensors_and_metadata(tmp_path: Path) -> None:
    p = tmp_path / "m.pth"
    write_pth(p, rvc_checkpoint("v2"))
    obj = load_checkpoint(str(p))
    t = tensors(obj["weight"])
    assert isinstance(t["enc_p.emb_phone.weight"], Tensor)
    assert t["enc_p.emb_phone.weight"].array.shape == (8, 768)
    assert t["enc_p.emb_phone.weight"].array.dtype == np.float16
    assert obj["sr"] == "40k" and obj["version"] == "v2"


def test_non_contiguous_strides(tmp_path: Path) -> None:
    import io
    import pickle as pk

    from .fakepth import _fake_modules, _Storage, _Tensor

    base = np.arange(6, dtype="<f4")
    torch, utils = _fake_modules()
    import sys

    sys.modules["torch"], sys.modules["torch._utils"] = torch, utils
    try:
        st = _Storage("0", base)

        class P(pk.Pickler):
            def persistent_id(self, o: object) -> object:
                return (
                    ("storage", torch.FloatStorage, "0", "cpu", 6)
                    if isinstance(o, _Storage)
                    else None
                )

        buf = io.BytesIO()
        P(buf, protocol=2).dump({"t": _Tensor(st, (3, 2), (1, 3))})  # transposed view
    finally:
        sys.modules.pop("torch"), sys.modules.pop("torch._utils")
    p = tmp_path / "t.pth"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
        zf.writestr("archive/data/0", base.tobytes())
    arr = load_checkpoint(str(p))["t"].array
    assert arr.tolist() == base.reshape(2, 3).T.tolist()


class _Evil:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> object:
        import os

        return (os.system, (f"touch {self.marker}",))


def test_code_execution_is_refused(tmp_path: Path) -> None:
    marker = tmp_path / "pwned-marker"
    p = tmp_path / "evil.pth"
    write_pth(p, {"weight": {}}, extra_pickle=pickle.dumps({"weight": _Evil(marker)}, protocol=2))
    with pytest.raises(UnsafeCheckpoint, match="refusing"):
        load_checkpoint(str(p))
    assert not marker.exists()


def test_out_of_bounds_tensor_is_refused(tmp_path: Path) -> None:
    from .fakepth import _Storage

    p = tmp_path / "oob.pth"
    write_pth(p, {"weight": {"a": np.zeros(4, "<f4")}})
    # Rewrite the storage so it is shorter than the tensor claims.
    with zipfile.ZipFile(p) as zf:
        items = {n: zf.read(n) for n in zf.namelist()}
    items["archive/data/0"] = b"\0" * 4
    with zipfile.ZipFile(p, "w") as zf:
        for n, d in items.items():
            zf.writestr(n, d)
    with pytest.raises(UnsafeCheckpoint):
        load_checkpoint(str(p))
    assert _Storage  # helper imported for symmetry


def test_legacy_or_non_zip_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "legacy.pth"
    p.write_bytes(pickle.dumps({"a": 1}))
    with pytest.raises(UnsafeCheckpoint, match="legacy"):
        load_checkpoint(str(p))


# ---- inspector -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "f0", "sr", "arch"),
    [
        ("v2", True, 40000, "SynthesizerTrnMs768NSFsid"),
        ("v1", False, 32000, "SynthesizerTrnMs256NSFsid_nono"),
        ("v2", True, 48000, "SynthesizerTrnMs768NSFsid"),
    ],
)
def test_architecture_from_weights(version: str, f0: bool, sr: int, arch: str) -> None:
    ck = rvc_checkpoint(version, f0, sr)
    shapes, dtypes = _shapes(ck)
    meta = {k: v for k, v in ck.items() if k != "weight"}
    r = inspect_model(shapes, dtypes, meta)
    assert r.compatible, r.issues
    assert (r.architecture, r.version, r.f0, r.sample_rate) == (arch, version, f0, sr)
    assert r.hop_size == sr // 100


def test_filename_and_labels_are_not_trusted() -> None:
    ck = rvc_checkpoint("v1", True, 40000)
    shapes, dtypes = _shapes(ck)
    meta = {k: v for k, v in ck.items() if k != "weight"}
    meta["version"] = "v2"  # label lies; weights are v1
    meta["sr"] = "48k"
    r = inspect_model(shapes, dtypes, meta)
    assert r.version == "v1" and not r.compatible
    assert any("file says v2" in i for i in r.issues) and any("'sr' field" in i for i in r.issues)


def test_non_rvc_model() -> None:
    r = inspect_model({"fc.weight": (10, 10)}, {"fc.weight": "float32"}, {})
    assert not r.compatible and "not an RVC synthesizer" in r.issues[0]


def test_index_header(tmp_path: Path) -> None:
    p = tmp_path / "added.index"
    p.write_bytes(b"IwFl" + struct.pack("<iq", 768, 12345) + b"\0" * 32)
    assert inspect_index(p) == {
        "valid": True,
        "type": "IwFl",
        "dimension": 768,
        "vectors": 12345,
        "reason": None,
    }
    p.write_bytes(b"ELF\x7f" + b"\0" * 20)
    assert not inspect_index(p)["valid"]


# ---- safetensors and isolated conversion ---------------------------------------


def test_safetensors_roundtrip(tmp_path: Path) -> None:
    a = np.arange(12, dtype="<f2").reshape(3, 4)
    b = np.array([1, 2], dtype="<u2")
    safetensors_io.write(tmp_path / "x.safetensors", {"a": (a, False), "b": (b, True)}, {"k": "v"})
    out, meta = safetensors_io.load(tmp_path / "x.safetensors")
    assert out["a"].tolist() == a.tolist() and meta == {"k": "v"}
    assert safetensors_io.read_header(tmp_path / "x.safetensors")["b"]["dtype"] == "BF16"


def test_isolated_conversion(tmp_path: Path) -> None:
    src = tmp_path / "voice.pth"
    write_pth(src, rvc_checkpoint("v2", True, 40000))
    out = tmp_path / "out"
    res = convert(src, out)
    assert res.ok, res.error
    assert res.report and res.report["architecture"] == "SynthesizerTrnMs768NSFsid"
    weights, meta = safetensors_io.load(out / "model.safetensors")
    assert weights["enc_p.emb_phone.weight"].shape == (8, 768)
    assert '"version": "v2"' in meta["meta"]
    assert oct((out / "model.safetensors").stat().st_mode & 0o777) == "0o600"


def test_isolated_conversion_refuses_malicious_file(tmp_path: Path) -> None:
    marker = tmp_path / "pwned-marker"
    src = tmp_path / "evil.pth"
    write_pth(src, {"weight": {}}, extra_pickle=pickle.dumps({"weight": _Evil(marker)}, protocol=2))
    res = convert(src, tmp_path / "out")
    assert not res.ok and res.unsafe and "os" in (res.error or "")
    assert not marker.exists() and not (tmp_path / "out" / "model.safetensors").exists()
