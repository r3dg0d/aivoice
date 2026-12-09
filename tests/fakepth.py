"""Write PyTorch-format .pth files without PyTorch (test helper).

Produces the same ZIP layout and pickle opcodes torch.save uses: data.pkl
references storages through persistent ids and rebuilds tensors via
torch._utils._rebuild_tensor_v2.
"""

from __future__ import annotations

import io
import pickle
import sys
import types
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

_DT = {"<f2": "HalfStorage", "<f4": "FloatStorage", "<i8": "LongStorage"}


def _fake_modules() -> tuple[types.ModuleType, types.ModuleType]:
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch._utils")
    for name in set(_DT.values()):
        cls = type(name, (), {"__module__": "torch"})
        setattr(torch, name, cls)

    def _rebuild_tensor_v2(*a: Any) -> None: ...

    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2  # type: ignore[attr-defined]
    torch._utils = utils  # type: ignore[attr-defined]
    return torch, utils


class _Storage:
    def __init__(self, key: str, arr: np.ndarray[Any, Any]) -> None:
        self.key, self.arr = key, arr


class _Tensor:
    def __init__(
        self, storage: _Storage, shape: tuple[int, ...], stride: tuple[int, ...], offset: int = 0
    ):
        self.storage, self.shape, self.stride, self.offset = storage, shape, stride, offset

    def __reduce__(self) -> Any:
        fn = sys.modules["torch._utils"]._rebuild_tensor_v2
        return (fn, (self.storage, self.offset, self.shape, self.stride, False, OrderedDict()))


def write_pth(path: Path, obj: Any, extra_pickle: bytes | None = None) -> None:
    """Serialise obj (np.ndarray leaves become tensors) like torch.save."""
    torch, utils = _fake_modules()
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = torch, utils
    storages: dict[str, _Storage] = {}
    try:

        def conv(o: Any) -> Any:
            if isinstance(o, np.ndarray):
                st = _Storage(str(len(storages)), np.ascontiguousarray(o).ravel())
                storages[st.key] = st
                strides = tuple(s // o.itemsize for s in np.ascontiguousarray(o).strides)
                return _Tensor(st, tuple(o.shape), strides)
            if isinstance(o, dict):
                return OrderedDict((k, conv(v)) for k, v in o.items())
            return o

        class P(pickle.Pickler):
            def persistent_id(self, o: Any) -> Any:
                if isinstance(o, _Storage):
                    return (
                        "storage",
                        getattr(torch, _DT[o.arr.dtype.str]),
                        o.key,
                        "cpu",
                        o.arr.size,
                    )
                return None

        buf = io.BytesIO()
        P(buf, protocol=2).dump(conv(obj))
        data = extra_pickle if extra_pickle is not None else buf.getvalue()
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", data)
        zf.writestr("archive/version", "3\n")
        for key, st in storages.items():
            zf.writestr(f"archive/data/{key}", st.arr.tobytes())


def rvc_checkpoint(
    version: str = "v2", f0: bool = True, sr: int = 40000, hidden: int = 8
) -> dict[str, Any]:
    """A tiny state dict with RVC's tensor names and shapes (hidden scaled down)."""
    dim = 768 if version == "v2" else 256
    rates = {32000: [10, 4, 2, 2, 2], 40000: [10, 10, 2, 2], 48000: [10, 6, 2, 2, 2]}[sr]
    w: dict[str, Any] = {
        "enc_p.emb_phone.weight": np.ones((hidden, dim), "<f2"),
        "enc_p.emb_phone.bias": np.zeros(hidden, "<f2"),
        "dec.conv_pre.weight": np.ones((4, hidden, 7), "<f2"),
        "emb_g.weight": np.ones((1, 4), "<f2"),
        "flow.flows.0.pre.weight": np.ones((hidden, hidden // 2, 1), "<f2"),
    }
    if f0:
        w["enc_p.emb_pitch.weight"] = np.ones((256, hidden), "<f2")
        w["dec.m_source.l_linear.weight"] = np.ones((1, 1), "<f2")
    cfg = [
        1025,
        32,
        hidden,
        hidden,
        16,
        2,
        6,
        3,
        0,
        "1",
        [3, 7, 11],
        [[1, 3, 5]] * 3,
        rates,
        16,
        [16, 16, 4, 4],
        109,
        4,
        sr,
    ]
    return {
        "weight": w,
        "config": cfg,
        "info": "300epoch",
        "sr": f"{sr // 1000}k",
        "f0": int(f0),
        "version": version,
    }
