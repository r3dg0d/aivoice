"""Isolated conversion worker: untrusted ``.pth`` -> safetensors + metadata.

Run only as a subprocess (see ``convert.py``) under resource limits:
    python -I -m aivoice.models.worker IN.pth OUT_DIR

It reads the checkpoint with the restricted reader (no PyTorch, no code
execution), inspects compatibility, and writes ``model.safetensors`` and
``inspect.json`` into OUT_DIR. It prints one JSON line with the result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from aivoice.models.inspect import inspect_model
from aivoice.models.safeload import Tensor, UnsafeCheckpoint, load_checkpoint, plain, tensors
from aivoice.models.safetensors_io import write
from aivoice.storage import write_json


def convert(src: Path, out: Path) -> dict[str, Any]:
    obj = load_checkpoint(str(src))
    if not isinstance(obj, dict):
        raise UnsafeCheckpoint("checkpoint is not a dictionary")
    # Inference files keep weights under "weight"; training files under "model".
    weights_obj = obj.get("weight", obj.get("model", obj))
    weights = {k: v for k, v in tensors(weights_obj).items() if isinstance(v, Tensor)}
    if not weights:
        raise UnsafeCheckpoint("no tensors found")
    meta = plain({k: v for k, v in obj.items() if k not in ("weight", "model", "optimizer")})
    shapes = {k: tuple(int(x) for x in t.array.shape) for k, t in weights.items()}
    dtypes = {k: ("bf16" if t.bf16 else t.array.dtype.name) for k, t in weights.items()}
    report = inspect_model(shapes, dtypes, meta)
    if report.kind == "training":
        weights = {k: t for k, t in weights.items() if not k.startswith("enc_q.")}
    out.mkdir(parents=True, exist_ok=True)
    write(
        out / "model.safetensors",
        {k: (t.array, t.bf16) for k, t in weights.items()},
        {"source": "aivoice-safe-convert", "meta": json.dumps(meta)[:65536]},
    )
    doc = {"report": report.to_dict(), "meta": meta, "tensors": len(weights)}
    write_json(out / "inspect.json", doc)
    return doc


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(json.dumps({"ok": False, "error": "usage: worker IN.pth OUT_DIR"}))
        return 2
    try:
        doc = convert(Path(argv[0]), Path(argv[1]))
    except UnsafeCheckpoint as exc:
        print(json.dumps({"ok": False, "error": str(exc), "unsafe": True}))
        return 3
    except (OSError, MemoryError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps({"ok": True, "report": doc["report"], "tensors": doc["tensors"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
