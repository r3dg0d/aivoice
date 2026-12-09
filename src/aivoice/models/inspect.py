"""RVC compatibility inspector.

Identifies the architecture from tensor names and shapes and the stored model
configuration, never from the file name:

* content features: ``enc_p.emb_phone.weight`` is ``[hidden, 256]`` for RVC v1
  (HuBERT layer 9 + projection) and ``[hidden, 768]`` for RVC v2;
* pitch (f0) models have ``enc_p.emb_pitch`` and an NSF source module;
* sample rate from the config's last entry, checked against the ``sr`` field
  and the decoder's total upsampling (the hop size).
"""

from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Checkpoint "config" list layout used by RVC's synthesizers.
_CFG = (
    "spec_channels",
    "segment_size",
    "inter_channels",
    "hidden_channels",
    "filter_channels",
    "n_heads",
    "n_layers",
    "kernel_size",
    "p_dropout",
    "resblock",
    "resblock_kernel_sizes",
    "resblock_dilation_sizes",
    "upsample_rates",
    "upsample_initial_channel",
    "upsample_kernel_sizes",
    "spk_embed_dim",
    "gin_channels",
    "sr",
)
_SR_NAMES = {"32k": 32000, "40k": 40000, "48k": 48000}
# faiss index fourcc codes for flat and IVF-flat indexes RVC writes.
INDEX_FOURCC = {b"IxFI", b"IxF2", b"IxFl", b"IwFl", b"IwFL", b"IwF2"}


@dataclass
class Report:
    compatible: bool
    architecture: str | None = None
    version: str | None = None  # v1 | v2
    f0: bool | None = None
    sample_rate: int | None = None
    content_dim: int | None = None
    hidden_channels: int | None = None
    speakers: int | None = None
    hop_size: int | None = None
    parameters: int = 0
    dtype: str | None = None
    kind: str = "inference"  # inference | training
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cfg(meta: dict[str, Any]) -> dict[str, Any]:
    cfg = meta.get("config")
    if isinstance(cfg, list) and len(cfg) == len(_CFG):
        return dict(zip(_CFG, cfg, strict=True))
    return {}


def inspect_model(
    shapes: dict[str, tuple[int, ...]], dtypes: dict[str, str], meta: dict[str, Any]
) -> Report:
    """shapes: tensor name -> shape (weights only, without the 'weight.' prefix)."""
    r = Report(compatible=False)
    r.parameters = sum(math.prod(s) for s in shapes.values())
    r.dtype = max(set(dtypes.values()), key=list(dtypes.values()).count) if dtypes else None
    if any(k.startswith("enc_q.") for k in shapes):
        r.kind = "training"
        r.notes.append(
            "training checkpoint (contains the posterior encoder); "
            "inference only needs the generator"
        )
    emb = shapes.get("enc_p.emb_phone.weight")
    if emb is None or len(emb) != 2:
        r.issues.append("not an RVC synthesizer: enc_p.emb_phone.weight is missing")
        return r
    r.hidden_channels, r.content_dim = emb
    if r.content_dim == 256:
        r.version = "v1"
    elif r.content_dim == 768:
        r.version = "v2"
    else:
        r.issues.append(f"unknown content feature size {r.content_dim} (expected 256 or 768)")
        return r
    r.f0 = "enc_p.emb_pitch.weight" in shapes
    if r.f0 and not any(k.startswith("dec.m_source.") for k in shapes):
        r.issues.append("pitch embedding present but the NSF source module is missing")
    spk = shapes.get("emb_g.weight")
    r.speakers = spk[0] if spk else None
    cfg = _cfg(meta)
    if cfg:
        if cfg.get("hidden_channels") != r.hidden_channels:
            r.issues.append("config hidden_channels does not match the weights")
        rates = cfg.get("upsample_rates")
        if isinstance(rates, list) and all(isinstance(x, int) for x in rates):
            r.hop_size = math.prod(rates)
        if isinstance(cfg.get("sr"), int):
            r.sample_rate = cfg["sr"]
    else:
        r.notes.append("no model config stored; sample rate taken from the 'sr' field")
    sr_field = meta.get("sr")
    if isinstance(sr_field, str) and sr_field in _SR_NAMES:
        if r.sample_rate is None:
            r.sample_rate = _SR_NAMES[sr_field]
        elif r.sample_rate != _SR_NAMES[sr_field]:
            r.issues.append(f"'sr' field says {sr_field} but the config says {r.sample_rate}")
    if r.sample_rate is None:
        r.issues.append("sample rate unknown")
    elif r.hop_size and r.sample_rate // r.hop_size != 100:
        r.notes.append(f"hop size {r.hop_size} at {r.sample_rate} Hz is not the usual 10 ms frame")
    declared = meta.get("version")
    if isinstance(declared, str) and declared in ("v1", "v2") and declared != r.version:
        r.issues.append(f"file says {declared} but the weights are {r.version}")
    f0_field = meta.get("f0")
    if isinstance(f0_field, int) and bool(f0_field) != r.f0:
        r.issues.append("'f0' field does not match the weights")
    r.architecture = f"SynthesizerTrnMs{r.content_dim}NSFsid" + ("" if r.f0 else "_nono")
    r.compatible = not r.issues
    return r


def inspect_index(path: Path) -> dict[str, Any]:
    """Read a faiss index header (no faiss needed): type and dimension."""
    with path.open("rb") as fh:
        head = fh.read(4 + 4 + 8)
    if len(head) < 16 or head[:4] not in INDEX_FOURCC:
        return {"valid": False, "reason": "not a supported faiss index (flat or IVF-flat)"}
    d, ntotal = struct.unpack("<iq", head[4:16])
    return {
        "valid": d in (256, 768) and ntotal >= 0,
        "type": head[:4].decode(),
        "dimension": d,
        "vectors": ntotal,
        "reason": None if d in (256, 768) else f"dimension {d} is not 256 or 768",
    }
