"""Find Drama 3 weights on Hugging Face and describe them before any download.

Every result is labelled by who published it:

* ``official``  - Fish Audio (``fishaudio/*``), the model's publisher
* ``llama.cpp`` - ``ggml-org/*``, the llama.cpp maintainers' own conversion
* ``community`` - anyone else; shown, but downloading needs explicit opt-in

Licences are checked against the base model: anything quantised or
fine-tuned from ``fishaudio/drama-3`` is a Derivative Work under the Fish
Audio Community License, so a repository that declares a permissive licence
(Apache-2.0, MIT, ...) is flagged as a conflict rather than trusted.

Only GGUF files run here (through llama.cpp). Whether an mmproj can clone is
read from its GGUF header (the first few MiB, fetched with a Range request);
nothing is executed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from aivoice.drama3.runtime import DEFAULT_FIT_TARGET_MIB
from aivoice.models.gguf import GGUFError, read_gguf_bytes
from aivoice.providers.hf import (
    BASE,
    HuggingFace,
    ProviderError,
    list_models,
    model_info,
    read_prefix,
)

BASE_MODEL = "fishaudio/drama-3"
LICENSE = "Fish Audio Community License v1.0"
OFFICIAL_AUTHORS = {"fishaudio": "official", "ggml-org": "llama.cpp"}
PERMISSIVE = {
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "openrail",
    "cc0-1.0",
}
HEADER_BYTES = 4 << 20
_QUANT = re.compile(
    r"(?<![A-Za-z0-9])(I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4|NVFP4|TQ\d_\d)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
GB = 1e9


def label_for(model_id: str) -> str:
    return OFFICIAL_AUTHORS.get(model_id.split("/", 1)[0], "community")


def quant_of(name: str) -> str | None:
    m = _QUANT.search(Path(name).name.replace("mmproj", ""))
    return m.group(1).upper() if m else None


@dataclass
class Variant:
    """One runnable choice inside a repository: a backbone quant (maybe split) or an mmproj."""

    role: str  # backbone | mmproj
    name: str  # quant label (or file stem)
    files: list[dict[str, Any]]  # path, size, sha256, url
    size: int
    can_clone: bool | None = None  # mmproj only; None = unknown

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepoInfo:
    id: str
    revision: str
    label: str
    url: str
    gated: bool
    declared_license: str | None
    license: str
    license_conflict: bool
    base_models: list[str]
    relation: str | None  # quantized | finetune | adapter | merge
    format: str  # gguf | safetensors | mlx | other
    runnable: bool
    backbones: list[Variant] = field(default_factory=list)
    mmprojs: list[Variant] = field(default_factory=list)
    extras: list[dict[str, Any]] = field(default_factory=list)  # README / LICENSE
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["backbones"] = [v.to_json() for v in self.backbones]
        d["mmprojs"] = [v.to_json() for v in self.mmprojs]
        return d


# ---- search -------------------------------------------------------------


def _relation(tags: list[str]) -> tuple[list[str], str | None]:
    bases, rel = [], None
    for t in tags:
        parts = t.split(":")
        if parts[0] == "base_model" and len(parts) == 3:
            rel = rel or parts[1]
            bases.append(parts[2])
        elif parts[0] == "base_model" and len(parts) == 2:
            bases.append(parts[1])
    return sorted(set(bases)), rel


def _declared(tags: list[str], card: dict[str, Any] | None) -> str | None:
    if card:
        for key in ("license_name", "license"):
            v = card.get(key)
            if isinstance(v, str) and v and v != "other":
                return v
        if card.get("license") == "other":
            return "other"
    for t in tags:
        if t.startswith("license:"):
            return t.split(":", 1)[1]
    return None


def _license(model_id: str, bases: list[str], declared: str | None) -> tuple[str, bool]:
    derived = model_id == BASE_MODEL or BASE_MODEL in bases or model_id.startswith("fishaudio/")
    if derived:
        conflict = (declared or "").lower() in PERMISSIVE
        return (
            f"{LICENSE} (inherited from {BASE_MODEL})" if model_id != BASE_MODEL else LICENSE,
            conflict,
        )
    return (declared or "unknown") + " (base model not declared as fishaudio/drama-3)", False


def _format(tags: list[str]) -> str:
    if "gguf" in tags:
        return "gguf"
    if "mlx" in tags:
        return "mlx"
    if "safetensors" in tags:
        return "safetensors"
    return "other"


def search(
    hf: HuggingFace, query: str | None = None, limit: int = 30, include_unrelated: bool = False
) -> list[dict[str, Any]]:
    """Repositories derived from fishaudio/drama-3 (plus the base model itself)."""
    params = [
        ("filter", f"base_model:{BASE_MODEL}"),
        ("sort", "downloads"),
        ("direction", "-1"),
        ("limit", str(max(1, min(limit, 100)))),
    ]
    if query:
        params.append(("search", query))
    items, _next = list_models(hf, params)
    if include_unrelated:
        extra = [("search", query or "drama-3"), ("filter", "gguf"), ("limit", str(limit))]
        more, _ = list_models(hf, extra)
        seen = {m["id"] for m in items}
        items += [m for m in more if m["id"] not in seen]
    if not query or query.lower() in BASE_MODEL:
        if not any(m["id"] == BASE_MODEL for m in items):
            items.insert(0, {"id": BASE_MODEL, "tags": ["safetensors", "license:other"]})
    out = []
    for m in items:
        tags = [str(t) for t in m.get("tags", [])]
        bases, rel = _relation(tags)
        declared = _declared(tags, None)
        lic, conflict = _license(m["id"], bases, declared)
        fmt = _format(tags)
        out.append(
            {
                "id": m["id"],
                "label": label_for(m["id"]),
                "format": fmt,
                "runnable": fmt == "gguf",
                "base_models": bases,
                "relation": rel,
                "declared_license": declared,
                "license": lic,
                "license_conflict": conflict,
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "updated": m.get("lastModified"),
                "url": f"{BASE}/{m['id']}",
            }
        )
    order = {"official": 0, "llama.cpp": 1, "community": 2}
    out.sort(key=lambda r: (order[r["label"]], not r["runnable"], -(r["downloads"] or 0)))
    return out


# ---- details ------------------------------------------------------------


def _files(model_id: str, sha: str, siblings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    files = []
    for s in siblings:
        path = s.get("rfilename")
        if not isinstance(path, str) or path.startswith("/") or ".." in path.split("/"):
            continue
        lfs = s.get("lfs") or {}
        files.append(
            {
                "path": path,
                "size": lfs.get("size", s.get("size")),
                "sha256": lfs.get("sha256"),
                "url": f"{BASE}/{model_id}/resolve/{sha}/{quote(path)}",
            }
        )
    return files


def _group(files: list[dict[str, Any]]) -> tuple[list[Variant], list[Variant]]:
    backbones: dict[str, Variant] = {}
    mmprojs: list[Variant] = []
    for f in files:
        name = f["path"]
        if not name.lower().endswith(".gguf"):
            continue
        if "mmproj" in Path(name).name.lower():
            mmprojs.append(Variant("mmproj", Path(name).stem, [f], f["size"] or 0))
            continue
        stem = _SHARD.sub("", Path(name).name).removesuffix(".gguf")
        key = (str(Path(name).parent) + "/" if "/" in name else "") + stem
        v = backbones.setdefault(key, Variant("backbone", quant_of(name) or stem, [], 0))
        v.files.append(f)
        v.size += f["size"] or 0
    for v in backbones.values():
        v.files.sort(key=lambda f: f["path"])
    return sorted(backbones.values(), key=lambda v: v.size), mmprojs


def probe_mmproj(v: Variant) -> None:
    """Read the mmproj header remotely to learn whether it carries the codec encoder."""
    try:
        info = read_gguf_bytes(read_prefix(v.files[0]["url"], HEADER_BYTES))
    except (ProviderError, GGUFError):
        v.can_clone = None
        return
    v.can_clone = bool(info.get("clip.has_audio_encoder")) and info.has_prefix("a.codec.")


def details(hf: HuggingFace, model_id: str, probe: bool = True) -> RepoInfo:
    body = model_info(hf, model_id)
    sha = body.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ProviderError("Hugging Face did not report a revision")
    tags = [str(t) for t in body.get("tags", [])]
    card = body.get("cardData") if isinstance(body.get("cardData"), dict) else None
    bases, rel = _relation(tags)
    if card and isinstance(card.get("base_model"), (list, str)):
        cb = card["base_model"]
        bases = sorted(set(bases) | set([cb] if isinstance(cb, str) else cb))
    declared = _declared(tags, card)
    lic, conflict = _license(model_id, bases, declared)
    files = _files(model_id, sha, body.get("siblings", []))
    backbones, mmprojs = _group(files)
    fmt = "gguf" if backbones or mmprojs else _format(tags)
    info = RepoInfo(
        id=model_id,
        revision=sha,
        label=label_for(model_id),
        url=f"{BASE}/{model_id}",
        gated=bool(body.get("gated")),
        declared_license=declared,
        license=lic,
        license_conflict=conflict,
        base_models=bases,
        relation=rel,
        format=fmt,
        runnable=bool(backbones) and bool(mmprojs),
        backbones=backbones,
        mmprojs=mmprojs,
        extras=[
            f
            for f in files
            if Path(f["path"]).name.upper().startswith(("README", "LICENSE", "NOTICE"))
        ],
    )
    if probe:
        for v in mmprojs:
            probe_mmproj(v)
    if conflict:
        info.notes.append(
            f"declares {declared!r}, but weights derived from {BASE_MODEL} remain under the "
            f"{LICENSE}; the declared licence does not apply"
        )
    if fmt != "gguf":
        info.notes.append(
            f"{fmt} weights do not run here directly; llama.cpp needs GGUF "
            "(this is the source for a conversion)"
            if fmt == "safetensors"
            else f"{fmt} weights are not supported by this backend"
        )
    elif backbones and not mmprojs:
        info.notes.append("no mmproj in this repository: it needs one from another repository")
    elif mmprojs and not backbones:
        info.notes.append("mmproj only: use it with a backbone from another repository")
    if mmprojs and not any(v.can_clone for v in mmprojs):
        info.notes.append("no mmproj here carries the codec encoder, so it cannot clone voices")
    if info.gated:
        info.notes.append("gated: accept the terms on Hugging Face (with your token) first")
    if label_for(model_id) == "community":
        info.notes.append(
            "community upload: not published by Fish Audio or llama.cpp; contents unverified "
            "beyond the hashes Hugging Face reports"
        )
    return info


# ---- memory estimates ---------------------------------------------------


@dataclass
class Hardware:
    vram_total: int | None = None  # bytes
    vram_free: int | None = None
    ram_total: int | None = None
    ram_available: int | None = None
    gpu: str | None = None


def probe_hardware() -> Hardware:
    hw = Hardware()
    smi = shutil.which("nvidia-smi")
    try:
        if smi is None:
            raise OSError("nvidia-smi not found")
        out = subprocess.run(  # noqa: S603 - fixed argv, read-only query
            [
                smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.splitlines()
        if out:
            name, total, free = (x.strip() for x in out[0].split(","))
            hw.gpu, hw.vram_total, hw.vram_free = name, int(total) << 20, int(free) << 20
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        mem = {
            k: int(v.split()[0]) << 10
            for k, v in (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines())
        }
        hw.ram_total, hw.ram_available = mem.get("MemTotal"), mem.get("MemAvailable")
    except (OSError, ValueError):
        pass
    return hw


def estimate(
    backbone: int, mmproj: int, hw: Hardware, fit_target_mib: int = DEFAULT_FIT_TARGET_MIB
) -> dict[str, Any]:
    """Rough placement estimate for llama.cpp ``--fit`` (labelled as an estimate).

    Calibrated on one measured run (RTX 4090, Q4_K_M 20.6 GB, mmproj 2.9 GB,
    17.5 GB VRAM free): estimated VRAM use 15.4 GB vs 14.9 GB measured.
    The MoE experts that do not fit stay memory-mapped from disk and are paged
    into RAM; Drama 3 activates ~3B parameters per token, so this costs speed
    rather than correctness.
    """
    compute = int(1.5 * GB)
    est: dict[str, Any] = {
        "kind": "estimate",
        "backbone_gb": round(backbone / GB, 2),
        "mmproj_gb": round(mmproj / GB, 2),
        "gpu": hw.gpu,
    }
    if hw.vram_free is None:
        est["verdict"] = "unknown (no NVIDIA GPU detected); CPU-only inference is very slow"
        est["fits"] = None
        return est
    budget = hw.vram_free - (fit_target_mib << 20)
    on_gpu = max(0, min(backbone, budget))
    offload = backbone - on_gpu
    est.update(
        {
            "vram_free_gb": round(hw.vram_free / GB, 2),
            "weights_on_gpu_gb": round(on_gpu / GB, 2),
            "experts_in_ram_gb": round(offload / GB, 2),
            "vram_use_gb": round((on_gpu + mmproj + compute) / GB, 2),
            "ram_available_gb": round((hw.ram_available or 0) / GB, 2),
        }
    )
    if budget < 2 * GB:
        est["fits"] = False
        est["verdict"] = (
            f"not enough free VRAM: {hw.vram_free / GB:.1f} GB free, needs about "
            f"{(2 * GB + (fit_target_mib << 20)) / GB:.1f} GB (close other GPU programs yourself)"
        )
    elif offload and (hw.ram_available or 0) < offload + 2 * GB:
        est["fits"] = False
        est["verdict"] = (
            f"not enough RAM for the experts that do not fit on the GPU "
            f"({offload / GB:.1f} GB needed, {(hw.ram_available or 0) / GB:.1f} GB available)"
        )
    elif offload:
        est["fits"] = True
        est["verdict"] = (
            f"runs with {offload / GB:.1f} GB of MoE experts in RAM (slower than all-GPU)"
        )
    else:
        est["fits"] = True
        est["verdict"] = "fits entirely on the GPU"
    return est
