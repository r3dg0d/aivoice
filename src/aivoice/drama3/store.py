"""Installed Drama 3 weights: packages, manifests and the active selection.

Layout under ``$XDG_DATA_HOME/aivoice/drama3``::

    packages/<owner>--<repo>/<revision>/   files + manifest.json  (from Hugging Face)
    packages/local--<name>/<sha12>/        files + manifest.json  (imported, e.g. converted)
    active.json                            the backbone and mmproj in use

A manifest records where every file came from (repository, revision, URL,
size, SHA-256), its role and quant, whether an mmproj can clone, the licence,
and the label (official / llama.cpp / community / local). ``active.json``
names exact files; if one disappears, aivoice reports it instead of
substituting another model.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aivoice.drama3.catalog import LICENSE, RepoInfo, Variant
from aivoice.drama3.runtime import Drama3Error, mmproj_can_clone, weights_root
from aivoice.models.gguf import GGUFError, read_gguf
from aivoice.resumable import fetch, sha256_file
from aivoice.storage import private_dir, read_json, write_json

MANIFEST = "manifest.json"
ACTIVE = "active.json"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")


class StoreError(Drama3Error):
    pass


def packages_root() -> Path:
    return private_dir(weights_root() / "packages")


def _active_path() -> Path:
    return weights_root() / ACTIVE


@dataclass
class Package:
    key: str  # "<owner>--<repo>@<rev12>" or "local--<name>@<sha12>"
    dir: Path
    manifest: dict[str, Any]

    @property
    def files(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = self.manifest.get("files", [])
        return files

    def path_of(self, f: dict[str, Any]) -> Path:
        return self.dir / str(f["path"])

    def to_json(self) -> dict[str, Any]:
        return {"key": self.key, "dir": str(self.dir), **self.manifest}


def _key(d: Path) -> str:
    return f"{d.parent.name}@{d.name[:12]}"


def packages() -> list[Package]:
    root = packages_root()
    out = []
    for m in sorted(root.glob(f"*/*/{MANIFEST}")):
        try:
            out.append(Package(_key(m.parent), m.parent, read_json(m)))
        except (OSError, ValueError):
            continue
    return out


def find_package(key: str) -> Package:
    matches = [
        p
        for p in packages()
        if p.key == key or p.key.startswith(key) or p.manifest.get("id") == key
    ]
    if not matches:
        raise StoreError(f"no installed package matches {key!r} (see: aivoice models list)")
    if len(matches) > 1:
        raise StoreError(f"{key!r} matches several packages: " + ", ".join(p.key for p in matches))
    return matches[0]


# ---- download -----------------------------------------------------------


def _bind(
    report: Callable[[str, int, int], None] | None, name: str
) -> Callable[[int, int], None] | None:
    if report is None:
        return None

    def cb(got: int, total: int) -> None:
        report(name, got, total)

    return cb


def _safe_rel(path: str) -> str:
    parts = Path(path).parts
    if not parts or path.startswith("/") or ".." in parts or any(p.startswith(".") for p in parts):
        raise StoreError(f"unsafe file name in repository: {path!r}")
    return path


def download(
    info: RepoInfo,
    backbone: Variant | None,
    mmproj: Variant | None,
    allow_community: bool = False,
    on_progress: Callable[[str, int, int], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> Package:
    """Download the chosen backbone quant and/or mmproj of ``info`` (pinned revision, verified)."""
    if info.label == "community" and not allow_community:
        raise StoreError(
            f"{info.id} is a community upload (not Fish Audio or llama.cpp); "
            "pass --allow-community to download it anyway"
        )
    if info.gated:
        raise StoreError(f"{info.id} is gated; accept its terms on Hugging Face first")
    if backbone is None and mmproj is None:
        raise StoreError("choose a backbone quant and/or an mmproj to download")
    chosen = [*(backbone.files if backbone else []), *(mmproj.files if mmproj else [])]
    for f in chosen:
        if not f.get("sha256") or not f.get("size"):
            raise StoreError(f"{f['path']} has no published SHA-256; refusing to download it")
    owner, repo = info.id.split("/", 1)
    pdir = private_dir(packages_root() / f"{owner}--{repo}") / info.revision
    private_dir(pdir)
    mpath = pdir / MANIFEST
    manifest: dict[str, Any] = read_json(mpath) if mpath.exists() else {}
    existing = {f["path"]: f for f in manifest.get("files", [])}
    for f in chosen + [e for e in info.extras if e.get("sha256")]:
        rel = _safe_rel(f["path"])
        fetch(
            f["url"],
            pdir / rel,
            size=f["size"],
            sha256=f["sha256"],
            on_progress=_bind(on_progress, rel),
            should_cancel=should_cancel,
        )
    for v in [x for x in (backbone, mmproj) if x]:
        for f in v.files:
            entry = {
                "path": f["path"],
                "size": f["size"],
                "sha256": f["sha256"],
                "url": f["url"],
                "role": v.role,
                "variant": v.name,
            }
            if v.role == "mmproj":
                entry["can_clone"] = mmproj_can_clone(pdir / f["path"])
            existing[f["path"]] = entry
    manifest = {
        "id": info.id,
        "revision": info.revision,
        "label": info.label,
        "source": "huggingface",
        "url": info.url,
        "license": info.license,
        "declared_license": info.declared_license,
        "license_conflict": info.license_conflict,
        "base_models": info.base_models,
        "installed_at": manifest.get("installed_at") or time.time(),
        "files": sorted(existing.values(), key=lambda f: f["path"]),
    }
    write_json(mpath, manifest)
    return Package(_key(pdir), pdir, manifest)


# ---- import a local file (e.g. an mmproj converted with the codec encoder) ---


def import_file(
    src: Path,
    name: str,
    provenance: dict[str, Any],
    move: bool = False,
) -> Package:
    if not _NAME.match(name):
        raise StoreError("package name: letters, digits, '.', '_' or '-' (max 80)")
    if not src.is_file() or src.is_symlink():
        raise StoreError(f"{src} is not a regular file")
    try:
        info = read_gguf(src)
    except (GGUFError, OSError) as exc:
        raise StoreError(f"{src.name}: {exc}") from exc
    if info.get("general.architecture") == "clip":
        if info.get("clip.gen.audio.projector_type") != "drama3_gen":
            raise StoreError(f"{src.name} is not a Drama 3 mmproj")
        role = "mmproj"
    else:
        if "drama" not in str(info.get("general.name", "")).lower():
            raise StoreError(f"{src.name} is not a Drama 3 backbone")
        role = "backbone"
    digest = sha256_file(src)
    pdir = private_dir(packages_root() / f"local--{name}") / digest[:12]
    private_dir(pdir)
    dest = pdir / src.name
    if dest.exists():
        if sha256_file(dest) != digest:
            raise StoreError(f"{dest} exists with different content")
    elif move:
        os.replace(src, dest) if src.stat().st_dev == pdir.stat().st_dev else shutil.move(src, dest)
    else:
        shutil.copy2(src, dest)
    os.chmod(dest, 0o600)
    entry: dict[str, Any] = {
        "path": dest.name,
        "size": dest.stat().st_size,
        "sha256": digest,
        "role": role,
        "variant": dest.stem,
    }
    if role == "mmproj":
        entry["can_clone"] = mmproj_can_clone(dest)
    manifest = {
        "id": f"local/{name}",
        "revision": digest,
        "label": "local",
        "source": "import",
        "license": f"{LICENSE} (Derivative Work of fishaudio/drama-3)",
        "provenance": provenance,
        "installed_at": time.time(),
        "files": [entry],
    }
    write_json(pdir / MANIFEST, manifest)
    return Package(_key(pdir), pdir, manifest)


# ---- verify / remove ----------------------------------------------------


def verify(pkg: Package, on_file: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    out = []
    for f in pkg.files:
        p = pkg.path_of(f)
        if on_file:
            on_file(f["path"])
        if not p.is_file():
            out.append({"path": f["path"], "ok": False, "problem": "missing"})
        elif p.stat().st_size != f["size"]:
            out.append({"path": f["path"], "ok": False, "problem": "size differs"})
        elif sha256_file(p) != f["sha256"]:
            out.append({"path": f["path"], "ok": False, "problem": "SHA-256 differs"})
        else:
            out.append({"path": f["path"], "ok": True})
    return out


def remove(pkg: Package) -> int:
    active = read_active()
    if active and any(
        str(pkg.dir) in active.get(k, {}).get("path", "") for k in ("backbone", "mmproj")
    ):
        raise StoreError(
            f"{pkg.key} is the active model; choose another first (aivoice models use)"
        )
    size = sum(p.stat().st_size for p in pkg.dir.rglob("*") if p.is_file())
    root = packages_root().resolve()
    target = pkg.dir.resolve()
    if root not in target.parents:
        raise StoreError("refusing to delete outside the package directory")
    shutil.rmtree(target)
    parent = target.parent
    if parent != root and not any(parent.iterdir()):
        parent.rmdir()
    return size


# ---- active selection ---------------------------------------------------


def read_active() -> dict[str, Any] | None:
    p = _active_path()
    if not p.exists():
        return None
    try:
        data: dict[str, Any] = read_json(p)
        return data
    except (OSError, ValueError):
        return None


def _pick(pkg: Package, role: str, variant: str | None) -> dict[str, Any] | None:
    files = [f for f in pkg.files if f.get("role") == role]
    if variant:
        files = [f for f in files if str(f.get("variant", "")).lower() == variant.lower()]
    if not files:
        return None
    if role == "mmproj":
        files.sort(key=lambda f: (not f.get("can_clone"), f["path"]))
    else:
        files.sort(key=lambda f: f["path"])
    return files[0]  # first shard for split backbones


def use(
    backbone_pkg: Package | None,
    backbone_variant: str | None,
    mmproj_pkg: Package | None,
    mmproj_variant: str | None,
) -> dict[str, Any]:
    """Select the backbone and mmproj; unspecified parts keep their current selection."""
    active = read_active() or {}
    for role, pkg, variant in (
        ("backbone", backbone_pkg, backbone_variant),
        ("mmproj", mmproj_pkg, mmproj_variant),
    ):
        if pkg is None:
            continue
        f = _pick(pkg, role, variant)
        if f is None:
            raise StoreError(
                f"{pkg.key} has no {role}"
                + (f" {variant!r}" if variant else "")
                + " (see: aivoice models list)"
            )
        active[role] = {
            "package": pkg.key,
            "path": str(pkg.path_of(f)),
            "variant": f.get("variant"),
            "sha256": f["sha256"],
            "can_clone": f.get("can_clone"),
        }
    if "backbone" not in active or "mmproj" not in active:
        missing = [r for r in ("backbone", "mmproj") if r not in active]
        raise StoreError(f"choose a {' and an '.join(missing)} as well")
    active["selected_at"] = time.time()
    write_json(_active_path(), active)
    return active


def clear_active() -> None:
    _active_path().unlink(missing_ok=True)


def active_paths() -> tuple[Path, Path, bool] | None:
    """The selected backbone and mmproj (and cloning support), or None if nothing is selected."""
    a = read_active()
    if not a:
        return None
    try:
        b, m = Path(a["backbone"]["path"]), Path(a["mmproj"]["path"])
    except (KeyError, TypeError) as exc:
        raise StoreError(
            "active.json is damaged; choose the model again (aivoice models use)"
        ) from exc
    for role, p in (("backbone", b), ("mmproj", m)):
        if not p.is_file():
            raise StoreError(
                f"the active {role} {p} is missing; reinstall it or choose another "
                "(aivoice models use) - aivoice will not substitute a different model"
            )
    return b, m, bool(a["mmproj"].get("can_clone"))
