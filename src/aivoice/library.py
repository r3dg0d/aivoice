"""Installed voice models.

Layout (all private, 0700/0600) under ``models_dir/<name>/``:
  model.safetensors  converted weights (never the original pickle)
  inspect.json       compatibility report and stored metadata
  model.index        retrieval index, if any (header-validated faiss file)
  source.json        provenance: provider, id, revision, files with SHA-256,
                     licence, URLs, install time; plus favourite flag
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aivoice.archive import ArchiveError, extract
from aivoice.download import Downloaded, download
from aivoice.models.convert import convert
from aivoice.models.inspect import inspect_index
from aivoice.providers.base import Details, RemoteFile, kind_of
from aivoice.storage import private_dir, read_json, write_json

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class InstallError(RuntimeError):
    pass


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-.")
    return (s or "model")[:64]


@dataclass
class Installed:
    name: str
    path: Path
    report: dict[str, Any]
    source: dict[str, Any]
    has_index: bool

    @property
    def favorite(self) -> bool:
        return bool(self.source.get("favorite"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "report": self.report,
            "source": self.source,
            "has_index": self.has_index,
            "favorite": self.favorite,
        }


class Library:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _dir(self, name: str) -> Path:
        if not _NAME.match(name):
            raise InstallError(f"invalid model name {name!r}")
        return self.root / name

    def all(self) -> list[Installed]:
        if not self.root.exists():
            return []
        out = []
        for d in sorted(self.root.iterdir()):
            if (
                d.is_dir()
                and not d.is_symlink()
                and _NAME.match(d.name)
                and (d / "source.json").exists()
            ):
                try:
                    out.append(self.get(d.name))
                except (OSError, ValueError, KeyError):
                    continue
        return out

    def get(self, name: str) -> Installed:
        d = self._dir(name)
        if not (d / "source.json").exists():
            raise InstallError(f"no installed model named {name!r}")
        return Installed(
            name,
            d,
            read_json(d / "inspect.json")["report"],
            read_json(d / "source.json"),
            (d / "model.index").exists(),
        )

    def set_favorite(self, name: str, on: bool) -> Installed:
        m = self.get(name)
        m.source["favorite"] = on
        write_json(m.path / "source.json", m.source)
        return m

    def delete(self, name: str) -> Path:
        d = self._dir(name)
        if d.is_symlink() or not (d / "source.json").exists():
            raise InstallError(f"no installed model named {name!r}")
        shutil.rmtree(d)
        return d

    def _unique(self, base: str) -> str:
        name, n = slug(base), 1
        while self._dir(name).exists():
            n += 1
            name = f"{slug(base)[:60]}-{n}"
        return name

    def add(
        self,
        model: Path,
        index: Path | None,
        source: dict[str, Any],
        name: str | None = None,
        model_file: str | None = None,
    ) -> Installed:
        """Convert, inspect and install a local .pth (+ optional .index)."""
        private_dir(self.root)
        work = Path(tempfile.mkdtemp(prefix=".convert-", dir=self.root))
        try:
            res = convert(model, work / "out")
            if not res.ok or not res.report:
                raise InstallError(
                    ("refused: " if res.unsafe else "") + (res.error or "conversion failed")
                )
            report = res.report
            if not report.get("compatible"):
                raise InstallError(
                    "not a compatible RVC model: " + "; ".join(report.get("issues", []))
                )
            if report.get("kind") == "training":
                report.setdefault("notes", []).append(
                    "training checkpoint: only the generator was kept"
                )
            idx_info = None
            if index is not None:
                idx_info = inspect_index(index)
                if not idx_info["valid"]:
                    raise InstallError(f"index rejected: {idx_info['reason']}")
                if idx_info["dimension"] != report.get("content_dim"):
                    raise InstallError(
                        f"index dimension {idx_info['dimension']} does not match the model "
                        f"({report.get('content_dim')}); it belongs to a different model version"
                    )
            final = self._dir(self._unique(name or source.get("name") or model.stem))
            (work / "out").rename(final)
            if index is not None:
                shutil.copyfile(index, final / "model.index")
                (final / "model.index").chmod(0o600)
            source = {
                **source,
                "model_file": model_file or model.name,
                "index": idx_info,
                "isolated_network": res.isolated_network,
                "favorite": False,
            }
            write_json(final / "source.json", source)
            return self.get(final.name)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _pick(models: list[Path], want: str | None) -> Path:
    if want:
        match = [p for p in models if p.name == want or p.name.endswith(want)]
        if len(match) != 1:
            raise InstallError(f"{want!r} matches {len(match)} model files")
        return match[0]
    if len(models) != 1:
        raise InstallError(
            "several model files: choose one with --file: " + ", ".join(p.name for p in models)
        )
    return models[0]


def install_remote(
    lib: Library,
    details: Details,
    *,
    max_bytes: int,
    model_path: str | None = None,
    index_path: str | None = None,
    on_progress: Callable[[str, int, int | None], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> Installed:
    candidates = details.models
    if model_path:
        candidates = [f for f in details.files if f.path == model_path]
    if not candidates:
        raise InstallError("no .pth model or .zip archive in this repository")
    if len(candidates) > 1:
        raise InstallError(
            "several model files: choose one with --file: " + ", ".join(f.path for f in candidates)
        )
    chosen = candidates[0]
    index_file: RemoteFile | None = None
    if index_path:
        index_file = next((f for f in details.indexes if f.path == index_path), None)
        if index_file is None:
            raise InstallError(f"no index {index_path!r} in this repository")
    elif chosen.kind == "model" and len(details.indexes) == 1:
        index_file = details.indexes[0]
    private_dir(lib.root)
    stage = Path(tempfile.mkdtemp(prefix=".download-", dir=lib.root))
    try:

        def fetch(f: RemoteFile) -> Downloaded:
            return download(
                f.url,
                stage,
                max_bytes=max_bytes,
                expected_size=f.size,
                expected_sha256=f.sha256,
                on_progress=(lambda got, tot: on_progress(f.path, got, tot))
                if on_progress
                else None,
                should_cancel=should_cancel,
            )

        files = [fetch(chosen)]
        model, index = files[0].path, None
        if index_file is not None:
            files.append(fetch(index_file))
            index = files[-1].path
        if chosen.kind == "archive":
            try:
                ex = extract(model, stage / "x")
            except ArchiveError as exc:
                raise InstallError(str(exc)) from exc
            model = _pick(ex.models, None)
            if index is None and ex.indexes:
                index = next(
                    (p for p in ex.indexes if p.name.lower().startswith("added")), ex.indexes[0]
                )
        source = {
            "provider": details.provider,
            "id": details.id,
            "revision": details.revision,
            "creator": details.creator,
            "license": details.license,
            "url": details.url,
            "name": details.id.split("/")[-1] if model_path is None else Path(chosen.path).stem,
            "files": [
                {
                    "path": f.path,
                    "size": d.size,
                    "sha256": d.sha256,
                    "verified": d.verified,
                    "url": f.url,
                }
                for f, d in zip([chosen, *([index_file] if index_file else [])], files, strict=True)
            ],
        }
        return lib.add(model, index, source, model_file=chosen.path)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def install_url(
    lib: Library,
    url: str,
    *,
    max_bytes: int,
    index_url: str | None = None,
    name: str | None = None,
    on_progress: Callable[[str, int, int | None], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> Installed:
    stage = Path(tempfile.mkdtemp(prefix=".download-", dir=private_dir(lib.root)))
    try:
        d = download(
            url,
            stage,
            max_bytes=max_bytes,
            should_cancel=should_cancel,
            on_progress=(lambda g, t: on_progress(url, g, t)) if on_progress else None,
        )
        files = [d]
        model, index = d.path, None
        if index_url:
            di = download(index_url, stage, max_bytes=max_bytes, should_cancel=should_cancel)
            files.append(di)
            index = di.path
        if kind_of(model.name) == "archive":
            try:
                ex = extract(model, stage / "x")
            except ArchiveError as exc:
                raise InstallError(str(exc)) from exc
            model = _pick(ex.models, None)
            if index is None and ex.indexes:
                index = next(
                    (p for p in ex.indexes if p.name.lower().startswith("added")), ex.indexes[0]
                )
        elif kind_of(model.name) != "model":
            raise InstallError("the link must point to a .pth model or a .zip archive")
        source = {
            "provider": "url",
            "id": url,
            "revision": None,
            "creator": None,
            "license": None,
            "url": url,
            "name": name or model.stem,
            "files": [
                {"path": f.final_url, "size": f.size, "sha256": f.sha256, "verified": False}
                for f in files
            ],
        }
        return lib.add(model, index, source, name=name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def install_file(
    lib: Library, path: Path, *, index: Path | None = None, name: str | None = None
) -> Installed:
    import hashlib

    stage = Path(tempfile.mkdtemp(prefix=".import-", dir=private_dir(lib.root)))
    try:
        model = path
        if kind_of(path.name) == "archive":
            try:
                ex = extract(path, stage / "x")
            except ArchiveError as exc:
                raise InstallError(str(exc)) from exc
            model = _pick(ex.models, None)
            if index is None and ex.indexes:
                index = next(
                    (p for p in ex.indexes if p.name.lower().startswith("added")), ex.indexes[0]
                )
        elif kind_of(path.name) != "model":
            raise InstallError("import a .pth model or a .zip archive")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        source = {
            "provider": "file",
            "id": str(path),
            "revision": None,
            "creator": None,
            "license": None,
            "url": None,
            "name": name or model.stem,
            "files": [
                {
                    "path": str(path),
                    "size": path.stat().st_size,
                    "sha256": digest,
                    "verified": False,
                }
            ],
        }
        return lib.add(model, index, source, name=name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
