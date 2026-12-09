"""Model provider abstraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

MODEL_EXT = (".pth",)
INDEX_EXT = (".index",)
ARCHIVE_EXT = (".zip",)
AUDIO_EXT = (".wav", ".mp3", ".ogg", ".flac", ".m4a")


@dataclass
class Hit:
    provider: str
    id: str
    name: str
    creator: str | None
    license: str | None
    tags: list[str] = field(default_factory=list)
    downloads: int | None = None
    likes: int | None = None
    updated: str | None = None
    url: str | None = None
    # From tags only; the real architecture is known after inspection.
    architecture_hint: str | None = None
    languages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RemoteFile:
    path: str
    size: int | None
    sha256: str | None
    url: str
    kind: str  # model | index | archive | sample | other

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Details:
    provider: str
    id: str
    revision: str | None
    creator: str | None
    license: str | None
    url: str
    files: list[RemoteFile]
    tags: list[str] = field(default_factory=list)

    @property
    def models(self) -> list[RemoteFile]:
        return [f for f in self.files if f.kind in ("model", "archive")]

    @property
    def indexes(self) -> list[RemoteFile]:
        return [f for f in self.files if f.kind == "index"]

    @property
    def samples(self) -> list[RemoteFile]:
        return [f for f in self.files if f.kind == "sample"]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = [f.to_dict() for f in self.files]
        return d


@dataclass
class Page:
    hits: list[Hit]
    next_cursor: str | None


def kind_of(path: str) -> str:
    p = path.lower()
    if p.endswith(MODEL_EXT):
        base = p.rsplit("/", 1)[-1]
        # RVC training states (G_*/D_*) are not inference models.
        return "other" if base.startswith(("g_", "d_", "g-", "d-")) else "model"
    if p.endswith(INDEX_EXT):
        return "index"
    if p.endswith(ARCHIVE_EXT):
        return "archive"
    if p.endswith(AUDIO_EXT):
        return "sample"
    return "other"


class Provider(Protocol):
    name: str

    def search(
        self,
        query: str | None,
        *,
        language: str | None = None,
        license: str | None = None,
        architecture: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> Page: ...

    def details(self, model_id: str) -> Details: ...
