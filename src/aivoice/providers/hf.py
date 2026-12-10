"""Hugging Face Hub provider (official public API, https://huggingface.co/docs/hub/api).

* Search: ``GET /api/models?filter=rvc`` (the ``rvc`` tag), optional free-text
  ``search``, language and licence tag filters, sorted by downloads; pages
  follow the ``Link: rel="next"`` cursor.
* Details: ``GET /api/models/{id}?blobs=true`` gives the revision, licence and
  every file with its size and LFS SHA-256, before anything is downloaded.
* Downloads are pinned to that revision: ``/{id}/resolve/{sha}/{path}``.

An optional ``HF_TOKEN`` raises the rate limit; it is never logged.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from aivoice.providers.base import Details, Hit, Page, RemoteFile, kind_of

BASE = "https://huggingface.co"
TIMEOUT = httpx.Timeout(30.0, connect=10.0)
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_LANG = re.compile(r"^[a-z]{2,3}$")


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _arch_hint(tags: list[str], name: str) -> str | None:
    text = " ".join([*tags, name]).lower()
    if re.search(r"\b(rvc[ _-]?)?v2\b", text):
        return "v2"
    if re.search(r"\b(rvc[ _-]?)?v1\b", text):
        return "v1"
    return None


def _license(tags: list[str], card: dict[str, Any] | None = None) -> str | None:
    if card and isinstance(card.get("license"), str):
        return str(card["license"])
    for t in tags:
        if t.startswith("license:"):
            return t.split(":", 1)[1]
    return None


class HuggingFace:
    name = "huggingface"

    def __init__(self, token: str | None = None, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(timeout=TIMEOUT, follow_redirects=False)
        self._headers = {"Accept": "application/json", "User-Agent": "aivoice"}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    def _get(self, url: str, params: Any = None) -> httpx.Response:
        try:
            resp = self._client.get(url, params=params, headers=self._headers)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Hugging Face unreachable: {type(exc).__name__}") from exc
        if resp.status_code == 429:
            raise ProviderError(
                "Hugging Face rate limit reached; try again in a few minutes "
                "(an HF_TOKEN raises the limit)",
                429,
            )
        if resp.status_code == 404:
            raise ProviderError("not found on Hugging Face", 404)
        if resp.status_code >= 400:
            raise ProviderError(f"Hugging Face: HTTP {resp.status_code}", resp.status_code)
        return resp

    def search(
        self,
        query: str | None,
        *,
        language: str | None = None,
        license: str | None = None,
        architecture: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> Page:
        if cursor:
            if urlparse(cursor).netloc != urlparse(BASE).netloc:
                raise ProviderError("invalid pagination cursor")
            resp = self._get(cursor)
        else:
            params: list[tuple[str, str]] = [
                ("filter", "rvc"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", str(max(1, min(limit, 100)))),
            ]
            if query:
                params.append(("search", query))
            if language:
                if not _LANG.match(language):
                    raise ProviderError("language must be an ISO code such as en or ja")
                params.append(("filter", language))
            if license:
                params.append(("filter", f"license:{license}"))
            resp = self._get(f"{BASE}/api/models", params)
        hits = []
        for m in resp.json():
            if not isinstance(m, dict) or "id" not in m:
                continue
            tags = [str(t) for t in m.get("tags", [])]
            hint = _arch_hint(tags, m["id"])
            if architecture and hint != architecture:
                continue
            hits.append(
                Hit(
                    provider=self.name,
                    id=m["id"],
                    name=m["id"].split("/", 1)[1],
                    creator=m.get("author") or m["id"].split("/", 1)[0],
                    license=_license(tags),
                    tags=tags,
                    downloads=m.get("downloads"),
                    likes=m.get("likes"),
                    updated=m.get("lastModified") or m.get("createdAt"),
                    url=f"{BASE}/{m['id']}",
                    architecture_hint=hint,
                    languages=[t for t in tags if _LANG.match(t)],
                )
            )
        nxt = resp.links.get("next", {}).get("url")
        return Page(hits, nxt)

    def details(self, model_id: str) -> Details:
        if not _ID.match(model_id):
            raise ProviderError(f"invalid Hugging Face model id {model_id!r}")
        body = self._get(f"{BASE}/api/models/{model_id}", {"blobs": "true"}).json()
        sha = body.get("sha")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ProviderError("Hugging Face did not report a revision")
        tags = [str(t) for t in body.get("tags", [])]
        files = []
        for s in body.get("siblings", []):
            path = s.get("rfilename")
            if not isinstance(path, str) or path.startswith("/") or ".." in path.split("/"):
                continue
            lfs = s.get("lfs") or {}
            files.append(
                RemoteFile(
                    path=path,
                    size=lfs.get("size", s.get("size")),
                    sha256=lfs.get("sha256"),
                    url=f"{BASE}/{model_id}/resolve/{sha}/{quote(path)}",
                    kind=kind_of(path),
                )
            )
        return Details(
            provider=self.name,
            id=model_id,
            revision=sha,
            creator=body.get("author") or model_id.split("/", 1)[0],
            license=_license(tags, body.get("cardData")),
            url=f"{BASE}/{model_id}",
            files=files,
            tags=tags,
        )


def list_models(
    hf: HuggingFace, params: list[tuple[str, str]]
) -> tuple[list[dict[str, Any]], str | None]:
    """``GET /api/models`` with arbitrary filters; returns raw entries and the next-page cursor."""
    resp = hf._get(f"{BASE}/api/models", params)
    data = resp.json()
    items = [m for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]
    return items, resp.links.get("next", {}).get("url")


def model_info(hf: HuggingFace, model_id: str) -> dict[str, Any]:
    """``GET /api/models/{id}?blobs=true`` (files with sizes and LFS hashes, card data, gating)."""
    if not _ID.match(model_id):
        raise ProviderError(f"invalid Hugging Face model id {model_id!r}")
    body: dict[str, Any] = hf._get(f"{BASE}/api/models/{model_id}", {"blobs": "true"}).json()
    return body


def read_prefix(url: str, nbytes: int, client: httpx.Client | None = None) -> bytes:
    """First ``nbytes`` of a Hugging Face file via an HTTP Range request (headers only, no code)."""
    if urlparse(url).netloc != urlparse(BASE).netloc:
        raise ProviderError("refusing a range read outside Hugging Face")
    c = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True, max_redirects=8)
    try:
        with c.stream(
            "GET", url, headers={"Range": f"bytes=0-{nbytes - 1}", "User-Agent": "aivoice"}
        ) as resp:
            host = (resp.url.host or "").lower()
            if not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))):
                raise ProviderError(f"range read redirected to unexpected host {host}")
            if resp.status_code not in (200, 206):
                raise ProviderError(f"Hugging Face: HTTP {resp.status_code}", resp.status_code)
            out = b""
            for chunk in resp.iter_bytes(1 << 16):
                out += chunk
                if len(out) >= nbytes:
                    break
            return out[:nbytes]
    except httpx.HTTPError as exc:
        raise ProviderError(f"Hugging Face unreachable: {type(exc).__name__}") from exc
