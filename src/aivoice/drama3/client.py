"""Client for the llama-server ``/tts`` endpoint over its private UNIX socket."""

from __future__ import annotations

import base64
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from aivoice.drama3.runtime import Drama3Error

MAX_REF_BYTES = 25 * 1024 * 1024
REF_MAX_S = 30.0  # the model uses only the first 30 s of a reference


@dataclass(frozen=True)
class Reference:
    """A voice reference clip and its exact transcript."""

    audio: bytes
    text: str

    @classmethod
    def load(cls, path: Path, text: str) -> Reference:
        if not text.strip():
            raise ValueError("the reference transcript is empty")
        size = path.stat().st_size
        if size > MAX_REF_BYTES:
            raise ValueError(f"reference audio is larger than {MAX_REF_BYTES // 2**20} MiB")
        return cls(path.read_bytes(), text.strip())


@dataclass
class Synthesis:
    sample_rate: int
    audio: np.ndarray  # float32 mono
    ttfa_s: float  # request sent -> first audio bytes
    seconds: float  # request sent -> last byte
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate


def _rate(content_type: str) -> int:
    for part in content_type.split(";"):
        k, _, v = part.strip().partition("=")
        if k == "rate" and v.isdigit():
            return int(v)
    raise Drama3Error(f"unexpected audio content type {content_type!r}")


class Drama3Client:
    def __init__(self, socket: Path, timeout_s: float = 600.0) -> None:
        self.socket = socket
        self._http = httpx.Client(
            transport=httpx.HTTPTransport(uds=str(socket)),
            base_url="http://drama3.local",
            timeout=httpx.Timeout(timeout_s, connect=5.0),
        )

    def close(self) -> None:
        self._http.close()

    def health(self) -> bool:
        try:
            return self._http.get("/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def props(self) -> dict[str, Any]:
        try:
            r = self._http.get("/props", timeout=10.0)
            r.raise_for_status()
            data: dict[str, Any] = r.json()
            return data
        except (httpx.HTTPError, ValueError) as exc:
            raise Drama3Error(f"cannot read server properties: {exc}") from exc

    def stream(
        self,
        text: str,
        reference: Reference | None = None,
        seed: int | None = None,
        n_predict: int | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(sample_rate, float32 chunk)`` as audio arrives."""
        body: dict[str, Any] = {"input": text, "stream": True, "response_format": "pcm"}
        if seed is not None:
            body["seed"] = seed
        if n_predict is not None:
            body["n_predict"] = n_predict
        if reference is not None:
            body["speaker_ref_b64"] = base64.b64encode(reference.audio).decode()
            body["speaker_ref_text"] = reference.text
        try:
            with self._http.stream("POST", "/tts", json=body) as r:
                if r.status_code != 200:
                    r.read()
                    raise Drama3Error(f"/tts failed ({r.status_code}): {_message(r)}")
                rate = _rate(r.headers.get("content-type", ""))
                pending = b""
                for raw in r.iter_bytes():
                    pending += raw
                    usable = len(pending) - len(pending) % 4
                    if usable:
                        yield rate, np.frombuffer(pending[:usable], dtype="<f4").copy()
                        pending = pending[usable:]
        except httpx.HTTPError as exc:
            raise Drama3Error(f"Drama 3 server request failed: {exc}") from exc

    def synthesize(
        self,
        text: str,
        reference: Reference | None = None,
        seed: int | None = None,
        n_predict: int | None = None,
        on_chunk: Callable[[np.ndarray], None] | None = None,
    ) -> Synthesis:
        t0 = time.perf_counter()
        first: float | None = None
        rate = 0
        parts: list[np.ndarray] = []
        for chunk_rate, chunk in self.stream(text, reference, seed, n_predict):
            rate = chunk_rate
            if first is None:
                first = time.perf_counter() - t0
            parts.append(chunk)
            if on_chunk:
                on_chunk(chunk)
        if not parts:
            raise Drama3Error("the server returned no audio")
        audio = np.concatenate(parts).astype(np.float32)
        return Synthesis(rate, audio, first or 0.0, time.perf_counter() - t0)


def _message(r: httpx.Response) -> str:
    try:
        data = r.json()
        err = data.get("error", data)
        return str(err.get("message", err) if isinstance(err, dict) else err)
    except ValueError:
        return r.text[:300]
