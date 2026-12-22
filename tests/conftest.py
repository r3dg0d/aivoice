from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from aivoice.drama3 import server
from tests.helpers import make_runtime, make_weights


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    # short base path: UNIX socket paths are limited to ~108 bytes
    for var, sub in (
        ("XDG_DATA_HOME", "d"),
        ("XDG_CACHE_HOME", "c"),
        ("XDG_CONFIG_HOME", "f"),
        ("XDG_RUNTIME_DIR", "r"),
    ):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.delenv("NIX_LD_LIBRARY_PATH", raising=False)
    make_runtime(tmp_path / "d" / "aivoice")
    make_weights(tmp_path / "d" / "aivoice")
    yield tmp_path
    server.stop()
