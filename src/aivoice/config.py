"""Settings (``$XDG_CONFIG_HOME/aivoice/config.toml``) and optional secrets.

``HF_TOKEN`` (optional, raises Hugging Face rate limits) comes from the
environment or ``secrets.env``, which must be a private regular file.
"""

from __future__ import annotations

import os
import stat
import tomllib
from dataclasses import dataclass
from pathlib import Path

from aivoice.storage import config_dir, data_dir


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    max_download_mb: int = 1024
    licensed_only: bool = False


def load_settings(path: Path | None = None) -> Settings:
    path = path or config_dir() / "config.toml"
    default = Settings(models_dir=data_dir() / "models")
    if not path.exists():
        return default
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    m = raw.get("models", {})
    if not isinstance(m, dict):
        raise ConfigError("[models] must be a table")
    limit = m.get("max_download_mb", default.max_download_mb)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 8192:
        raise ConfigError("models.max_download_mb must be an integer from 1 to 8192")
    d = m.get("dir")
    return Settings(
        models_dir=Path(os.path.expanduser(d)) if isinstance(d, str) and d else default.models_dir,
        max_download_mb=limit,
        licensed_only=bool(m.get("licensed_only", False)),
    )


def hf_token(path: Path | None = None) -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = path or config_dir() / "secrets.env"
    if not path.exists() and not path.is_symlink():
        return None
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
        raise ConfigError(f"{path} must be a regular file you own")
    if st.st_mode & 0o077:
        raise ConfigError(f"{path} is readable by others; run: chmod 600 {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key.strip() == "HF_TOKEN" and value.strip():
            return value.strip().strip("\"'")
    return None
