"""Locate the llama.cpp runtime and the Drama 3 weights.

Nothing is downloaded or installed here. The runtime is an official llama.cpp
release unpacked under ``$XDG_DATA_HOME/aivoice/runtimes`` (a directory that
holds ``llama-server``) plus, for CUDA builds, the matching ``cudart`` bundle
next to it. Weights live under ``$XDG_DATA_HOME/aivoice/drama3``.

Settings (all optional) in ``config.toml``::

    [drama3]
    runtime = "/path/to/dir/with/llama-server"
    model = "/path/to/drama-3-Q4_K_M.gguf"
    mmproj = "/path/to/mmproj.gguf"
    fit_target_mib = 6656   # VRAM llama.cpp leaves free when fitting layers
    ctx = 4096
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aivoice.models.gguf import GGUFError, read_gguf
from aivoice.storage import config_dir, data_dir

SERVER_BIN = "llama-server"
# System library directories a prebuilt (non-Nix) CUDA binary needs on NixOS:
# the driver's libcuda and the nix-ld libstdc++/libgomp. Only existing ones are used.
_SYSTEM_LIB_DIRS = ("/run/opengl-driver/lib", "/run/current-system/sw/share/nix-ld/lib")
DEFAULT_FIT_TARGET_MIB = 6656  # measured: the encoder mmproj and DAC decode need this headroom
CTX_LIMIT = 4096  # the codebook tower's position limit
_SPLIT_REST = re.compile(r"-(?!00001)\d{5}-of-\d{5}\.gguf$")  # shards after the first


class Drama3Error(RuntimeError):
    """Drama 3 cannot run (missing runtime/weights, server failure)."""


@dataclass(frozen=True)
class Drama3Settings:
    runtime: Path | None = None
    model: Path | None = None
    mmproj: Path | None = None
    fit_target_mib: int = DEFAULT_FIT_TARGET_MIB
    ctx: int = CTX_LIMIT


def load_drama3_settings(path: Path | None = None) -> Drama3Settings:
    path = path or config_dir() / "config.toml"
    if not path.exists():
        return Drama3Settings()
    try:
        raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8")).get("drama3", {})
    except tomllib.TOMLDecodeError as exc:
        raise Drama3Error(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise Drama3Error("[drama3] must be a table")

    def p(key: str) -> Path | None:
        v = raw.get(key)
        return Path(os.path.expanduser(v)) if isinstance(v, str) and v else None

    fit = raw.get("fit_target_mib", DEFAULT_FIT_TARGET_MIB)
    ctx = raw.get("ctx", CTX_LIMIT)
    if not isinstance(fit, int) or isinstance(fit, bool) or not 512 <= fit <= 65536:
        raise Drama3Error("drama3.fit_target_mib must be an integer from 512 to 65536")
    if not isinstance(ctx, int) or isinstance(ctx, bool) or not 512 <= ctx <= CTX_LIMIT:
        raise Drama3Error(f"drama3.ctx must be an integer from 512 to {CTX_LIMIT}")
    return Drama3Settings(p("runtime"), p("model"), p("mmproj"), fit, ctx)


@dataclass(frozen=True)
class Runtime:
    bin_dir: Path
    lib_dirs: tuple[Path, ...]

    @property
    def server(self) -> Path:
        return self.bin_dir / SERVER_BIN

    def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ if base is None else base)
        parts = [str(d) for d in self.lib_dirs]
        if env.get("LD_LIBRARY_PATH"):
            parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(parts)
        return env

    def describe(self) -> dict[str, Any]:
        return {"server": str(self.server), "lib_dirs": [str(d) for d in self.lib_dirs]}


def runtimes_root() -> Path:
    return data_dir() / "runtimes"


def weights_root() -> Path:
    return data_dir() / "drama3"


def _system_lib_dirs() -> list[Path]:
    dirs = [Path(d) for d in _SYSTEM_LIB_DIRS]
    extra = os.environ.get("NIX_LD_LIBRARY_PATH", "")
    dirs += [Path(d) for d in extra.split(":") if d]
    seen: list[Path] = []
    for d in dirs:
        if d.is_dir() and d not in seen:
            seen.append(d)
    return seen


def _runtime_at(bin_dir: Path) -> Runtime:
    server = bin_dir / SERVER_BIN
    if not server.is_file() or not os.access(server, os.X_OK):
        raise Drama3Error(f"{server} is missing or not executable")
    libs = [bin_dir]
    # cudart bundle unpacked next to the release (cudart-llama-*/libcudart.so.*)
    for sib in sorted(bin_dir.parent.glob("cudart-*")):
        if sib.is_dir() and any(sib.glob("libcudart.so*")):
            libs.append(sib)
    return Runtime(bin_dir, tuple(libs + _system_lib_dirs()))


def find_runtime(settings: Drama3Settings | None = None) -> Runtime:
    settings = settings or Drama3Settings()
    if settings.runtime:
        return _runtime_at(settings.runtime)
    root = runtimes_root()
    candidates = sorted(root.glob(f"*/{SERVER_BIN}")) + sorted(root.glob(f"*/*/{SERVER_BIN}"))
    for server in reversed(candidates):  # newest-named build first
        try:
            return _runtime_at(server.parent)
        except Drama3Error:
            continue
    raise Drama3Error(
        f"no llama.cpp runtime found under {root}; unpack an official llama.cpp release "
        "(with llama-server) there or set [drama3] runtime in config.toml"
    )


@dataclass(frozen=True)
class Weights:
    model: Path
    mmproj: Path
    can_clone: bool
    quant: str | None

    def describe(self) -> dict[str, Any]:
        return {
            "model": str(self.model),
            "mmproj": str(self.mmproj),
            "can_clone": self.can_clone,
            "quant": self.quant,
        }


def mmproj_can_clone(path: Path) -> bool:
    """True when the mmproj carries the codec encoder that voice cloning needs."""
    info = read_gguf(path)
    return bool(info.get("clip.has_audio_encoder")) and info.has_prefix("a.codec.")


def _check_model(path: Path) -> str | None:
    info = read_gguf(path, tensor_names=False)
    name = str(info.get("general.name", "")).lower()
    arch = str(info.get("general.architecture", ""))
    if "drama" not in name:
        raise Drama3Error(f"{path.name} is not a Drama 3 model (general.name={name!r})")
    if arch == "clip":
        raise Drama3Error(f"{path.name} is an mmproj, not the backbone")
    ftype = info.get("general.file_type")
    return str(ftype) if ftype is not None else None


def _check_mmproj(path: Path) -> None:
    info = read_gguf(path, tensor_names=False)
    if (
        info.get("general.architecture") != "clip"
        or info.get("clip.gen.audio.projector_type") != "drama3_gen"
    ):
        raise Drama3Error(f"{path.name} is not a Drama 3 mmproj")


def find_weights(settings: Drama3Settings | None = None) -> Weights:
    settings = settings or Drama3Settings()
    root = weights_root()
    if not settings.model and not settings.mmproj:
        from aivoice.drama3.store import active_paths

        active = active_paths()  # raises if the selection points at a missing file
        if active is not None:
            model, mmproj, clone = active
            try:
                quant = _check_model(model)
                _check_mmproj(mmproj)
            except (GGUFError, OSError) as exc:
                raise Drama3Error(f"cannot read the active Drama 3 weights: {exc}") from exc
            return Weights(model, mmproj, clone, quant)
    try:
        if settings.model:
            model = settings.model
        else:
            models = [p for p in sorted(root.rglob("*.gguf")) if not p.name.startswith("mmproj")]
            # prefer Q4_K_M (fits a 24 GB card with expert offload), then anything else
            models.sort(key=lambda p: (0 if "Q4_K_M" in p.name else 1, p.name))
            if not models:
                raise Drama3Error(f"no Drama 3 GGUF found under {root}")
            model = models[0]
        quant = _check_model(model)
        if settings.mmproj:
            mmproj = settings.mmproj
            _check_mmproj(mmproj)
            clone = mmproj_can_clone(mmproj)
        else:
            projs = sorted(p for p in root.rglob("*.gguf") if "mmproj" in p.name)
            if not projs:
                raise Drama3Error(f"no Drama 3 mmproj found under {root}")
            ranked = []
            for pr in projs:
                _check_mmproj(pr)
                ranked.append((not mmproj_can_clone(pr), pr.name, pr))
            ranked.sort()
            clone, mmproj = not ranked[0][0], ranked[0][2]
    except (GGUFError, OSError) as exc:
        raise Drama3Error(f"cannot read Drama 3 weights: {exc}") from exc
    return Weights(model, mmproj, clone, quant)
