"""Run the conversion worker in an isolated, resource-limited subprocess.

Isolation layers, from strongest to weakest:
  * the worker's restricted unpickler cannot run code from the file;
  * it runs in a separate process with ``-I`` (no user site, no env paths)
    and a scrubbed environment;
  * memory, CPU time, file size and open files are capped (setrlimit);
  * where unprivileged user namespaces are available it has no network.
"""

from __future__ import annotations

import json
import resource
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MEM_LIMIT = 12 * 1024**3
CPU_SECONDS = 600
FILE_LIMIT = 6 * 1024**3
TIMEOUT = 900


@dataclass
class ConvertResult:
    ok: bool
    report: dict[str, Any] | None
    error: str | None
    unsafe: bool
    isolated_network: bool


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _netless_prefix() -> list[str]:
    unshare = shutil.which("unshare")
    if not unshare:
        return []
    try:
        ok = (
            subprocess.run(  # noqa: S603
                [unshare, "--net", "--map-root-user", "true"],
                capture_output=True,
                timeout=10,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return [unshare, "--net", "--map-root-user"] if ok else []


def convert(src: Path, out_dir: Path) -> ConvertResult:
    prefix = _netless_prefix()
    pkg_root = str(Path(__file__).resolve().parents[2])
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": str(out_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # -I ignores environment paths, so hand the worker this process's import
    # path explicitly (it holds aivoice and numpy, wherever they are installed).
    paths = [pkg_root, *(p for p in sys.path if p and Path(p).is_absolute())]
    code = (
        f"import sys; sys.path[:0] = {paths!r}; "
        "from aivoice.models.worker import main; sys.exit(main(sys.argv[1:]))"
    )
    cmd = [*prefix, sys.executable, "-I", "-c", code, str(src), str(out_dir)]
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            env=env,
            preexec_fn=_limits,
            check=False,
            cwd=out_dir.parent,
        )
    except subprocess.TimeoutExpired:
        return ConvertResult(False, None, "conversion timed out", False, bool(prefix))
    line = (proc.stdout.strip().splitlines() or [""])[-1]
    try:
        doc = json.loads(line)
    except ValueError:
        tail = (proc.stderr.strip().splitlines() or ["no output"])[-1][:300]
        reason = "killed (resource limit)" if proc.returncode < 0 else tail
        return ConvertResult(False, None, f"conversion failed: {reason}", False, bool(prefix))
    return ConvertResult(
        ok=bool(doc.get("ok")),
        report=doc.get("report"),
        error=doc.get("error"),
        unsafe=bool(doc.get("unsafe")),
        isolated_network=bool(prefix),
    )
