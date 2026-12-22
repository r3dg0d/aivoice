"""Background jobs: run a long aivoice command detached, follow it, cancel it.

A job is ``aivoice --json <command> --progress`` started in its own session by
``python -m aivoice.jobrun <job dir>``. Its directory (private, under
``$XDG_CACHE_HOME/aivoice/jobs/<id>/``) holds ``job.json`` (command, PID and
kernel start time), ``events.jsonl`` (progress), ``result.json`` (the
command's JSON result) and ``exit`` (exit code). Only the commands in
``ALLOWED`` can run as jobs. Cancelling sends SIGINT - the same as Ctrl-C - and
only after verifying the process is the one this job started.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from aivoice.drama3.server import _proc_cmdline, _proc_start
from aivoice.storage import cache_dir, private_dir, read_json, write_json

ALLOWED = {
    ("narrate", "render"),
    ("narrate", "regen"),
    ("narrate", "check"),
    ("narrate", "export"),
    ("tts",),
    ("voices", "preview"),
    ("models", "download"),
    ("asr", "install"),
    ("runtime", "install"),
    ("benchmark",),
}
KEEP_DAYS = 7


class JobError(RuntimeError):
    pass


def jobs_root() -> Path:
    return private_dir(cache_dir() / "jobs")


def _allowed(argv: list[str]) -> bool:
    return any(tuple(argv[: len(a)]) == a for a in ALLOWED)


def _child_env() -> dict[str, str]:
    """A packaged aivoice (Nix) extends sys.path in its launcher; a new interpreter needs it too."""
    paths = [p for p in sys.path if p and Path(p).is_absolute()]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}


def submit(argv: list[str]) -> dict[str, Any]:
    if not argv or not _allowed(argv):
        allowed = ", ".join(" ".join(a) for a in sorted(ALLOWED))
        raise JobError(f"this command cannot run as a job (allowed: {allowed})")
    jid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    d = private_dir(jobs_root() / jid)
    job: dict[str, Any] = {"id": jid, "argv": argv, "created_at": time.time()}
    write_json(d / "job.json", job)
    proc = subprocess.Popen(  # noqa: S603 - fixed interpreter and module, argv validated above
        [sys.executable, "-m", "aivoice.jobrun", str(d)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=_child_env(),
        close_fds=True,
    )
    start = None
    for _ in range(100):
        start = _proc_start(proc.pid)
        if start is not None:
            break
        time.sleep(0.01)
    job.update({"pid": proc.pid, "start_time": start})
    write_json(d / "job.json", job)
    return status(jid)


def _owned(job: dict[str, Any], d: Path) -> bool:
    pid, start = job.get("pid"), job.get("start_time")
    if not pid or start is None or _proc_start(pid) != start:
        return False
    argv = _proc_cmdline(pid)
    return "aivoice.jobrun" in argv and str(d) in argv


def _last_event(d: Path) -> dict[str, Any] | None:
    p = d / "events.jsonl"
    if not p.exists():
        return None
    try:
        with p.open("rb") as fh:
            fh.seek(max(0, p.stat().st_size - 4096))
            lines = fh.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            ev = json.loads(line)
            if isinstance(ev, dict):
                return ev
        except json.JSONDecodeError:
            continue
    return None


def status(jid: str) -> dict[str, Any]:
    d = jobs_root() / jid
    if not (d / "job.json").is_file() or d.is_symlink():
        raise JobError(f"no job {jid!r}")
    job = read_json(d / "job.json")
    exit_file = d / "exit"
    out: dict[str, Any] = {"id": jid, "argv": job["argv"], "created_at": job["created_at"]}
    if exit_file.exists():
        code = int(exit_file.read_text().strip() or 1)
        out["state"] = {0: "done", 130: "cancelled"}.get(code, "failed")
        out["exit_code"] = code
        res = d / "result.json"
        if res.exists():
            lines = res.read_text(errors="replace").strip().splitlines()
            try:
                out["result"] = json.loads(lines[-1]) if lines else None
            except json.JSONDecodeError:
                out["result"] = None
    elif _owned(job, d):
        out["state"] = "running"
    else:
        out["state"] = "lost"  # the process ended without recording an exit code
    out["progress"] = _last_event(d)
    return out


def list_jobs() -> list[dict[str, Any]]:
    root = jobs_root()
    cutoff = time.time() - KEEP_DAYS * 86400
    out = []
    for d in sorted(root.iterdir(), reverse=True):
        if not (d / "job.json").is_file():
            continue
        st = status(d.name)
        if st["state"] != "running" and st["created_at"] < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            continue
        out.append(st)
    return out


def cancel(jid: str) -> bool:
    d = jobs_root() / jid
    st = status(jid)
    if st["state"] != "running":
        return False
    job = read_json(d / "job.json")
    if not _owned(job, d):
        return False
    os.kill(job["pid"], signal.SIGINT)
    return True


def wait(jid: str, timeout_s: float = 3600.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while True:
        st = status(jid)
        if st["state"] != "running":
            return st
        if time.monotonic() - t0 > timeout_s:
            raise JobError(f"job {jid} is still running after {timeout_s:.0f} s")
        time.sleep(0.5)
