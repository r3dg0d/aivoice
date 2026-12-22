"""Lifecycle of the local Drama 3 ``llama-server``.

The server listens only on a UNIX socket inside a private (0700) runtime
directory, so no TCP port is opened and other local users or web pages cannot
reach it. ``--offline`` stops llama.cpp from touching the network and the web
UI is disabled.

The process is identified by PID *and* its kernel start time *and* its command
line, all recorded at start, so ``stop`` can never signal an unrelated process
(for example another llama-server the user runs) after PID reuse.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aivoice.drama3.client import Drama3Client
from aivoice.drama3.runtime import (
    Drama3Error,
    Drama3Settings,
    Runtime,
    Weights,
)
from aivoice.storage import (
    StorageError,
    cache_dir,
    private_dir,
    read_json,
    write_json,
)

STATE_NAME = "drama3-server.json"
SOCKET_NAME = "drama3.sock"
START_TIMEOUT_S = 300.0


def run_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    root = Path(base) / "aivoice" if base and os.path.isabs(base) else cache_dir() / "run"
    return private_dir(root)


def log_path() -> Path:
    return private_dir(cache_dir() / "logs") / "drama3-server.log"


def _proc_start(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # fields after the parenthesised comm (which may contain spaces): state, ..., starttime (22)
    rest = stat[stat.rfind(")") + 2 :].split()
    if not rest or rest[0] in ("Z", "X"):  # exited (zombie awaiting reaping) counts as gone
        _reap(pid)
        return None
    return int(rest[19]) if len(rest) > 19 else None


def _reap(pid: int) -> None:
    """Collect our own exited child so it does not linger as a zombie."""
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)


def _proc_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [a.decode(errors="replace") for a in raw.split(b"\0") if a]


@dataclass
class ServerState:
    pid: int
    start_time: int
    server: str
    socket: str
    model: str
    mmproj: str
    can_clone: bool
    started_at: float
    build: str | None = None

    def owned(self) -> bool:
        """The recorded process is still running and is the one we started."""
        if _proc_start(self.pid) != self.start_time:
            return False
        argv = _proc_cmdline(self.pid)
        return self.server in argv[:2] and self.model in argv

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _state_path() -> Path:
    return run_dir() / STATE_NAME


def read_state() -> ServerState | None:
    path = _state_path()
    if not path.exists():
        return None
    try:
        raw = read_json(path)
        return ServerState(**raw)
    except (OSError, ValueError, TypeError, StorageError):
        return None


def _clear_state() -> None:
    d = run_dir()
    (d / STATE_NAME).unlink(missing_ok=True)
    (d / SOCKET_NAME).unlink(missing_ok=True)


def server_args(rt: Runtime, w: Weights, s: Drama3Settings, socket: Path) -> list[str]:
    return [
        str(rt.server),
        "-m",
        str(w.model),
        "-mm",
        str(w.mmproj),
        "--fit",
        "on",
        "--fit-target",
        str(s.fit_target_mib),
        "-c",
        str(s.ctx),
        "-np",
        "1",
        "--host",
        str(socket),
        "--no-webui",
        "--offline",
        "--no-slots",
    ]


def load_mode(w: Weights, s: Drama3Settings) -> str:
    """``none`` reads the experts that stay in RAM up front; ``mmap`` pages them in on use.

    Measured from a cold disk cache (RTX 4090, Q4_K_M, ~9.5 GB of experts in RAM): with mmap
    the first sentence took 55 s after a 20 s load, with ``none`` 5.4 s after 26 s. It needs
    that much free RAM, so memory-mapping stays the fallback.
    """
    from aivoice.drama3.catalog import estimate, probe_hardware

    hw = probe_hardware()
    est = estimate(w.model.stat().st_size, w.mmproj.stat().st_size, hw, s.fit_target_mib)
    in_ram = est.get("experts_in_ram_gb")
    if in_ram is None or hw.ram_available is None:
        return "mmap"
    return "none" if hw.ram_available / 1e9 >= in_ram + 5 else "mmap"


def status() -> dict[str, Any]:
    st = read_state()
    if st is None:
        return {"running": False}
    if not st.owned():
        _clear_state()
        return {"running": False, "stale_state_removed": True}
    info: dict[str, Any] = {"running": True, **st.to_json()}
    try:
        info["healthy"] = Drama3Client(Path(st.socket)).health()
    except Drama3Error as exc:
        info["healthy"] = False
        info["error"] = str(exc)
    return info


def _tail(path: Path, n: int = 12) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    keep = [ln for ln in lines if " E " in ln or "error" in ln.lower()] or lines
    return "\n".join(keep[-n:])


def _wait_ready(
    sock: Path,
    alive: Callable[[], bool],
    timeout_s: float,
    on_wait: Callable[[float], None] | None,
) -> None:
    client = Drama3Client(sock)
    t0 = time.monotonic()
    while not (sock.exists() and client.health()):
        if not alive():
            raise Drama3Error(f"llama-server stopped while loading:\n{_tail(log_path())}")
        if time.monotonic() - t0 > timeout_s:
            raise Drama3Error(f"llama-server did not become ready in {timeout_s:.0f} s")
        if on_wait:
            on_wait(time.monotonic() - t0)
        time.sleep(0.25)


def start(
    rt: Runtime,
    w: Weights,
    s: Drama3Settings,
    timeout_s: float = START_TIMEOUT_S,
    on_wait: Callable[[float], None] | None = None,
) -> ServerState:
    """Start the server (or reuse a healthy one with the same weights)."""
    current = read_state()
    if current is not None:
        if current.owned():
            if current.model == str(w.model) and current.mmproj == str(w.mmproj):
                # it may still be loading (started by another command)
                _wait_ready(Path(current.socket), current.owned, timeout_s, on_wait)
                return current
            raise Drama3Error(
                "a Drama 3 server with different weights is running; stop it first "
                "(aivoice drama3 stop)"
            )
        _clear_state()
    sock = run_dir() / SOCKET_NAME
    sock.unlink(missing_ok=True)
    log = log_path()
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            [*server_args(rt, w, s, sock), "--load-mode", load_mode(w, s)],
            stdin=subprocess.DEVNULL,
            stdout=fd,
            stderr=fd,
            env=rt.env(),
            start_new_session=True,
            close_fds=True,
        )
    finally:
        os.close(fd)
    start_time: int | None = None
    try:  # from here on, any interruption must not leave the server behind
        for _ in range(50):
            start_time = _proc_start(proc.pid)
            if start_time is not None:
                break
            time.sleep(0.01)
        if start_time is None:
            raise Drama3Error(f"llama-server exited immediately:\n{_tail(log)}")
        st = ServerState(
            pid=proc.pid,
            start_time=start_time,
            server=str(rt.server),
            socket=str(sock),
            model=str(w.model),
            mmproj=str(w.mmproj),
            can_clone=w.can_clone,
            started_at=time.time(),
        )
        write_json(_state_path(), st.to_json())
        _wait_ready(sock, lambda: proc.poll() is None, timeout_s, on_wait)
        props = Drama3Client(sock).props()
        _verify_props(props, w)
        st.build = props.get("build_info")
        write_json(_state_path(), st.to_json())
    except BaseException:
        proc.terminate()  # our own child, not yet reaped: the PID cannot have been reused
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        _clear_state()
        raise
    return st


def _verify_props(props: dict[str, Any], w: Weights) -> None:
    """Refuse to use a server that is not serving exactly the expected weights."""
    path = props.get("model_path")
    if path != str(w.model):
        raise Drama3Error(f"server reports model {path!r}, expected {str(w.model)!r}")
    if not (props.get("modalities") or {}).get("audio"):
        raise Drama3Error("server has no audio modality (mmproj not loaded)")


def _terminate(pid: int, start_time: int, st: ServerState | None = None) -> bool:
    def alive() -> bool:
        return _proc_start(pid) == start_time

    if not alive() or (st is not None and not st.owned()):
        return False
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not alive():
            return True
        time.sleep(0.1)
    if alive():
        os.kill(pid, signal.SIGKILL)
    return True


def stop() -> bool:
    """Stop the server aivoice started; returns False if none was running."""
    st = read_state()
    if st is None:
        return False
    stopped = _terminate(st.pid, st.start_time, st) if st.owned() else False
    _clear_state()
    return stopped


@contextlib.contextmanager
def session(
    rt: Runtime,
    w: Weights,
    s: Drama3Settings,
    keep: bool = False,
    on_wait: Callable[[float], None] | None = None,
) -> Iterator[tuple[Drama3Client, ServerState, bool]]:
    """Use the running server, or start one for this block (stopped after unless ``keep``).

    Yields ``(client, state, started_here)``.
    """
    existing = read_state()
    reuse = existing is not None and existing.owned()
    st = start(rt, w, s, on_wait=on_wait)
    try:
        yield Drama3Client(Path(st.socket)), st, not reuse
    finally:
        if not reuse and not keep:
            stop()
