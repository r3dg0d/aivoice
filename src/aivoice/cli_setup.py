"""CLI commands for installing the runtime and benchmarking."""

from __future__ import annotations

import argparse
import platform
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aivoice.cli import Ctx


def cmd_runtime(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice import cli, llamacpp

    if args.rcmd == "install" and args.yes:
        cancelled, restore = cli._cancellable()
        try:
            llamacpp.install(cli._progress(args.progress), cancelled)
        finally:
            restore()
    elif args.rcmd == "remove" and args.yes:
        gone = llamacpp.uninstall()
        ctx.emit(
            "runtime.removed", {"removed": gone}, lambda: "removed" if gone else "not installed"
        )
        return cli.EXIT_OK
    st = llamacpp.status()

    def text() -> str:
        if args.rcmd == "remove":
            return f"would delete {llamacpp.target()}\nre-run with --yes"
        if st["installed"]:
            return f"installed: {st['server']}"
        if "download_bytes" not in st:
            return str(st["problem"])
        return (
            f"not installed: llama.cpp {st['build']} (official ggml-org build, CUDA {st['cuda']}), "
            f"{st['download_bytes'] / 1e6:.0f} MB from github.com\n"
            "install it with: aivoice runtime install --yes"
        )

    ctx.emit("runtime.status", st, text)
    planned = args.rcmd == "remove" or (args.rcmd == "install" and not st["installed"])
    return cli.EXIT_REFUSED if planned else cli.EXIT_OK


def cmd_benchmark(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice import asr, benchmark, cli
    from aivoice.drama3 import server
    from aivoice.drama3.catalog import probe_hardware

    if not 1 <= args.runs <= 20:
        raise ValueError("--runs must be 1 to 20")
    rt, w, s = cli._drama3()
    already = bool(server.status().get("running"))

    def step(name: str) -> None:
        if args.progress:
            cli._stderr_event(True, {"event": "benchmark", "step": name})
        elif not ctx.json:
            print(f"  {name}...", flush=True)

    hw = probe_hardware()
    ears = asr.Recognizer() if asr.status()["ready"] else None
    step("loading the model")
    t0 = time.monotonic()
    with server.session(rt, w, s, keep=args.keep_server) as (client, st, _started):
        load = None if already else time.monotonic() - t0
        r = benchmark.run(client, st.pid, load, args.runs, w.can_clone, ears, step)
    r = {
        "gpu": hw.gpu,
        "driver": benchmark.nvidia_driver(),
        "machine": platform.machine(),
        "model": w.model.name,
        "runtime": st.build,
        "vram_free_before_gb": round(hw.vram_free / 1e9, 1) if hw.vram_free else None,
        **r,
    }

    def text() -> str:
        lines = [
            f"{r['gpu']} · {r['model']} · llama.cpp {r['runtime']}",
            "load                 " + (f"{r['load_s']} s" if r["load_s"] else "already loaded"),
            f"first sentence       {r['first_sentence_s']} s",
        ]
        for key, name in (("plain", "no voice"), ("cloned", "cloned voice")):
            if c := r.get(key):
                extra = f" ({c['reference_s']} s reference)" if "reference_s" in c else ""
                lines.append(
                    f"{name:20} first audio {c['first_audio_s']} s, "
                    f"{c['times_real_time']}x real time{extra}"
                )
        lines.append(f"VRAM peak            {r['vram_peak_gb']} GB (whole GPU)")
        lines.append(f"server RAM           {r['server_ram_gb']} GB")
        if "word_error_rate" in r:
            lines.append(f"word errors          {r['word_error_rate']:.1%}")
        return "\n".join(lines)

    ctx.emit("benchmark", r, text)
    return cli.EXIT_OK


def add_parsers(sub: Any) -> None:
    rp = sub.add_parser("runtime", help="llama.cpp runtime for Drama 3: status, install, remove")
    rp.add_argument("rcmd", choices=("status", "install", "remove"))
    rp.add_argument("--yes", action="store_true")
    rp.add_argument("--progress", action="store_true")
    rp.set_defaults(func=cmd_runtime)

    bp = sub.add_parser("benchmark", help="measure Drama 3 on this machine (synthetic speech)")
    bp.add_argument("--runs", type=int, default=3)
    bp.add_argument("--keep-server", action="store_true")
    bp.add_argument("--progress", action="store_true")
    bp.set_defaults(func=cmd_benchmark)
