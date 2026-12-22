"""CLI commands for speech recognition and the experimental live mode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aivoice import asr

if TYPE_CHECKING:
    from aivoice.cli import Ctx


WARM_UP = (
    "Good morning, everyone. Is this working? The quick answer is yes, although nobody "
    "expected it before Thursday, and three people asked twice!"
)


def cmd_asr(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice import cli

    if args.acmd == "status":
        st = asr.status()
        ctx.emit(
            "asr.status",
            st,
            lambda: (
                f"{st['model']}: "
                + ("ready" if st["ready"] else "not ready")
                + ("" if st["installed"] else f", {st['download_bytes'] / 1e6:.0f} MB to download")
                + ("" if st["runtime"] else ", sherpa-onnx missing")
            ),
        )
        return cli.EXIT_OK
    if args.acmd == "install":
        if not args.yes:
            st = asr.status()
            ctx.emit(
                "asr.plan",
                st,
                lambda: (
                    f"would download {st['download_bytes'] / 1e6:.0f} MB from huggingface.co: "
                    + "; ".join(asr.LICENSES.values())
                    + "\nre-run with --yes"
                ),
            )
            return cli.EXIT_REFUSED
        cancelled, restore = cli._cancellable()
        try:
            asr.install(cli._progress(args.progress), cancelled)
        finally:
            restore()
        ctx.emit("asr.status", asr.status(), lambda: f"installed {asr.NAME}")
        return cli.EXIT_OK
    if args.acmd == "remove":
        if not args.yes:
            ctx.emit(
                "asr.plan",
                {"remove": str(asr.model_dir())},
                lambda: f"would delete {asr.model_dir()}\nre-run with --yes",
            )
            return cli.EXIT_REFUSED
        gone = asr.uninstall()
        ctx.emit("asr.removed", {"removed": gone}, lambda: "removed" if gone else "not installed")
        return cli.EXIT_OK
    from aivoice.voices import refprep

    audio, _rate = refprep.load(Path(args.file).expanduser())
    text = asr.Recognizer().transcribe(audio, refprep.RATE)
    ctx.emit("asr.transcript", {"text": text, "engine": asr.NAME}, lambda: text)
    return cli.EXIT_OK


def check_project(ctx: Ctx, args: argparse.Namespace, p: Any) -> int:
    """``narrate check``: listen to the selected takes and compare them with the script."""
    from aivoice import cli
    from aivoice.narration import project as proj

    ears = asr.Recognizer()
    cancelled, restore = cli._cancellable()

    def report(done: int, total: int, r: dict[str, Any]) -> None:
        cli._stderr_event(
            args.progress, {"event": "segment", "index": done, "total": total, "done": True, **r}
        )

    try:
        results = proj.check(p, ears, cli._ranges(args.segments), report, cancelled)
    finally:
        restore()
    flagged = [r for r in results if not r["ok"]]

    def text() -> str:
        lines = [f"checked {len(results)} take(s), {len(flagged)} to listen to"]
        for r in results:
            for d in r["differences"]:
                mark = " " if r["ok"] else "!"
                script, heard = d["script"] or "-", d["heard"] or "-"
                lines.append(f"{mark}{r['position']:3} script: {script} | heard: {heard}")
        return "\n".join(lines)

    ctx.emit(
        "narrate.checked", {"results": results, "flagged": [r["position"] for r in flagged]}, text
    )
    return cli.EXIT_OK


def cmd_devices(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.audio.devices import list_devices

    devs = list_devices()
    ctx.emit(
        "devices",
        {"devices": [d.to_dict() for d in devs]},
        lambda: "\n".join(
            f"{'*' if d.default else ' '} {d.kind:6} {d.name}  ({d.description})" for d in devs
        ),
    )
    return 0


def cmd_live(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice import cli
    from aivoice.audio.devices import list_devices, monitor_warning
    from aivoice.drama3 import server
    from aivoice.drama3.text import frame_budget
    from aivoice.live import Live, session

    voices = cli._voice_map(args)
    reference = voices[0][0] if voices else None
    if args.seconds is not None and not 1 <= args.seconds <= 86400:
        raise ValueError("--seconds must be 1 to 86400")
    if not 0.2 <= args.pause <= 2:
        raise ValueError("--pause must be 0.2 to 2 seconds")

    def emit(ev: dict[str, Any]) -> None:
        if ctx.json:
            print(json.dumps(ev, ensure_ascii=False), flush=True)
        elif ev["event"] == "heard":
            print(f"  {ev['text']}", flush=True)
        elif ev["event"] in ("started", "problem"):
            print(ev.get("message") or "listening; speak, then pause. Ctrl-C stops", flush=True)

    if warn := monitor_warning(list_devices(), args.monitor):
        emit({"event": "problem", "message": warn})
    ears = asr.Recognizer()
    splitter = asr.Endpointer(min_silence_s=args.pause)
    rt, w, s = cli._drama3()
    if reference is not None and not w.can_clone:
        raise ValueError(f"{w.mmproj.name} cannot clone; use --voice none or another mmproj")
    emit({"event": "loading"})
    with server.session(rt, w, s, keep=args.keep_server) as (client, _st, _started):
        # warm up: the first requests are slow while MoE experts are paged into RAM
        for _ in client.stream(WARM_UP, reference, 1, frame_budget(WARM_UP)):
            pass
        live = Live(client, ears, splitter, emit, reference, muted=args.muted)
        summary = session(live, args.input, args.monitor, args.seconds, args.control)
    lat = summary["latency_s"]
    ctx.emit(
        "live.stopped",
        {
            **summary,
            "voice": voices[0][1] if voices else None,
            "attribution": "Built with Fish Audio",
        },
        lambda: (
            f"stopped after {summary['seconds']} s, {summary['utterances']} utterance(s)"
            + (f", median delay {lat['median']} s" if lat else "")
        ),
    )
    sys.stdout.flush()
    return cli.EXIT_OK


def add_parsers(sub: Any) -> None:
    ap = sub.add_parser("asr", help="local speech recognition (Parakeet, CPU)")
    asub = ap.add_subparsers(dest="acmd", required=True)
    asub.add_parser("status")
    a = asub.add_parser("install", help="download the recogniser (about 674 MB)")
    a.add_argument("--yes", action="store_true")
    a.add_argument("--progress", action="store_true")
    a = asub.add_parser("transcribe")
    a.add_argument("file")
    a = asub.add_parser("remove")
    a.add_argument("--yes", action="store_true")
    ap.set_defaults(func=cmd_asr)

    d = sub.add_parser("devices", help="microphones and outputs (PipeWire)")
    d.set_defaults(func=cmd_devices)

    v = sub.add_parser(
        "live", help="EXPERIMENTAL: speak, and Drama 3 says it again into a virtual microphone"
    )
    v.add_argument("--input", help="microphone node name (default: system default; see devices)")
    v.add_argument("--voice", action="append", help="voice profile ('none': no reference, faster)")
    v.add_argument("--monitor", help="also play to this output (use headphones)")
    v.add_argument("--pause", type=float, default=0.5, help="silence that ends an utterance (s)")
    v.add_argument("--seconds", type=float, help="stop after this long")
    v.add_argument("--muted", action="store_true", help="start muted")
    v.add_argument(
        "--control",
        action="store_true",
        help="read JSON commands (mute, stop) on stdin; stops when stdin closes",
    )
    v.add_argument("--keep-server", action="store_true")
    v.set_defaults(func=cmd_live, ref=None)
