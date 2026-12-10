"""aivoice command line.

Exit codes: 0 ok, 1 error, 2 usage, 3 refused (unsafe or incompatible model,
size limit, approval needed), 4 provider or network error, 130 cancelled.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

from aivoice import __version__
from aivoice.config import ConfigError, Settings, hf_token, load_settings
from aivoice.download import DownloadError
from aivoice.drama3.runtime import Drama3Error
from aivoice.library import (
    Installed,
    InstallError,
    Library,
    install_file,
    install_remote,
    install_url,
)
from aivoice.providers.hf import HuggingFace, ProviderError

EXIT_OK, EXIT_ERR, EXIT_USAGE, EXIT_REFUSED, EXIT_PROVIDER, EXIT_INT = 0, 1, 2, 3, 4, 130
USE_NOTE = (
    "Use voice models only for your own voice, original or fictional voices, or voices "
    "you have permission to use. Do not impersonate real people."
)


class Ctx:
    def __init__(self, args: argparse.Namespace) -> None:
        self.json: bool = args.json
        self.settings: Settings = load_settings()
        self.library = Library(self.settings.models_dir)

    def hf(self) -> HuggingFace:
        return HuggingFace(hf_token())

    def emit(self, kind: str, payload: dict[str, Any], text: Callable[[], str]) -> None:
        if self.json:
            print(
                json.dumps(
                    {"kind": f"aivoice.{kind}", "version": __version__, **payload},
                    ensure_ascii=False,
                )
            )
        else:
            print(text())


def _mb(n: int | None) -> str:
    return "?" if n is None else f"{n / 1e6:.1f} MB"


def _model_line(m: Installed) -> str:
    r = m.report
    star = "*" if m.favorite else " "
    return (
        f"{star} {m.name:32} {r.get('version')} {'f0' if r.get('f0') else 'no-f0'} "
        f"{(r.get('sample_rate') or 0) // 1000}k  index:{'yes' if m.has_index else 'no '}  "
        f"licence:{m.source.get('license') or 'unknown'}"
    )


def _progress(enabled: bool) -> Callable[[str, int, int | None], None] | None:
    if not enabled:
        return None
    last = {"pct": -1}

    def report(path: str, got: int, total: int | None) -> None:
        pct = int(got * 100 / total) if total else -1
        if pct != last["pct"]:
            last["pct"] = pct
            print(
                json.dumps({"event": "download", "file": path, "bytes": got, "total": total}),
                file=sys.stderr,
                flush=True,
            )

    return report


def _cancellable() -> tuple[Callable[[], bool], Callable[[], None]]:
    flag = {"v": False}

    def on_sigint(_s: int, _f: FrameType | None) -> None:
        flag["v"] = True

    old = signal.signal(signal.SIGINT, on_sigint)

    def restore() -> None:
        signal.signal(signal.SIGINT, old)

    return (lambda: flag["v"]), restore


# ---- commands --------------------------------------------------------------


def cmd_search(ctx: Ctx, args: argparse.Namespace) -> int:
    lic = args.license
    page = ctx.hf().search(
        args.query,
        language=args.language,
        license=lic,
        architecture=args.architecture,
        limit=args.limit,
        cursor=args.cursor,
    )
    hits = page.hits
    if args.licensed_only or ctx.settings.licensed_only:
        hits = [h for h in hits if h.license]
    ctx.emit(
        "search",
        {
            "provider": "huggingface",
            "hits": [h.to_dict() for h in hits],
            "next_cursor": page.next_cursor,
        },
        lambda: (
            "\n".join(
                f"{h.id:48} {h.license or 'no licence':12} {h.architecture_hint or '?':3} "
                f"↓{h.downloads or 0}"
                for h in hits
            )
            or "no models found"
        ),
    )
    return EXIT_OK


def cmd_info(ctx: Ctx, args: argparse.Namespace) -> int:
    d = ctx.hf().details(args.id)
    rev = d.revision[:10] if d.revision else "?"
    ctx.emit(
        "details",
        {**d.to_dict(), "use_note": USE_NOTE},
        lambda: "\n".join(
            [f"{d.id} @ {rev}  licence: {d.license or 'not stated'}"]
            + [f"  {f.kind:8} {_mb(f.size):>10}  {f.path}" for f in d.files if f.kind != "other"]
        ),
    )
    return EXIT_OK


def cmd_install(ctx: Ctx, args: argparse.Namespace) -> int:
    d = ctx.hf().details(args.id)
    picked = [
        f for f in d.files if f.path in filter(None, [args.file, args.index])
    ] or d.models + d.indexes[:1]
    total = sum(f.size or 0 for f in picked)
    if not args.yes:
        raise InstallError(
            f"this downloads about {_mb(total)} from {d.id} "
            f"(licence: {d.license or 'not stated'}); "
            f"re-run with --yes to proceed. {USE_NOTE}"
        )
    cancelled, restore = _cancellable()
    try:
        m = install_remote(
            ctx.library,
            d,
            max_bytes=ctx.settings.max_download_mb * 1024 * 1024,
            model_path=args.file,
            index_path=args.index,
            on_progress=_progress(args.progress),
            should_cancel=cancelled,
        )
    finally:
        restore()
    ctx.emit("installed", m.to_dict(), lambda: "installed " + _model_line(m))
    return EXIT_OK


def cmd_import(ctx: Ctx, args: argparse.Namespace) -> int:
    if not args.yes:
        raise InstallError(
            f"this downloads from a link you provided; re-run with --yes. {USE_NOTE}"
        )
    cancelled, restore = _cancellable()
    try:
        m = install_url(
            ctx.library,
            args.url,
            index_url=args.index,
            name=args.name,
            max_bytes=ctx.settings.max_download_mb * 1024 * 1024,
            on_progress=_progress(args.progress),
            should_cancel=cancelled,
        )
    finally:
        restore()
    ctx.emit("installed", m.to_dict(), lambda: "installed " + _model_line(m))
    return EXIT_OK


def cmd_import_file(ctx: Ctx, args: argparse.Namespace) -> int:
    m = install_file(
        ctx.library, Path(args.path), index=Path(args.index) if args.index else None, name=args.name
    )
    ctx.emit("installed", m.to_dict(), lambda: "installed " + _model_line(m))
    return EXIT_OK


def cmd_list(ctx: Ctx, args: argparse.Namespace) -> int:
    models = ctx.library.all()
    ctx.emit(
        "models",
        {"models": [m.to_dict() for m in models]},
        lambda: "\n".join(_model_line(m) for m in models) or "no models installed",
    )
    return EXIT_OK


def cmd_inspect(ctx: Ctx, args: argparse.Namespace) -> int:
    m = ctx.library.get(args.name)
    ctx.emit("model", m.to_dict(), lambda: json.dumps(m.to_dict(), indent=2))
    return EXIT_OK


def cmd_favorite(ctx: Ctx, args: argparse.Namespace) -> int:
    m = ctx.library.set_favorite(args.name, args.state == "on")
    ctx.emit("model", m.to_dict(), lambda: _model_line(m))
    return EXIT_OK


def cmd_delete(ctx: Ctx, args: argparse.Namespace) -> int:
    if not args.yes:
        raise InstallError(f"deleting {args.name} needs --yes")
    path = ctx.library.delete(args.name)
    ctx.emit("deleted", {"name": args.name, "path": str(path)}, lambda: f"deleted {args.name}")
    return EXIT_OK


def cmd_config(ctx: Ctx, args: argparse.Namespace) -> int:
    payload = {
        "models_dir": str(ctx.settings.models_dir),
        "max_download_mb": ctx.settings.max_download_mb,
        "licensed_only": ctx.settings.licensed_only,
        "hf_token": hf_token() is not None,
    }
    ctx.emit("config", payload, lambda: json.dumps(payload, indent=2))
    return EXIT_OK


# ---- parser ----------------------------------------------------------------


CONSENT_NOTE = (
    "Cloning needs --consent: confirm the reference is your own voice, or a voice whose "
    "owner agreed to this use. Imitating an identifiable person without consent is not "
    "allowed (Fish Audio Community License IV(b))."
)


def _drama3() -> tuple[Any, Any, Any]:
    from aivoice.drama3.runtime import find_runtime, find_weights, load_drama3_settings

    s = load_drama3_settings()
    return find_runtime(s), find_weights(s), s


def _stderr_event(enabled: bool, obj: dict[str, Any]) -> None:
    if enabled:
        print(json.dumps(obj), file=sys.stderr, flush=True)


def cmd_tts(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.audio_out import write_wav
    from aivoice.drama3 import server
    from aivoice.drama3.backend import ATTRIBUTION, BACKEND, LICENSE_NAME, speak
    from aivoice.drama3.client import Reference

    if args.backend != BACKEND:
        raise ValueError(f"unknown backend {args.backend!r} (available: {BACKEND})")
    if args.text is not None:
        text = args.text
    elif args.script == "-":
        text = sys.stdin.read()
    else:
        text = Path(args.script).read_text(encoding="utf-8")
    out = Path(args.output).expanduser()
    if out.exists() and not args.force:
        raise ValueError(f"{out} exists (use --force to replace it)")
    reference = None
    if args.ref:
        if not args.consent:
            return _fail(args, "consent", CONSENT_NOTE, EXIT_REFUSED)
        ref_text = args.ref_text
        if args.ref_text_file:
            ref_text = Path(args.ref_text_file).read_text(encoding="utf-8")
        if not ref_text:
            raise ValueError("--ref needs --ref-text or --ref-text-file (the exact transcript)")
        reference = Reference.load(Path(args.ref).expanduser(), ref_text)
    rt, w, s = _drama3()
    if reference is not None and not w.can_clone:
        return _fail(
            args,
            "refused",
            f"{w.mmproj.name} has no codec encoder, so it cannot clone a voice; "
            "install an mmproj converted with the codec encoder",
            EXIT_REFUSED,
        )
    is_cancelled, restore = _cancellable()

    def on_wait(t: float) -> None:
        if is_cancelled():
            raise KeyboardInterrupt
        _stderr_event(args.progress, {"event": "loading", "seconds": round(t, 1)})

    def on_progress(seg: Any, res: Any, total: int) -> None:
        ev = {"event": "segment", "index": seg.index, "total": total, "done": res is not None}
        if res is not None:
            ev.update(res.to_json())
        _stderr_event(args.progress, ev)

    try:
        with server.session(rt, w, s, keep=args.keep_server, on_wait=on_wait) as (
            client,
            st,
            started,
        ):
            speech = speak(
                client,
                text,
                reference,
                args.seed,
                args.max_chars,
                on_progress,
                is_cancelled,
                anchor=not args.no_anchor,
            )
    finally:
        restore()
    write_wav(out, speech.audio, speech.sample_rate, args.bits, overwrite=args.force)
    payload = {
        "output": str(out),
        "backend": BACKEND,
        "model": {"path": st.model, "mmproj": st.mmproj, "build": st.build},
        "cloned": reference is not None,
        "seed": args.seed,
        "sample_rate": speech.sample_rate,
        "bits": args.bits,
        "duration_s": round(speech.duration_s, 3),
        "seconds": round(speech.seconds, 3),
        "server_started": started,
        "segments": [r.to_json() for r in speech.segments],
        "license": LICENSE_NAME,
        "attribution": ATTRIBUTION,
    }
    ctx.emit(
        "tts",
        payload,
        lambda: (
            f"wrote {out} ({speech.duration_s:.1f} s, {len(speech.segments)} segment(s), "
            f"{speech.seconds:.1f} s to generate)\n{ATTRIBUTION} - {LICENSE_NAME}"
        ),
    )
    return EXIT_OK


def cmd_drama3(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.drama3 import server

    if args.action == "status":
        info: dict[str, Any] = {"server": server.status()}
        try:
            rt, w, _s = _drama3()
            info["runtime"] = rt.describe()
            info["weights"] = w.describe()
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            info["problem"] = str(exc)
        srv = info["server"]
        ctx.emit(
            "drama3.status",
            info,
            lambda: "\n".join(
                [
                    f"server:  {'running pid ' + str(srv['pid']) if srv['running'] else 'stopped'}",
                    f"model:   {info.get('weights', {}).get('model', '-')}",
                    f"mmproj:  {info.get('weights', {}).get('mmproj', '-')} "
                    f"(cloning {'yes' if info.get('weights', {}).get('can_clone') else 'no'})",
                    f"runtime: {info.get('runtime', {}).get('server', '-')}",
                ]
                + ([f"problem: {info['problem']}"] if "problem" in info else [])
            ),
        )
        return EXIT_OK
    if args.action == "start":
        rt, w, s = _drama3()
        st = server.start(
            rt,
            w,
            s,
            on_wait=lambda t: _stderr_event(
                args.progress, {"event": "loading", "seconds": round(t, 1)}
            ),
        )
        ctx.emit("drama3.server", st.to_json(), lambda: f"Drama 3 server running (pid {st.pid})")
        return EXIT_OK
    stopped = server.stop()
    ctx.emit(
        "drama3.server",
        {"stopped": stopped},
        lambda: "stopped" if stopped else "no Drama 3 server was running",
    )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aivoice", description="Local RVC voice conversion studio for Linux."
    )
    p.add_argument("--version", action="version", version=f"aivoice {__version__}")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("search", help="search RVC models on Hugging Face")
    sp.add_argument("query", nargs="?")
    sp.add_argument("--language", help="ISO code, e.g. en, ja")
    sp.add_argument("--license", help="licence id, e.g. mit, cc-by-4.0")
    sp.add_argument("--architecture", choices=("v1", "v2"), help="filter by tag hint")
    sp.add_argument(
        "--licensed-only", action="store_true", help="hide models without a stated licence"
    )
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("--cursor")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("info", help="files, sizes, licence and samples of a Hugging Face model")
    sp.add_argument("id")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser(
        "install", help="download, verify, convert and install a Hugging Face model"
    )
    sp.add_argument("id")
    sp.add_argument("--file", help="which .pth or .zip, when the repository has several")
    sp.add_argument("--index", help="which .index file")
    sp.add_argument("--yes", action="store_true")
    sp.add_argument("--progress", action="store_true")
    sp.set_defaults(func=cmd_install)

    sp = sub.add_parser("import", help="install from a direct https link you provide")
    sp.add_argument("url")
    sp.add_argument("--index", help="link to the .index file")
    sp.add_argument("--name")
    sp.add_argument("--yes", action="store_true")
    sp.add_argument("--progress", action="store_true")
    sp.set_defaults(func=cmd_import)

    sp = sub.add_parser("import-file", help="install a local .pth or .zip")
    sp.add_argument("path")
    sp.add_argument("--index")
    sp.add_argument("--name")
    sp.set_defaults(func=cmd_import_file)

    sp = sub.add_parser("list", help="installed models")
    sp.set_defaults(func=cmd_list)
    sp = sub.add_parser("inspect", help="compatibility report and provenance")
    sp.add_argument("name")
    sp.set_defaults(func=cmd_inspect)
    sp = sub.add_parser("favorite")
    sp.add_argument("name")
    sp.add_argument("state", choices=("on", "off"))
    sp.set_defaults(func=cmd_favorite)
    sp = sub.add_parser("delete")
    sp.add_argument("name")
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(func=cmd_delete)
    sp = sub.add_parser("config")
    sp.set_defaults(func=cmd_config)

    sp = sub.add_parser("tts", help="text to speech (local Fish Audio Drama 3)")
    src = sp.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="text to speak")
    src.add_argument("--script", help="UTF-8 text file to speak ('-' for stdin)")
    sp.add_argument("--backend", default="drama3-local")
    sp.add_argument("-o", "--output", required=True, help="output .wav")
    sp.add_argument("--ref", help="reference clip to clone (wav/mp3, first 30 s used)")
    sp.add_argument("--ref-text", help="exact transcript of --ref")
    sp.add_argument("--ref-text-file", help="file with the exact transcript of --ref")
    sp.add_argument(
        "--consent", action="store_true", help="the voice is yours or used with its owner's consent"
    )
    sp.add_argument("--seed", type=int, help="fixed seed for reproducible output")
    sp.add_argument("--max-chars", type=int, default=600, help="segment size (50-600 characters)")
    sp.add_argument(
        "--no-anchor",
        action="store_true",
        help="do not reuse each speaker's first take as its voice reference",
    )
    sp.add_argument("--bits", type=int, choices=(16, 24), default=16)
    sp.add_argument("--force", action="store_true", help="replace an existing output file")
    sp.add_argument(
        "--keep-server", action="store_true", help="leave the server running afterwards"
    )
    sp.add_argument("--progress", action="store_true", help="JSON progress events on stderr")
    sp.set_defaults(func=cmd_tts)

    sp = sub.add_parser("drama3", help="local Drama 3 server: status, start, stop")
    sp.add_argument("action", choices=("status", "start", "stop"))
    sp.add_argument("--progress", action="store_true")
    sp.set_defaults(func=cmd_drama3)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        ctx = Ctx(args)
        rc: int = args.func(ctx, args)
        return rc
    except DownloadError as exc:
        return _fail(
            args,
            "cancelled" if exc.cancelled else "download",
            str(exc),
            EXIT_INT if exc.cancelled else EXIT_REFUSED,
        )
    except InstallError as exc:
        return _fail(args, "refused", str(exc), EXIT_REFUSED)
    except ProviderError as exc:
        return _fail(args, "provider", str(exc), EXIT_PROVIDER)
    except KeyboardInterrupt:
        return _fail(args, "cancelled", "cancelled", EXIT_INT)
    except Drama3Error as exc:
        return _fail(args, "drama3", str(exc), EXIT_ERR)
    except (ConfigError, ValueError) as exc:
        return _fail(args, "error", str(exc), EXIT_USAGE)
    except OSError as exc:
        return _fail(args, "io", str(exc), EXIT_ERR)


def _fail(args: argparse.Namespace, code: str, message: str, rc: int) -> int:
    if getattr(args, "json", False):
        print(
            json.dumps(
                {"kind": "aivoice.error", "version": __version__, "code": code, "message": message}
            )
        )
    print(f"aivoice: {message}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
