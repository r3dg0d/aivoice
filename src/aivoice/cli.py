"""aivoice command line.

Exit codes: 0 ok, 1 error, 2 usage, 3 refused (unsafe or incompatible model,
size limit, approval needed), 4 provider or network error, 130 cancelled.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

from aivoice import __version__
from aivoice.asr import ASRError
from aivoice.audio.devices import DeviceError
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
from aivoice.live import LiveError
from aivoice.providers.hf import HuggingFace, ProviderError
from aivoice.voices.record import RecordError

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


def _voice_map(args: argparse.Namespace) -> dict[int, tuple[Any, str]]:
    """Speaker -> (Reference, label) from --voice [N=]NAME, --ref, or the default voice."""
    from aivoice.drama3.client import Reference
    from aivoice.voices import profiles

    voices: dict[int, tuple[Any, str]] = {}
    use_default = True
    for item in args.voice or []:
        spk_s, sep, name = item.partition("=")
        spk, name = (int(spk_s), name) if sep and spk_s.isdigit() else (0, item)
        if name.lower() == "none":
            use_default = False
            continue
        if spk in voices:
            raise ValueError(f"speaker {spk} has two voices")
        prof = profiles.get(name)
        voices[spk] = (Reference(prof.reference_bytes(), prof.transcript), f"voice:{prof.name}")
    if args.ref:
        if not args.consent:
            raise PermissionError(CONSENT_NOTE)
        if 0 in voices:
            raise ValueError("--ref and --voice both set speaker 0")
        ref_text = args.ref_text
        if args.ref_text_file:
            ref_text = Path(args.ref_text_file).read_text(encoding="utf-8")
        if not ref_text:
            raise ValueError("--ref needs --ref-text or --ref-text-file (the exact transcript)")
        voices[0] = (Reference.load(Path(args.ref).expanduser(), ref_text), "user")
    if 0 not in voices and use_default:  # the default voice narrates speaker 0
        name = profiles.default_name()
        if name:
            prof = profiles.get(name)
            voices[0] = (Reference(prof.reference_bytes(), prof.transcript), f"voice:{prof.name}")
    return voices


def _synthesize(
    args: argparse.Namespace,
    text: str,
    voices: dict[int, tuple[Any, str]],
    out: Path,
    *,
    seed: int | None,
    bits: int = 16,
    force: bool = False,
    keep_server: bool = False,
    max_chars: int = 600,
    anchor: bool = True,
) -> dict[str, Any]:
    from aivoice.audio_out import write_wav
    from aivoice.drama3 import server
    from aivoice.drama3.backend import ATTRIBUTION, BACKEND, LICENSE_NAME, speak

    rt, w, s = _drama3()
    if voices and not w.can_clone:
        raise PermissionError(
            f"{w.mmproj.name} has no codec encoder, so it cannot clone a voice; "
            "install an mmproj converted with the codec encoder (aivoice models)"
        )
    is_cancelled, restore = _cancellable()
    progress = bool(getattr(args, "progress", False))

    def on_wait(t: float) -> None:
        if is_cancelled():
            raise KeyboardInterrupt
        _stderr_event(progress, {"event": "loading", "seconds": round(t, 1)})

    def on_progress(seg: Any, res: Any, total: int) -> None:
        ev = {"event": "segment", "index": seg.index, "total": total, "done": res is not None}
        if res is not None:
            ev.update(res.to_json())
        _stderr_event(progress, ev)

    try:
        with server.session(rt, w, s, keep=keep_server, on_wait=on_wait) as (client, st, started):
            speech = speak(
                client,
                text,
                None,
                seed,
                max_chars,
                on_progress,
                is_cancelled,
                anchor=anchor,
                voices=voices,
            )
    finally:
        restore()
    write_wav(out, speech.audio, speech.sample_rate, bits, overwrite=force)
    return {
        "output": str(out),
        "backend": BACKEND,
        "model": {"path": st.model, "mmproj": st.mmproj, "build": st.build},
        "cloned": bool(voices),
        "voices": {str(k): v[1] for k, v in sorted(voices.items())},
        "seed": seed,
        "sample_rate": speech.sample_rate,
        "bits": bits,
        "duration_s": round(speech.duration_s, 3),
        "seconds": round(speech.seconds, 3),
        "server_started": started,
        "segments": [r.to_json() for r in speech.segments],
        "license": LICENSE_NAME,
        "attribution": ATTRIBUTION,
    }


def cmd_tts(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.drama3.backend import ATTRIBUTION, BACKEND, LICENSE_NAME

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
    try:
        voices = _voice_map(args)
        payload = _synthesize(
            args,
            text,
            voices,
            out,
            seed=args.seed,
            bits=args.bits,
            force=args.force,
            keep_server=args.keep_server,
            max_chars=args.max_chars,
            anchor=not args.no_anchor,
        )
    except PermissionError as exc:
        code = "consent" if str(exc) == CONSENT_NOTE else "refused"
        return _fail(args, code, str(exc), EXIT_REFUSED)
    ctx.emit(
        "tts",
        payload,
        lambda: (
            f"wrote {out} ({payload['duration_s']:.1f} s, {len(payload['segments'])} segment(s), "
            f"{payload['seconds']:.1f} s to generate)\n{ATTRIBUTION} - {LICENSE_NAME}"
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


# ---- TTS model manager (Drama 3) -------------------------------------------


def _gb(n: int | None) -> str:
    return "?" if not n else f"{n / 1e9:.1f} GB"


def _pick_variant(variants: list[Any], name: str | None, what: str) -> Any:
    if name is None:
        return None
    if name.lower() == "none":
        return None
    for v in variants:
        if v.name.lower() == name.lower():
            return v
    names = ", ".join(v.name for v in variants) or "none"
    raise ValueError(f"no {what} {name!r} in this repository (available: {names})")


def _default_backbone(info: Any) -> Any:
    for v in info.backbones:
        if v.name == "Q4_K_M":
            return v
    return info.backbones[0] if info.backbones else None


def _default_mmproj(info: Any) -> Any:
    if not info.mmprojs:
        return None
    return sorted(info.mmprojs, key=lambda v: (not v.can_clone, v.size))[0]


def cmd_models(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.drama3 import catalog, server, store

    a = args.mcmd
    if a == "search":
        hits = catalog.search(ctx.hf(), args.query, args.limit, include_unrelated=args.all)

        def text() -> str:
            rows = []
            for h in hits:
                flag = " LICENCE CONFLICT" if h["license_conflict"] else ""
                run = "" if h["runnable"] else f" ({h['format']}, not runnable here)"
                rows.append(f"{h['label']:9} {h['id']}{run}{flag}  [{h['downloads'] or 0} dl]")
            return "\n".join(rows) or "no results"

        ctx.emit("models.search", {"hits": hits}, text)
        return EXIT_OK

    if a == "info":
        info = catalog.details(ctx.hf(), args.id, probe=not args.no_probe)
        hw = catalog.probe_hardware()
        mm = _default_mmproj(info)
        mm_size = mm.size if mm else 0
        estimates = {v.name: catalog.estimate(v.size, mm_size, hw) for v in info.backbones}
        payload = {**info.to_json(), "estimates": estimates}

        def text() -> str:
            lines = [
                f"{info.id}  [{info.label}]  revision {info.revision[:12]}",
                f"licence: {info.license}",
                f"base: {', '.join(info.base_models) or '-'} ({info.relation or '-'})",
            ]
            for v in info.backbones:
                e = estimates[v.name]
                lines.append(f"  backbone {v.name:10} {_gb(v.size):>9}  {e['verdict']}")
            for v in info.mmprojs:
                clone = {True: "can clone", False: "no cloning", None: "cloning unknown"}[
                    v.can_clone
                ]
                lines.append(f"  mmproj   {v.name:30} {_gb(v.size):>9}  {clone}")
            lines += [f"note: {n}" for n in info.notes]
            lines.append("estimates are approximate (calibrated on one RTX 4090 measurement)")
            return "\n".join(lines)

        ctx.emit("models.info", payload, text)
        return EXIT_OK

    if a == "download":
        info = catalog.details(ctx.hf(), args.id)
        bb = (
            _pick_variant(info.backbones, args.quant, "backbone quant")
            if args.quant
            else _default_backbone(info)
        )
        mm = (
            _pick_variant(info.mmprojs, args.mmproj, "mmproj")
            if args.mmproj
            else _default_mmproj(info)
        )
        total = (bb.size if bb else 0) + (mm.size if mm else 0)
        plan = {
            "id": info.id,
            "revision": info.revision,
            "label": info.label,
            "license": info.license,
            "license_conflict": info.license_conflict,
            "backbone": bb.to_json() if bb else None,
            "mmproj": mm.to_json() if mm else None,
            "total_bytes": total,
            "estimate": catalog.estimate(
                bb.size if bb else 0, mm.size if mm else 0, catalog.probe_hardware()
            )
            if bb
            else None,
            "notes": info.notes,
        }
        if not args.yes:
            ctx.emit(
                "models.plan",
                plan,
                lambda: (
                    f"would download {_gb(total)} from {info.id} [{info.label}] "
                    f"@ {info.revision[:12]}: "
                    + ", ".join(v.name for v in (bb, mm) if v)
                    + f"\nlicence: {info.license}\nre-run with --yes to download"
                ),
            )
            return EXIT_REFUSED
        is_cancelled, restore = _cancellable()
        report = _progress(args.progress)
        try:
            pkg = store.download(
                info,
                bb,
                mm,
                allow_community=args.allow_community,
                on_progress=report,
                should_cancel=is_cancelled,
            )
        finally:
            restore()
        payload = {"package": pkg.to_json()}
        if args.use:
            payload["active"] = store.use(
                pkg if bb else None,
                bb.name if bb else None,
                pkg if mm else None,
                mm.name if mm else None,
            )
        ctx.emit("models.downloaded", payload, lambda: f"installed {pkg.key}")
        return EXIT_OK

    if a == "list":
        active = store.read_active() or {}
        active_paths = {v.get("path") for k, v in active.items() if isinstance(v, dict)}
        pkgs = [p.to_json() for p in store.packages()]
        for p in pkgs:
            for f in p["files"]:
                f["active"] = str(Path(p["dir"]) / f["path"]) in active_paths

        def text() -> str:
            lines = []
            for p in pkgs:
                lines.append(f"{p['key']}  [{p['label']}]  {p['license']}")
                for f in p["files"]:
                    star = "*" if f["active"] else " "
                    clone = " can clone" if f.get("can_clone") else ""
                    lines.append(
                        f"  {star} {f['role']:8} {f['variant']:28} {_gb(f['size']):>9}{clone}"
                    )
            return "\n".join(lines) or "no Drama 3 models installed (aivoice models search)"

        ctx.emit("models.list", {"packages": pkgs, "active": active or None}, text)
        return EXIT_OK

    if a == "use":
        bpkg = store.find_package(args.package)
        mpkg = store.find_package(args.mmproj_package) if args.mmproj_package else bpkg
        has_bb = any(f.get("role") == "backbone" for f in bpkg.files)
        active = store.use(
            bpkg if has_bb else None,
            args.quant,
            mpkg if any(f.get("role") == "mmproj" for f in mpkg.files) else None,
            args.mmproj,
        )
        st = server.read_state()
        restarted = False
        if (
            st is not None
            and st.owned()
            and (st.model != active["backbone"]["path"] or st.mmproj != active["mmproj"]["path"])
        ):
            server.stop()
            restarted = True
        ctx.emit(
            "models.active",
            {"active": active, "server_stopped": restarted},
            lambda: (
                f"active: {active['backbone']['variant']} + {active['mmproj']['variant']}"
                + (" (cloning)" if active["mmproj"].get("can_clone") else " (no cloning)")
                + ("\nthe running server used other weights and was stopped" if restarted else "")
            ),
        )
        return EXIT_OK

    if a == "unload":
        stopped = server.stop()
        ctx.emit(
            "models.unloaded",
            {"stopped": stopped},
            lambda: "model unloaded (server stopped)" if stopped else "no model was loaded",
        )
        return EXIT_OK

    if a == "remove":
        pkg = store.find_package(args.package)
        size = sum(f["size"] for f in pkg.files)
        if not args.yes:
            ctx.emit(
                "models.plan",
                {"remove": pkg.to_json(), "bytes": size},
                lambda: f"would delete {pkg.key} ({_gb(size)}) at {pkg.dir}\nre-run with --yes",
            )
            return EXIT_REFUSED
        freed = store.remove(pkg)
        ctx.emit(
            "models.removed",
            {"key": pkg.key, "bytes": freed},
            lambda: f"removed {pkg.key} ({_gb(freed)})",
        )
        return EXIT_OK

    if a == "verify":
        chosen = [store.find_package(args.package)] if args.package else store.packages()
        results = {p.key: store.verify(p) for p in chosen}
        ok = all(r["ok"] for rs in results.values() for r in rs)

        def text() -> str:
            lines = []
            for k, rs in results.items():
                for r in rs:
                    lines.append(
                        f"{'ok ' if r['ok'] else 'BAD'} {k} {r['path']} {r.get('problem', '')}"
                    )
            return "\n".join(lines) or "nothing installed"

        ctx.emit("models.verify", {"ok": ok, "results": results}, text)
        return EXIT_OK if ok else EXIT_ERR

    # import
    prov = {
        k: v
        for k, v in (
            ("source_repo", args.source_repo),
            ("source_revision", args.source_revision),
            ("converter", args.converter),
            ("note", args.note),
        )
        if v
    }
    pkg = store.import_file(Path(args.file).expanduser(), args.name, prov, move=args.move)
    ctx.emit("models.imported", {"package": pkg.to_json()}, lambda: f"imported {pkg.key}")
    return EXIT_OK


# ---- voice profiles ----------------------------------------------------------

PREVIEW_TEXT = (
    "Hello! This is a short preview of this voice. "
    "[whispers] It can whisper, too. [laughs] And laugh a little."
)


def _voice_line(p: Any, default: str | None) -> str:
    r = p.data["reference"]
    star = "*" if p.name == default else " "
    warn = f"  ({len(r['analysis']['warnings'])} warning(s))" if r["analysis"]["warnings"] else ""
    return (
        f"{star} {p.name:24} {r['duration_s']:5.1f} s  consent: {p.data['consent']['basis']}{warn}"
    )


def _transcript(args: argparse.Namespace) -> str | None:
    if getattr(args, "transcript_file", None):
        return Path(args.transcript_file).read_text(encoding="utf-8")
    t: str | None = getattr(args, "transcript", None)
    return t


def cmd_voices(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.voices import profiles, record, refprep

    a = args.vcmd
    if a == "list":
        default = profiles.default_name()
        items = profiles.all_profiles()
        ctx.emit(
            "voices.list",
            {"voices": [p.to_json() for p in items], "default": default},
            lambda: (
                "\n".join(_voice_line(p, default) for p in items)
                or "no voices yet (aivoice voices create / record)"
            ),
        )
        return EXIT_OK
    if a == "show":
        p = profiles.get(args.name)
        ctx.emit("voices.profile", p.to_json(), lambda: json.dumps(p.to_json(), indent=2))
        return EXIT_OK
    if a == "passages":
        ctx.emit(
            "voices.passages",
            {"passages": record.PASSAGES},
            lambda: "\n".join(f"{i}: {t}" for i, t in enumerate(record.PASSAGES)),
        )
        return EXIT_OK
    if a == "check":
        audio, rate = refprep.load(Path(args.audio).expanduser())
        _prepared, analysis = refprep.prepare(audio, rate)
        ctx.emit(
            "voices.check",
            analysis.to_json(),
            lambda: (
                f"{analysis.duration_s:.1f} s of speech, SNR {analysis.snr_db:.0f} dB"
                + "".join(f"\nwarning: {w}" for w in analysis.warnings)
            ),
        )
        return EXIT_OK
    if a in ("create", "record"):
        consent = profiles.consent_record(args.consent, args.consent_note)
        if a == "create":
            transcript = _transcript(args)
            if not transcript:
                raise ValueError(
                    "--transcript or --transcript-file: exactly what is said in the clip"
                )
            src = Path(args.audio).expanduser()
            audio, rate = refprep.load(src)
            source = {"kind": "file", "file": src.name}
        else:
            if not 0 <= args.passage < len(record.PASSAGES):
                raise ValueError(f"--passage must be 0 to {len(record.PASSAGES) - 1}")
            transcript = _transcript(args) or record.PASSAGES[args.passage]
            if not ctx.json:
                print(f"Read aloud:\n\n  {transcript}\n", file=sys.stderr)
                for n in (3, 2, 1):
                    print(f"  recording in {n}...", file=sys.stderr, flush=True)
                    time.sleep(1)
                print(
                    f"  recording for {args.seconds:.0f} s (Ctrl-C to stop early)", file=sys.stderr
                )
            _stderr_event(
                args.progress, {"event": "recording", "seconds": args.seconds, "text": transcript}
            )
            stop, restore = _cancellable()
            try:
                audio = record.record(
                    args.seconds,
                    args.input,
                    should_stop=stop,
                    on_level=(
                        lambda t, db: _stderr_event(
                            args.progress, {"event": "level", "t": round(t, 2), "dbfs": db}
                        )
                    ),
                )
            finally:
                restore()
            rate = refprep.RATE
            source = {"kind": "recording", "input": args.input or "default"}
        prof = profiles.create(
            args.name, audio, rate, transcript, consent, source, overwrite=args.force
        )
        an = prof.data["reference"]["analysis"]
        ctx.emit(
            "voices.created",
            prof.to_json(),
            lambda: (
                f"created voice {prof.name} ({prof.data['reference']['duration_s']:.1f} s)"
                + "".join(f"\nwarning: {w}" for w in an["warnings"])
            ),
        )
        return EXIT_OK
    if a == "preview":
        from aivoice.drama3.client import Reference

        p = profiles.get(args.name)
        out = Path(args.output).expanduser() if args.output else p.dir / "preview.wav"
        voices = {0: (Reference(p.reference_bytes(), p.transcript), f"voice:{p.name}")}
        try:
            payload = _synthesize(
                args,
                args.text or PREVIEW_TEXT,
                voices,
                out,
                seed=args.seed,
                force=True,
                keep_server=args.keep_server,
            )
        except PermissionError as exc:
            return _fail(args, "refused", str(exc), EXIT_REFUSED)
        if out.parent == p.dir:
            os.chmod(out, 0o600)
        if args.play:
            import shutil as _sh
            import subprocess as _sp

            player = _sh.which("pw-play")
            if player is None:
                raise ValueError("pw-play (PipeWire) is not available to play the preview")
            _sp.run([player, str(out)], check=False, timeout=600)  # noqa: S603
        ctx.emit("voices.preview", payload, lambda: f"preview written to {out}")
        return EXIT_OK
    if a == "use":
        if args.none:
            profiles.set_default(None)
            ctx.emit("voices.default", {"default": None}, lambda: "no default voice")
            return EXIT_OK
        if not args.name:
            raise ValueError("give a voice name or --none")
        profiles.set_default(args.name)
        name = profiles.default_name()
        ctx.emit("voices.default", {"default": name}, lambda: f"default voice: {name}")
        return EXIT_OK
    if a == "export":
        dest = profiles.export(args.name, Path(args.output).expanduser(), overwrite=args.force)
        ctx.emit(
            "voices.exported",
            {"file": str(dest)},
            lambda: f"exported to {dest}\nit contains a recording of a voice: keep it private",
        )
        return EXIT_OK
    if a == "import":
        consent = profiles.consent_record(args.consent, args.consent_note)
        prof = profiles.import_zip(
            Path(args.file).expanduser(), consent, args.name, overwrite=args.force
        )
        ctx.emit("voices.created", prof.to_json(), lambda: f"imported voice {prof.name}")
        return EXIT_OK
    # delete
    prof = profiles.get(args.name)
    if not args.yes:
        ctx.emit(
            "voices.plan",
            {"delete": prof.to_json()},
            lambda: (
                f"would delete voice {prof.name} and its recording at {prof.dir}\nre-run with --yes"
            ),
        )
        return EXIT_REFUSED
    profiles.delete(args.name)
    ctx.emit("voices.deleted", {"name": prof.name}, lambda: f"deleted voice {prof.name}")
    return EXIT_OK


# ---- narration studio ----------------------------------------------------------


def _ranges(spec: str | None) -> list[str] | None:
    if not spec:
        return None
    out: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        a, sep, b = part.partition("-")
        if sep and a.isdigit() and b.isdigit():
            if int(b) < int(a) or int(b) - int(a) > 10000:
                raise ValueError(f"bad segment range {part!r}")
            out += [str(i) for i in range(int(a), int(b) + 1)]
        elif part:
            out.append(part)
    return out


def _pairs(items: list[str] | None, what: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for item in items or []:
        k, sep, v = item.partition("=")
        if not sep or not k.isdigit() or not v:
            raise ValueError(f"{what} must look like N=VALUE (speaker number)")
        out[int(k)] = v
    return out


def _segment_line(p: Any, s: dict[str, Any]) -> str:
    st = p.status(s)
    mark = {"ready": " ", "stale": "~", "missing": "!"}[st]
    take = f"take {s['selected']}/{len(s['takes'])}" if s["takes"] else "no takes"
    d = f" [{s['direction']}]" if s["direction"] else ""
    text = s["text"] if len(s["text"]) <= 70 else s["text"][:67] + "..."
    return f"{mark}{p.position(s):3} spk{s['speaker']:<2} {take:12}{d} {text}"


def _render(
    args: argparse.Namespace, p: Any, refs: list[str] | None, mode: str
) -> list[dict[str, Any]]:
    from aivoice.drama3 import server
    from aivoice.narration import project as proj

    rt, w, s = _drama3()
    if not w.can_clone:
        raise PermissionError(
            f"{w.mmproj.name} has no codec encoder: narration keeps voices consistent with "
            "references, which needs an mmproj with the codec encoder (aivoice models)"
        )
    is_cancelled, restore = _cancellable()
    progress = bool(getattr(args, "progress", False))

    def on_wait(t: float) -> None:
        if is_cancelled():
            raise KeyboardInterrupt
        _stderr_event(progress, {"event": "loading", "seconds": round(t, 1)})

    def on_seg(seg: dict[str, Any], take: dict[str, Any] | None, i: int, total: int) -> None:
        ev: dict[str, Any] = {
            "event": "segment",
            "position": p.position(seg),
            "index": i,
            "total": total,
            "done": take is not None,
        }
        if take:
            ev.update({k: take[k] for k in ("n", "duration_s", "ttfa_s", "seconds", "voice")})
        _stderr_event(progress, ev)

    try:
        with server.session(
            rt, w, s, keep=getattr(args, "keep_server", False), on_wait=on_wait
        ) as (
            client,
            st,
            _started,
        ):
            return proj.render(
                p, client, refs, mode, getattr(args, "seed", None), on_seg, is_cancelled, st.build
            )
    finally:
        restore()


def cmd_narrate(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice.narration import export as exp
    from aivoice.narration import loudness
    from aivoice.narration import project as proj

    a = args.ncmd
    try:
        if a == "new":
            script = (
                sys.stdin.read()
                if args.script == "-"
                else Path(args.script).read_text(encoding="utf-8")
            )
            voices = _pairs(args.voice, "--voice")
            if 0 not in voices and not args.no_default_voice:
                from aivoice.voices import profiles

                d = profiles.default_name()
                if d:
                    voices[0] = d
            p = proj.create(
                args.name,
                script,
                voices,
                _pairs(args.speaker_name, "--speaker-name"),
                args.max_chars,
                args.seed,
                overwrite=args.force,
            )
            ctx.emit(
                "narrate.project",
                p.to_json(),
                lambda: (
                    f"created {p.name}: {len(p.segments)} segment(s); "
                    f"render with: aivoice narrate render {p.name!r}"
                ),
            )
            return EXIT_OK
        if a == "list":
            items = proj.all_projects()
            ctx.emit(
                "narrate.list",
                {"projects": [{"name": x.name, "dir": str(x.dir), **x.summary()} for x in items]},
                lambda: (
                    "\n".join(
                        f"{x.name:30} {x.summary()['segments']:4} segments  "
                        f"{x.summary()['ready']} ready  {x.summary()['duration_s']:.0f} s"
                        for x in items
                    )
                    or "no projects (aivoice narrate new)"
                ),
            )
            return EXIT_OK
        p = proj.load(args.name)
        if a == "show":
            ctx.emit(
                "narrate.project",
                p.to_json(),
                lambda: (
                    "\n".join(_segment_line(p, s) for s in p.segments)
                    + "\n"
                    + json.dumps(p.summary())
                ),
            )
            return EXIT_OK
        if a in ("render", "regen"):
            refs: list[str] | None
            if a == "regen":
                if args.text is not None or args.direction is not None:
                    proj.edit(p, args.segment, text=args.text, direction=args.direction)
                refs, mode = [args.segment], "all"
            else:
                refs = _ranges(args.segments)
                mode = "all" if args.all else ("missing" if args.missing else "pending")
            made = _render(args, p, refs, mode)
            p = proj.load(args.name)
            ctx.emit(
                "narrate.rendered",
                {"takes": made, "summary": p.summary()},
                lambda: (
                    f"rendered {len(made)} take(s); "
                    + ", ".join(f"{k} {v}" for k, v in p.summary().items())
                ),
            )
            return EXIT_OK
        if a == "check":
            from aivoice.cli_speech import check_project

            return check_project(ctx, args, p)
        if a == "edit":
            seg, warnings = proj.edit(
                p, args.segment, args.text, args.direction, args.speaker, args.pause
            )
            ctx.emit(
                "narrate.segment",
                {**seg, "warnings": warnings},
                lambda: (
                    f"segment {p.position(seg)} updated (render it again)"
                    + "".join(f"\nwarning: {w}" for w in warnings)
                ),
            )
            return EXIT_OK
        if a == "add":
            seg = proj.add(p, args.after, args.text, args.speaker, args.direction or "")
            ctx.emit("narrate.segment", seg, lambda: f"added segment {args.after + 1}")
            return EXIT_OK
        if a == "remove":
            if not args.yes:
                seg = p.find(args.segment)
                ctx.emit(
                    "narrate.plan",
                    {"remove": seg},
                    lambda: (
                        f"would remove segment {p.position(seg)} and its {len(seg['takes'])} "
                        "take(s); re-run with --yes"
                    ),
                )
                return EXIT_REFUSED
            seg = proj.remove(p, args.segment)
            ctx.emit("narrate.removed", {"id": seg["id"]}, lambda: "segment removed")
            return EXIT_OK
        if a == "select":
            seg = proj.select(p, args.segment, args.take)
            ctx.emit("narrate.segment", seg, lambda: f"segment uses take {args.take}")
            return EXIT_OK
        if a == "voice":
            proj.set_voice(p, args.speaker, None if args.none else args.profile)
            p = proj.load(args.name)
            ctx.emit(
                "narrate.voices",
                {"voices": p.data["voices"], "summary": p.summary()},
                lambda: (
                    f"speaker {args.speaker}: {args.profile or 'no profile'}; "
                    f"{p.summary()['stale']} segment(s) now need rendering"
                ),
            )
            return EXIT_OK
        if a == "anchor":
            anc = proj.set_anchor(p, args.speaker, None if args.clear else args.segment, args.take)
            p = proj.load(args.name)
            ctx.emit(
                "narrate.anchor",
                {"anchor": anc, "summary": p.summary()},
                lambda: (
                    (
                        f"speaker {args.speaker} anchored to segment {args.segment}"
                        if anc
                        else "anchor cleared"
                    )
                    + f"; {p.summary()['stale']} segment(s) now need rendering"
                ),
            )
            return EXIT_OK
        if a == "play":
            import shutil as _sh
            import subprocess as _sp

            seg = p.find(args.segment)
            t = p.take(seg, args.take)
            if t is None:
                raise ValueError("that segment has no such take")
            player = _sh.which("pw-play")
            if player is None:
                raise ValueError("pw-play (PipeWire) is not available")
            _sp.run([player, str(p.dir / t["file"])], check=False, timeout=600)  # noqa: S603
            ctx.emit("narrate.played", {"file": str(p.dir / t["file"])}, lambda: "played")
            return EXIT_OK
        if a == "delete":
            if not args.yes:
                ctx.emit(
                    "narrate.plan",
                    {"delete": p.name},
                    lambda: f"would delete project {p.name} and all its takes; re-run with --yes",
                )
                return EXIT_REFUSED
            proj.delete(args.name)
            ctx.emit("narrate.deleted", {"name": p.name}, lambda: f"deleted {p.name}")
            return EXIT_OK
        # export
        out = Path(args.output).expanduser()
        if out.exists() and not args.force:
            raise ValueError(f"{out} exists (use --force to replace it)")
        _stderr_event(args.progress, {"event": "assembling"})
        audio, rate, times = proj.assemble(p, draft=args.draft)
        _stderr_event(args.progress, {"event": "mastering"})
        m = loudness.master(audio, rate, args.lufs, args.true_peak)
        tool = exp.write_audio(out, m.audio, rate, args.bits, overwrite=args.force)
        subs: dict[str, str] = {}
        if args.srt or args.vtt:
            labelled = [
                (s, e, t, lab if args.subtitle_speakers else None) for s, e, t, lab in times
            ]
            cs = exp.cues(labelled)
            if args.srt:
                exp.write_text(Path(args.srt).expanduser(), exp.srt(cs), args.force)
                subs["srt"] = str(Path(args.srt).expanduser())
            if args.vtt:
                exp.write_text(Path(args.vtt).expanduser(), exp.vtt(cs), args.force)
                subs["vtt"] = str(Path(args.vtt).expanduser())
        warnings = []
        if abs(m.output_lufs - args.lufs) > 0.5:
            warnings.append(
                f"reached {m.output_lufs:.1f} LUFS, not {args.lufs:.1f}: the true-peak ceiling "
                "limits how loud this narration can get without distortion"
            )
        report = {
            "output": str(out),
            "encoder": tool,
            "duration_s": round(len(m.audio) / rate, 3),
            "sample_rate": rate,
            "bits": args.bits,
            "target_lufs": args.lufs,
            "ceiling_dbtp": args.true_peak,
            "loudness": m.to_json(),
            "subtitles": subs,
            "draft": args.draft,
            "warnings": warnings,
            "attribution": "Built with Fish Audio",
        }
        with p.lock():
            p.data["exports"].append(
                {**report, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            )
            p.save()
        ctx.emit(
            "narrate.exported",
            report,
            lambda: (
                f"wrote {out} ({report['duration_s']:.1f} s, {m.output_lufs:.1f} LUFS, "
                f"true peak {m.true_peak_dbtp:.1f} dBTP)"
                + "".join(f"\n{k}: {v}" for k, v in subs.items())
                + "".join(f"\nwarning: {w}" for w in warnings)
            ),
        )
        return EXIT_OK
    except proj.ProjectBusy as exc:
        return _fail(args, "busy", str(exc), EXIT_REFUSED)
    except PermissionError as exc:
        return _fail(args, "refused", str(exc), EXIT_REFUSED)


def cmd_jobs(ctx: Ctx, args: argparse.Namespace) -> int:
    from aivoice import jobs

    try:
        if args.jcmd == "submit":
            argv = [a for a in args.command if a != "--"]
            st = jobs.submit(argv)
        elif args.jcmd == "list":
            items = jobs.list_jobs()
            ctx.emit(
                "jobs.list",
                {"jobs": items},
                lambda: (
                    "\n".join(f"{j['id']}  {j['state']:9} {' '.join(j['argv'])}" for j in items)
                    or "no jobs"
                ),
            )
            return EXIT_OK
        elif args.jcmd == "status":
            st = jobs.status(args.id)
        elif args.jcmd == "wait":
            st = jobs.wait(args.id, args.timeout)
        else:
            ok = jobs.cancel(args.id)
            ctx.emit(
                "jobs.cancel",
                {"id": args.id, "signalled": ok},
                lambda: "cancelling" if ok else "not running",
            )
            return EXIT_OK
    except jobs.JobError as exc:
        return _fail(args, "job", str(exc), EXIT_USAGE)
    ctx.emit(
        "jobs.status",
        st,
        lambda: (
            f"{st['id']}  {st['state']}  {' '.join(st['argv'])}"
            + (f"\nprogress: {json.dumps(st['progress'])}" if st.get("progress") else "")
        ),
    )
    return EXIT_OK


def _mark(ok: bool | None) -> str:
    return "--  " if ok is None else ("ok  " if ok else "FAIL")


def cmd_doctor(ctx: Ctx, args: argparse.Namespace) -> int:
    """Local health report: runtime, weights, server, hardware, tools. No network."""
    import shutil as _sh

    from aivoice.drama3 import catalog, server
    from aivoice.drama3.runtime import find_runtime, find_weights, load_drama3_settings
    from aivoice.storage import data_dir

    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    info: dict[str, Any] = {}
    try:
        s = load_drama3_settings()
        rt = find_runtime(s)
        info["runtime"] = rt.describe()
        check("runtime", True, str(rt.server))
    except Exception as exc:  # noqa: BLE001 - reported
        s = None
        check("runtime", False, str(exc))
    weights = None
    try:
        weights = find_weights(s)
        info["weights"] = weights.describe()
        check("weights", True, f"{weights.model.name} + {weights.mmproj.name}")
        check(
            "voice cloning",
            weights.can_clone,
            "mmproj has the codec encoder"
            if weights.can_clone
            else "mmproj has no codec encoder (cloning, voices and narration anchors unavailable)",
        )
    except Exception as exc:  # noqa: BLE001 - reported
        check("weights", False, str(exc))
    srv = server.status()
    info["server"] = srv
    check(
        "server",
        None,
        "running (model loaded)" if srv.get("running") else "stopped (loads on demand)",
    )
    hw = catalog.probe_hardware()
    info["hardware"] = {
        "gpu": hw.gpu,
        "vram_total_gb": round(hw.vram_total / 1e9, 2) if hw.vram_total else None,
        "vram_free_gb": round(hw.vram_free / 1e9, 2) if hw.vram_free else None,
        "ram_total_gb": round(hw.ram_total / 1e9, 2) if hw.ram_total else None,
        "ram_available_gb": round(hw.ram_available / 1e9, 2) if hw.ram_available else None,
    }
    check("gpu", hw.gpu is not None, hw.gpu or "no NVIDIA GPU detected")
    if weights is not None and not srv.get("running"):
        est = catalog.estimate(weights.model.stat().st_size, weights.mmproj.stat().st_size, hw)
        info["estimate"] = est
        check("memory", est.get("fits"), str(est.get("verdict")))
    free = _sh.disk_usage(data_dir() if data_dir().exists() else Path.home()).free
    info["disk_free_gb"] = round(free / 1e9, 1)
    check("disk", free > 5e9, f"{free / 1e9:.0f} GB free for models and projects")
    tools = {t: _sh.which(t) is not None for t in ("ffmpeg", "flac", "pw-record", "pw-play")}
    info["tools"] = tools
    check(
        "flac export",
        tools["flac"] or tools["ffmpeg"],
        "flac or ffmpeg" if (tools["flac"] or tools["ffmpeg"]) else "install flac or ffmpeg",
    )
    check(
        "recording",
        tools["pw-record"],
        "pw-record (PipeWire)" if tools["pw-record"] else "pw-record missing",
    )
    from aivoice import asr

    info["asr"] = asr.status()
    check(
        "speech check",
        info["asr"]["ready"] or None,
        "ready" if info["asr"]["ready"] else "optional: aivoice asr install",
    )
    info["checks"] = checks
    info["license"] = "Fish Audio Community License v1.0"
    info["attribution"] = "Built with Fish Audio"
    ok = all(c["ok"] is not False for c in checks if c["name"] in ("runtime", "weights"))
    ctx.emit(
        "doctor",
        {"ok": ok, **info},
        lambda: "\n".join(f"{_mark(c['ok'])} {c['name']:14} {c['detail']}" for c in checks),
    )
    return EXIT_OK if ok else EXIT_ERR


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
    sp.add_argument(
        "--voice",
        action="append",
        metavar="[N=]NAME",
        help="voice profile for speaker N (default 0); repeatable; 'none' skips the default voice",
    )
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

    mp = sub.add_parser("models", help="Drama 3 models: search, info, download, list, use, ...")
    msub = mp.add_subparsers(dest="mcmd", required=True)
    m = msub.add_parser("search", help="Drama 3 repositories on Hugging Face (labelled)")
    m.add_argument("query", nargs="?")
    m.add_argument("--limit", type=int, default=30)
    m.add_argument(
        "--all", action="store_true", help="also GGUF repos that do not declare the base model"
    )
    m = msub.add_parser("info", help="files, quants, licence, cloning support, memory estimates")
    m.add_argument("id")
    m.add_argument("--no-probe", action="store_true", help="do not read mmproj headers remotely")
    m = msub.add_parser("download", help="download a backbone quant and an mmproj (resumable)")
    m.add_argument("id")
    m.add_argument("--quant", help="backbone quant, e.g. Q4_K_M ('none' for mmproj only)")
    m.add_argument("--mmproj", help="mmproj name from 'models info' ('none' to skip)")
    m.add_argument("--allow-community", action="store_true", help="allow a community upload")
    m.add_argument("--use", action="store_true", help="make it the active model afterwards")
    m.add_argument("--yes", action="store_true", help="confirm the download")
    m.add_argument("--progress", action="store_true")
    msub.add_parser("list", help="installed packages and the active model")
    m = msub.add_parser("use", help="choose the active backbone and mmproj")
    m.add_argument("package", help="package key or repository id (see: models list)")
    m.add_argument("--quant", help="backbone quant inside the package")
    m.add_argument("--mmproj-package", help="take the mmproj from another package")
    m.add_argument("--mmproj", help="mmproj name inside that package")
    msub.add_parser("unload", help="free the GPU (stop the server)")
    m = msub.add_parser("remove", help="delete an installed package")
    m.add_argument("package")
    m.add_argument("--yes", action="store_true")
    m = msub.add_parser("verify", help="re-check SHA-256 of installed files")
    m.add_argument("package", nargs="?")
    m = msub.add_parser("import", help="add a local GGUF (e.g. an mmproj you converted)")
    m.add_argument("file")
    m.add_argument("--name", required=True)
    m.add_argument("--source-repo")
    m.add_argument("--source-revision")
    m.add_argument("--converter")
    m.add_argument("--note")
    m.add_argument("--move", action="store_true", help="move instead of copy")
    mp.set_defaults(func=cmd_models)

    vp = sub.add_parser("voices", help="voice profiles: create, record, preview, use, ...")
    vsub = vp.add_subparsers(dest="vcmd", required=True)

    def consent_args(x: argparse.ArgumentParser) -> None:
        x.add_argument(
            "--consent",
            required=True,
            choices=("self", "permission", "synthetic"),
            help="self: your own voice; permission: the speaker agreed (add --consent-note); "
            "synthetic: a generated voice that belongs to no real person",
        )
        x.add_argument("--consent-note", help="who agreed, when and how")

    v = vsub.add_parser("create", help="make a voice from a clip and its exact transcript")
    v.add_argument("name")
    v.add_argument("--audio", required=True)
    v.add_argument("--transcript")
    v.add_argument("--transcript-file")
    consent_args(v)
    v.add_argument("--force", action="store_true")
    v = vsub.add_parser("record", help="record a reference from a microphone (PipeWire)")
    v.add_argument("name")
    v.add_argument("--seconds", type=float, default=12.0)
    v.add_argument("--input", help="PipeWire source node (default: system default)")
    v.add_argument("--passage", type=int, default=0, help="passage to read (voices passages)")
    v.add_argument("--transcript", help="if you read your own text instead")
    consent_args(v)
    v.add_argument("--force", action="store_true")
    v.add_argument("--progress", action="store_true")
    vsub.add_parser("passages", help="texts to read aloud when recording")
    v = vsub.add_parser("check", help="quality check of a clip without saving anything")
    v.add_argument("--audio", required=True)
    vsub.add_parser("list")
    v = vsub.add_parser("show")
    v.add_argument("name")
    v = vsub.add_parser("preview", help="speak a sample with this voice")
    v.add_argument("name")
    v.add_argument("--text")
    v.add_argument("-o", "--output")
    v.add_argument("--seed", type=int)
    v.add_argument("--play", action="store_true", help="play it through PipeWire")
    v.add_argument("--keep-server", action="store_true")
    v.add_argument("--progress", action="store_true")
    v = vsub.add_parser("use", help="default voice for tts")
    v.add_argument("name", nargs="?")
    v.add_argument("--none", action="store_true")
    v = vsub.add_parser("export", help="write a voice to a private .zip")
    v.add_argument("name")
    v.add_argument("-o", "--output", required=True)
    v.add_argument("--force", action="store_true")
    v = vsub.add_parser("import", help="add a voice from an export")
    v.add_argument("file")
    v.add_argument("--name")
    consent_args(v)
    v.add_argument("--force", action="store_true")
    v = vsub.add_parser("delete")
    v.add_argument("name")
    v.add_argument("--yes", action="store_true")
    vp.set_defaults(func=cmd_voices)

    np_ = sub.add_parser("narrate", help="narration studio: projects, takes, regenerate, export")
    nsub = np_.add_subparsers(dest="ncmd", required=True)
    n = nsub.add_parser("new", help="create a project from a script")
    n.add_argument("name")
    n.add_argument("--script", required=True, help="UTF-8 script ('-' for stdin)")
    n.add_argument(
        "--voice", action="append", metavar="N=PROFILE", help="voice profile per speaker"
    )
    n.add_argument("--speaker-name", action="append", metavar="N=NAME", help="label for subtitles")
    n.add_argument("--no-default-voice", action="store_true")
    n.add_argument("--max-chars", type=int, default=600)
    n.add_argument("--seed", type=int, help="base seed (reproducible takes)")
    n.add_argument("--force", action="store_true")
    nsub.add_parser("list")
    n = nsub.add_parser("show")
    n.add_argument("name")
    n = nsub.add_parser("render", help="render missing and stale segments (or --all / --segments)")
    n.add_argument("name")
    n.add_argument("--segments", help="e.g. 1,4-6")
    n.add_argument("--all", action="store_true", help="new takes for every segment")
    n.add_argument("--missing", action="store_true", help="only segments never rendered")
    n.add_argument("--seed", type=int)
    n.add_argument("--keep-server", action="store_true")
    n.add_argument("--progress", action="store_true")
    n = nsub.add_parser(
        "regen", help="new take of one segment (optionally with new text/direction)"
    )
    n.add_argument("name")
    n.add_argument("segment")
    n.add_argument("--text")
    n.add_argument("--direction", help="delivery for the whole line, e.g. 'quietly, with dread'")
    n.add_argument("--seed", type=int)
    n.add_argument("--keep-server", action="store_true")
    n.add_argument("--progress", action="store_true")
    n = nsub.add_parser("check", help="listen to the takes and flag words that differ")
    n.add_argument("name")
    n.add_argument("--segments", help="e.g. 1,4-6")
    n.add_argument("--progress", action="store_true")
    n = nsub.add_parser("edit")
    n.add_argument("name")
    n.add_argument("segment")
    n.add_argument("--text")
    n.add_argument("--direction", help="'' clears it")
    n.add_argument("--speaker", type=int)
    n.add_argument("--pause", type=float, help="seconds of silence after the segment")
    n = nsub.add_parser("add")
    n.add_argument("name")
    n.add_argument("--after", type=int, required=True, help="0 = at the start")
    n.add_argument("--text", required=True)
    n.add_argument("--speaker", type=int, default=0)
    n.add_argument("--direction")
    n = nsub.add_parser("remove")
    n.add_argument("name")
    n.add_argument("segment")
    n.add_argument("--yes", action="store_true")
    n = nsub.add_parser("select", help="use another take of a segment")
    n.add_argument("name")
    n.add_argument("segment")
    n.add_argument("take", type=int)
    n = nsub.add_parser("voice", help="assign a voice profile to a speaker")
    n.add_argument("name")
    n.add_argument("profile", nargs="?")
    n.add_argument("--speaker", type=int, default=0)
    n.add_argument("--none", action="store_true")
    n = nsub.add_parser("anchor", help="re-cast a speaker from one of its takes")
    n.add_argument("name")
    n.add_argument("--speaker", type=int, required=True)
    n.add_argument("--segment")
    n.add_argument("--take", type=int)
    n.add_argument("--clear", action="store_true")
    n = nsub.add_parser("play", help="play a take through PipeWire")
    n.add_argument("name")
    n.add_argument("segment")
    n.add_argument("--take", type=int)
    n = nsub.add_parser("export", help="master and write WAV/FLAC, optional subtitles")
    n.add_argument("name")
    n.add_argument("-o", "--output", required=True, help=".wav or .flac")
    n.add_argument("--lufs", type=float, default=-16.0, help="target loudness (default -16)")
    n.add_argument("--true-peak", type=float, default=-1.0, help="ceiling in dBTP (default -1)")
    n.add_argument("--bits", type=int, choices=(16, 24), default=24)
    n.add_argument("--srt")
    n.add_argument("--vtt")
    n.add_argument("--subtitle-speakers", action="store_true", help="prefix cues with names")
    n.add_argument("--draft", action="store_true", help="allow stale takes")
    n.add_argument("--force", action="store_true")
    n.add_argument("--progress", action="store_true")
    n = nsub.add_parser("delete")
    n.add_argument("name")
    n.add_argument("--yes", action="store_true")
    np_.set_defaults(func=cmd_narrate)

    jp = sub.add_parser("jobs", help="background jobs: submit, list, status, wait, cancel")
    jsub = jp.add_subparsers(dest="jcmd", required=True)
    j = jsub.add_parser("submit", help="run a command in the background, e.g. -- narrate render P")
    j.add_argument("command", nargs=argparse.REMAINDER)
    jsub.add_parser("list")
    for name in ("status", "cancel"):
        j = jsub.add_parser(name)
        j.add_argument("id")
    j = jsub.add_parser("wait")
    j.add_argument("id")
    j.add_argument("--timeout", type=float, default=3600)
    jp.set_defaults(func=cmd_jobs)

    from aivoice import cli_setup, cli_speech

    cli_speech.add_parsers(sub)
    cli_setup.add_parsers(sub)

    dp = sub.add_parser("doctor", help="local health report (runtime, weights, GPU, tools)")
    dp.set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def on_term(_s: int, _f: FrameType | None) -> None:
        raise KeyboardInterrupt  # unwind, so a model server started here is stopped too

    in_main = threading.current_thread() is threading.main_thread()
    old = signal.signal(signal.SIGTERM, on_term) if in_main else None
    try:
        return _run(args)
    finally:
        if in_main:
            signal.signal(signal.SIGTERM, old)


def _run(args: argparse.Namespace) -> int:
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
    except RecordError as exc:
        return _fail(args, "record", str(exc), EXIT_ERR)
    except (ASRError, LiveError, DeviceError) as exc:
        return _fail(args, "speech", str(exc), EXIT_ERR)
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
