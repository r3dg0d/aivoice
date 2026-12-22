"""Narration projects: a script split into segments, each with its own takes.

Layout (private, under ``$XDG_DATA_HOME/aivoice/projects/<name>/``)::

    project.json            script segments, takes, voices, anchors, exports
    takes/<segment>/take-N.wav
    anchors/spk-<N>-<id>.wav

* **Segments** have a speaker, text (point and scoped tags allowed inline), an
  optional direction (applied as a style prefix) and a pause after them.
* **Takes**: every render of a segment is kept; one is selected. A take
  records the seed, voice, timings and a fingerprint of what produced it
  (speaker, text, direction, voice), so a segment is ``ready`` when its
  selected take matches the current segment, ``stale`` after an edit or a
  voice change, and ``missing`` before its first render.
* **Voices**: a speaker uses a voice profile if one is assigned; otherwise its
  first rendered take becomes the speaker's *anchor* (its reference for every
  later segment, also in later sessions). ``anchor`` can re-cast a speaker
  from any take you prefer.
* Mutating operations take a project lock, so a background render and an edit
  cannot interleave.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import time
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aivoice.audio_out import write_wav
from aivoice.drama3.backend import ANCHOR_MAX_S, PARAGRAPH_PAUSE_S, SENTENCE_PAUSE_S, wav_bytes
from aivoice.drama3.client import Drama3Client, Reference
from aivoice.drama3.text import frame_budget, segment
from aivoice.narration import direction as dirn
from aivoice.storage import data_dir, private_dir, read_json, write_json

FORMAT = 1
PROJECT = "project.json"
LOCK = ".lock"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")
_SPK = re.compile(r"^<\|speaker:(\d{1,2})\|>\s*")


class ProjectError(ValueError):
    pass


class ProjectBusy(RuntimeError):
    pass


def projects_root() -> Path:
    return private_dir(data_dir() / "projects")


def slug(name: str) -> str:
    if not _NAME.match(name):
        raise ProjectError("project names: 1-64 letters, digits, spaces, '.', '_' or '-'")
    return re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        rate, width, n = w.getframerate(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768, rate
    b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
    v = (
        b[:, 0].astype(np.int32)
        | (b[:, 1].astype(np.int32) << 8)
        | (b[:, 2].astype(np.int32) << 16)
    )
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    return v.astype(np.float32) / (1 << 23), rate


@dataclass
class Project:
    dir: Path
    data: dict[str, Any]

    # ---- persistence -----------------------------------------------------
    @property
    def name(self) -> str:
        return str(self.data["name"])

    @property
    def segments(self) -> list[dict[str, Any]]:
        segs: list[dict[str, Any]] = self.data["segments"]
        return segs

    def save(self) -> None:
        self.data["updated_at"] = _now()
        write_json(self.dir / PROJECT, self.data)

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        fd = os.open(self.dir / LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ProjectBusy(f"project {self.name!r} is busy (a render is running)") from exc
            # reload under the lock so we never overwrite another writer's changes
            self.data = read_json(self.dir / PROJECT)
            yield
        finally:
            os.close(fd)

    # ---- lookups -----------------------------------------------------------
    def find(self, ref: str | int) -> dict[str, Any]:
        """A segment by 1-based position or id."""
        if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
            i = int(ref)
            if not 1 <= i <= len(self.segments):
                raise ProjectError(f"segment {i} does not exist (1-{len(self.segments)})")
            return self.segments[i - 1]
        for s in self.segments:
            if s["id"] == ref:
                return s
        raise ProjectError(f"no segment {ref!r}")

    def position(self, seg: dict[str, Any]) -> int:
        return self.segments.index(seg) + 1

    def voice_key(self, speaker: int) -> str:
        """What currently defines this speaker's voice."""
        prof = self.data["voices"].get(str(speaker))
        if prof:
            return f"profile:{prof['name']}:{prof['sha256'][:12]}"
        anc = self.data["anchors"].get(str(speaker))
        return f"anchor:{anc['id']}" if anc else "unanchored"

    def fingerprint(self, seg: dict[str, Any], voice_key: str | None = None) -> str:
        key = voice_key or self.voice_key(seg["speaker"])
        raw = json.dumps([seg["speaker"], seg["text"], seg["direction"], key])
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def take(self, seg: dict[str, Any], n: int | None = None) -> dict[str, Any] | None:
        n = seg["selected"] if n is None else n
        for t in seg["takes"]:
            if t["n"] == n:
                found: dict[str, Any] = t
                return found
        return None

    def status(self, seg: dict[str, Any]) -> str:
        t = self.take(seg)
        if t is None:
            return "missing"
        if not (self.dir / t["file"]).is_file():
            return "missing"
        return "ready" if t["fingerprint"] == self.fingerprint(seg) else "stale"

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {"ready": 0, "stale": 0, "missing": 0}
        dur = 0.0
        for s in self.segments:
            st = self.status(s)
            counts[st] += 1
            t = self.take(s)
            if t and st != "missing":
                dur += t["duration_s"] + s["pause_after"]
        return {**counts, "segments": len(self.segments), "duration_s": round(dur, 2)}

    def to_json(self) -> dict[str, Any]:
        segs = []
        for i, s in enumerate(self.segments, 1):
            segs.append({**s, "position": i, "status": self.status(s)})
        return {**self.data, "segments": segs, "dir": str(self.dir), "summary": self.summary()}


# ---- create / load ---------------------------------------------------------------


def _profile_ref(name: str) -> dict[str, Any]:
    from aivoice.voices import profiles

    p = profiles.get(name)
    data = p.reference_bytes()
    return {"name": p.name, "sha256": hashlib.sha256(data).hexdigest()}


def _new_segment(speaker: int, text: str, direction: str, pause: float) -> dict[str, Any]:
    dirn.check(text)
    return {
        "id": secrets.token_hex(3),
        "speaker": speaker,
        "text": text,
        "direction": dirn.check_style(direction) if direction else "",
        "pause_after": pause,
        "takes": [],
        "selected": None,
    }


def create(
    name: str,
    script: str,
    voices: dict[int, str] | None = None,
    speaker_names: dict[int, str] | None = None,
    max_chars: int = 600,
    seed: int | None = None,
    overwrite: bool = False,
) -> Project:
    d = projects_root() / slug(name)
    if d.exists():
        if not overwrite:
            raise ProjectError(f"a project named {name!r} exists (use --force to replace it)")
        shutil.rmtree(d)
    private_dir(d)
    segs = []
    parts = segment(script, max_chars)
    for i, s in enumerate(parts):
        text = _SPK.sub("", s.text, count=1)
        last = i == len(parts) - 1
        pause = 0.0 if last else (PARAGRAPH_PAUSE_S if s.paragraph_end else SENTENCE_PAUSE_S)
        segs.append(_new_segment(s.speaker, text, "", pause))
    data = {
        "format": FORMAT,
        "name": name,
        "created_at": _now(),
        "updated_at": _now(),
        "settings": {"max_chars": max_chars, "seed": seed},
        "voices": {str(k): _profile_ref(v) for k, v in (voices or {}).items()},
        "speaker_names": {str(k): v for k, v in (speaker_names or {}).items()},
        "anchors": {},
        "segments": segs,
        "exports": [],
    }
    write_json(d / PROJECT, data)
    return Project(d, data)


def load(name: str) -> Project:
    d = projects_root() / slug(name)
    p = d / PROJECT
    if d.is_symlink() or not p.is_file():
        raise ProjectError(f"no narration project named {name!r} (see: aivoice narrate list)")
    data = read_json(p)
    if data.get("format") != FORMAT:
        raise ProjectError("unsupported project format")
    return Project(d, data)


def all_projects() -> list[Project]:
    out = []
    for p in sorted(projects_root().glob(f"*/{PROJECT}")):
        with contextlib.suppress(OSError, ValueError):
            out.append(Project(p.parent, read_json(p)))
    return out


def delete(name: str) -> None:
    p = load(name)
    with p.lock():
        pass
    root = projects_root().resolve()
    if p.dir.resolve().parent != root:
        raise ProjectError("refusing to delete outside the projects directory")
    shutil.rmtree(p.dir)


# ---- editing -----------------------------------------------------------------------


def edit(
    p: Project,
    ref: str,
    text: str | None = None,
    direction: str | None = None,
    speaker: int | None = None,
    pause: float | None = None,
) -> tuple[dict[str, Any], list[str]]:
    with p.lock():
        seg = p.find(ref)
        warnings: list[str] = []
        if text is not None:
            t = " ".join(text.split())
            if not t:
                raise ProjectError("segment text cannot be empty")
            if _SPK.match(t) or "<|speaker:" in t:
                raise ProjectError("use --speaker instead of speaker tags in a segment")
            warnings = dirn.check(t)
            seg["text"] = t
        if direction is not None:
            seg["direction"] = dirn.check_style(direction)
        if speaker is not None:
            if not 0 <= speaker <= 15:
                raise ProjectError("speakers are 0 to 15")
            seg["speaker"] = speaker
        if pause is not None:
            if not 0 <= pause <= 10:
                raise ProjectError("pause must be 0 to 10 seconds")
            seg["pause_after"] = round(pause, 3)
        p.save()
        return seg, warnings


def add(
    p: Project,
    after: int,
    text: str,
    speaker: int = 0,
    direction: str = "",
    pause: float = SENTENCE_PAUSE_S,
) -> dict[str, Any]:
    with p.lock():
        if not 0 <= after <= len(p.segments):
            raise ProjectError(f"--after must be 0 to {len(p.segments)}")
        t = " ".join(text.split())
        if not t or "<|speaker:" in t:
            raise ProjectError("give plain segment text (use --speaker for the speaker)")
        seg = _new_segment(speaker, t, direction, pause)
        p.segments.insert(after, seg)
        p.save()
        return seg


def remove(p: Project, ref: str) -> dict[str, Any]:
    with p.lock():
        seg = p.find(ref)
        p.segments.remove(seg)
        shutil.rmtree(p.dir / "takes" / seg["id"], ignore_errors=True)
        p.save()
        return seg


def select(p: Project, ref: str, n: int) -> dict[str, Any]:
    with p.lock():
        seg = p.find(ref)
        if p.take(seg, n) is None:
            raise ProjectError(f"segment {p.position(seg)} has no take {n}")
        seg["selected"] = n
        p.save()
        return seg


def set_voice(p: Project, speaker: int, profile: str | None) -> None:
    with p.lock():
        if profile is None:
            p.data["voices"].pop(str(speaker), None)
        else:
            p.data["voices"][str(speaker)] = _profile_ref(profile)
        p.save()


def set_anchor(
    p: Project, speaker: int, ref: str | None, take_n: int | None = None
) -> dict[str, Any] | None:
    """Re-cast ``speaker`` from a take (or clear the anchor with ``ref=None``)."""
    with p.lock():
        old = p.data["anchors"].pop(str(speaker), None)
        if old:
            (p.dir / old["file"]).unlink(missing_ok=True)
        if ref is None:
            p.save()
            return None
        seg = p.find(ref)
        if seg["speaker"] != speaker:
            raise ProjectError(f"segment {p.position(seg)} is spoken by speaker {seg['speaker']}")
        t = p.take(seg, take_n)
        if t is None:
            raise ProjectError("that segment has no such take")
        if t["duration_s"] > ANCHOR_MAX_S:
            raise ProjectError(
                f"take is {t['duration_s']:.0f} s; an anchor must be at most {ANCHOR_MAX_S:.0f} s"
            )
        anc = _make_anchor(p, seg, t)
        p.save()
        return anc


def _make_anchor(p: Project, seg: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    aid = secrets.token_hex(3)
    rel = f"anchors/spk-{seg['speaker']}-{aid}.wav"
    private_dir(p.dir / "anchors")
    audio, rate = _read_wav(p.dir / t["file"])
    (p.dir / rel).write_bytes(wav_bytes(audio, rate))
    os.chmod(p.dir / rel, 0o600)
    anc = {
        "id": aid,
        "speaker": seg["speaker"],
        "file": rel,
        "text": t["spoken_text"],
        "segment": seg["id"],
        "take": t["n"],
        "created_at": _now(),
    }
    p.data["anchors"][str(seg["speaker"])] = anc
    # the take this anchor came from is, by definition, in the anchor's voice
    t["fingerprint"] = p.fingerprint(seg, f"anchor:{aid}")
    return anc


# ---- rendering -----------------------------------------------------------------------


def _reference(p: Project, speaker: int) -> tuple[Reference | None, str]:
    from aivoice.voices import profiles

    prof = p.data["voices"].get(str(speaker))
    if prof:
        pr = profiles.get(prof["name"])
        data = pr.reference_bytes()
        if hashlib.sha256(data).hexdigest() != prof["sha256"]:
            raise ProjectError(
                f"voice profile {prof['name']!r} changed since it was assigned; assign it again "
                f"(aivoice narrate voice {p.name!r} --speaker {speaker} {prof['name']!r})"
            )
        text = pr.transcript if speaker == 0 else f"<|speaker:{speaker}|> {pr.transcript}"
        return Reference(data, text), f"voice:{pr.name}"
    anc = p.data["anchors"].get(str(speaker))
    if anc:
        return Reference((p.dir / anc["file"]).read_bytes(), anc["text"]), f"anchor:{anc['id']}"
    return None, "none"


def targets(p: Project, refs: list[str] | None, mode: str) -> list[dict[str, Any]]:
    """Segments to render: explicit ``refs`` or by ``mode`` (missing | pending | all)."""
    if refs:
        return [p.find(r) for r in refs]
    if mode == "all":
        return list(p.segments)
    want = {"missing"} if mode == "missing" else {"missing", "stale"}
    return [s for s in p.segments if p.status(s) in want]


def render(
    p: Project,
    client: Drama3Client,
    refs: list[str] | None = None,
    mode: str = "pending",
    seed: int | None = None,
    progress: Callable[[dict[str, Any], dict[str, Any] | None, int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    build: str | None = None,
) -> list[dict[str, Any]]:
    """Render new takes; each new take becomes the selected one. Saves after every segment."""
    made: list[dict[str, Any]] = []
    with p.lock():
        todo = targets(p, refs, mode)
        base = seed if seed is not None else p.data["settings"].get("seed")
        for i, seg in enumerate(todo):
            if cancelled and cancelled():
                raise KeyboardInterrupt
            if progress:
                progress(seg, None, i, len(todo))
            ref, label = _reference(p, seg["speaker"])
            n = max([t["n"] for t in seg["takes"]], default=0) + 1
            take_seed = (
                (base + 1000 * (p.position(seg) - 1) + n) % (2**31)
                if base is not None
                else secrets.randbelow(2**31)
            )
            tagged = (
                f"<|speaker:{seg['speaker']}|> {seg['text']}" if seg["speaker"] else seg["text"]
            )
            text = dirn.apply_style(tagged, seg["direction"] or None)
            syn = client.synthesize(text, ref, take_seed, frame_budget(text))
            rel = f"takes/{seg['id']}/take-{n}.wav"
            private_dir(p.dir / "takes" / seg["id"])
            write_wav(p.dir / rel, syn.audio, syn.sample_rate, 24, overwrite=True)
            take = {
                "n": n,
                "file": rel,
                "seed": take_seed,
                "sample_rate": syn.sample_rate,
                "duration_s": round(syn.duration_s, 3),
                "ttfa_s": round(syn.ttfa_s, 3),
                "seconds": round(syn.seconds, 3),
                "voice": label,
                "spoken_text": text,
                "fingerprint": p.fingerprint(seg),
                "build": build,
                "created_at": _now(),
            }
            seg["takes"].append(take)
            seg["selected"] = n
            if label == "none" and syn.duration_s <= ANCHOR_MAX_S:
                _make_anchor(p, seg, take)
            p.save()
            made.append({"position": p.position(seg), "segment": seg["id"], **take})
            if progress:
                progress(seg, take, i, len(todo))
    return made


def check(
    p: Project,
    ears: Any,
    refs: list[str] | None = None,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Transcribe the selected takes and compare them with what they were asked to say.

    ``ears`` is an :class:`aivoice.asr.Recognizer`. The result is stored with each take; a
    flagged take is one to listen to, not proof of a mistake (names and whispers are hard).
    """
    from aivoice.asr import NAME, compare

    out = []
    with p.lock():
        todo = [s for s in targets(p, refs, "all") if p.status(s) != "missing"]
        for i, seg in enumerate(todo):
            if cancelled and cancelled():
                raise KeyboardInterrupt
            take = p.take(seg)
            if take is None:
                continue
            audio, rate = _read_wav(p.dir / take["file"])
            heard = ears.transcribe(audio, rate)
            c = compare(dirn.spoken(take["spoken_text"]), heard)
            take["check"] = {
                "ok": c.ok,
                "error_rate": round(c.error_rate, 3),
                "differences": c.differences,
                "heard": heard,
                "engine": NAME,
            }
            p.save()
            out.append({"position": p.position(seg), "take": take["n"], **take["check"]})
            if progress:
                progress(i, len(todo), out[-1])
    return out


# ---- assembly --------------------------------------------------------------------------


def assemble(
    p: Project, draft: bool = False
) -> tuple[np.ndarray, int, list[tuple[float, float, str, str | None]]]:
    """Concatenate the selected takes with their pauses; also returns segment timings."""
    problems = []
    for s in p.segments:
        st = p.status(s)
        if st == "missing" or (st == "stale" and not draft):
            problems.append(f"{p.position(s)} ({st})")
    if problems:
        raise ProjectError(
            "not ready: segment "
            + ", ".join(problems)
            + " - render them first (aivoice narrate render)"
            + ("" if draft else ", or export with --draft to use stale takes")
        )
    parts: list[np.ndarray] = []
    times: list[tuple[float, float, str, str | None]] = []
    rate = 0
    t = 0.0
    for s in p.segments:
        take = p.take(s)
        assert take is not None  # noqa: S101 - checked above
        audio, r = _read_wav(p.dir / take["file"])
        if rate and r != rate:
            raise ProjectError("takes have different sample rates")
        rate = r
        dur = len(audio) / r
        label = p.data["speaker_names"].get(str(s["speaker"]))
        times.append((t, t + dur, s["text"], label))
        parts.append(audio)
        gap = round(s["pause_after"] * r)
        if gap:
            parts.append(np.zeros(gap, np.float32))
        t += dur + gap / r
    if not parts:
        raise ProjectError("the project has no segments")
    return np.concatenate(parts), rate, times
