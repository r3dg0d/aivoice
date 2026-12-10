"""Voice profiles: a prepared reference clip, its exact transcript and a consent record.

Stored privately under ``$XDG_DATA_HOME/aivoice/voices/<name>/`` (directory
0700, files 0600): ``profile.json`` and ``reference.wav``. Profiles never
leave the machine unless exported on purpose (``export`` writes a 0600 zip and
says it contains a voice recording).

Consent: creating or importing a profile requires a basis - ``self`` (your
own voice), ``permission`` (the speaker agreed; the note says who and how) or
``synthetic`` (a generated voice, for example saved from a Drama 3 take).
It is recorded with a timestamp and the statement that was confirmed. Fish
Audio's licence forbids imitating an identifiable person without consent.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aivoice.audio_out import to_pcm
from aivoice.storage import data_dir, private_dir, read_json, write_json, write_private
from aivoice.voices.refprep import RATE, ReferenceError, analyse, prepare

PROFILE = "profile.json"
REFERENCE = "reference.wav"
DEFAULT = "default.json"
FORMAT = 1
MAX_TRANSCRIPT = 1000
MAX_EXPORT_MEMBER = 30 * 1024 * 1024
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,47}$")
CONSENT_STATEMENTS = {
    "self": "This is my own voice.",
    "permission": "The speaker gave me permission to create and use a synthetic copy of their "
    "voice for this purpose.",
    "synthetic": "This voice was generated synthetically and does not belong to a real person.",
}


class ProfileError(ValueError):
    pass


def voices_root() -> Path:
    return private_dir(data_dir() / "voices")


def slug(name: str) -> str:
    if not _NAME.match(name):
        raise ProfileError("voice names: 1-48 letters, digits, spaces, '.', '_' or '-'")
    return re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")


def consent_record(basis: str, note: str | None) -> dict[str, Any]:
    if basis not in CONSENT_STATEMENTS:
        raise ProfileError(
            "consent must be 'self' (your own voice), 'permission' (the speaker agreed) or "
            "'synthetic' (a generated voice that belongs to no real person)"
        )
    if basis == "permission" and not (note and note.strip()):
        raise ProfileError("--consent permission needs --consent-note (who agreed, and how)")
    return {
        "basis": basis,
        "statement": CONSENT_STATEMENTS[basis],
        "note": (note or "").strip() or None,
        "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@dataclass
class Profile:
    dir: Path
    data: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.data["name"])

    @property
    def transcript(self) -> str:
        return str(self.data["reference"]["transcript"])

    @property
    def reference_path(self) -> Path:
        return self.dir / REFERENCE

    def reference_bytes(self) -> bytes:
        p = self.reference_path
        if p.is_symlink() or not p.is_file():
            raise ProfileError(f"{self.name}: reference audio is missing")
        return p.read_bytes()

    def to_json(self) -> dict[str, Any]:
        return {"id": self.dir.name, "dir": str(self.dir), **self.data}


def _wav_bytes(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(to_pcm(x, 16))
    return buf.getvalue()


def _check_transcript(text: str) -> str:
    t = " ".join(text.split())
    if not t:
        raise ProfileError("the transcript is empty; it must be exactly what is said in the clip")
    if len(t) > MAX_TRANSCRIPT:
        raise ProfileError(f"the transcript is longer than {MAX_TRANSCRIPT} characters")
    if "<|" in t:
        raise ProfileError("the transcript must not contain speaker tags")
    return t


def create(
    name: str,
    audio: np.ndarray,
    source_rate: int,
    transcript: str,
    consent: dict[str, Any],
    source: dict[str, Any],
    overwrite: bool = False,
) -> Profile:
    sid = slug(name)
    t = _check_transcript(transcript)
    prepared, analysis = prepare(audio, source_rate)
    d = voices_root() / sid
    if d.exists() and not overwrite:
        raise ProfileError(f"a voice named {name!r} exists (use --force to replace it)")
    private_dir(d)
    write_private(d / REFERENCE, _wav_bytes(prepared))
    data = {
        "format": FORMAT,
        "name": name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": "drama3-local",
        "reference": {
            "file": REFERENCE,
            "transcript": t,
            "duration_s": round(len(prepared) / RATE, 3),
            "sample_rate": RATE,
            "analysis": analysis.to_json(),
        },
        "consent": consent,
        "consent_history": [consent],
        "source": source,
    }
    write_json(d / PROFILE, data)
    return Profile(d, data)


def get(name: str) -> Profile:
    d = voices_root() / slug(name)
    p = d / PROFILE
    if d.is_symlink() or not p.is_file():
        raise ProfileError(f"no voice named {name!r} (see: aivoice voices list)")
    return Profile(d, read_json(p))


def all_profiles() -> list[Profile]:
    out = []
    for p in sorted(voices_root().glob(f"*/{PROFILE}")):
        try:
            out.append(Profile(p.parent, read_json(p)))
        except (OSError, ValueError):
            continue
    return out


def delete(name: str) -> None:
    prof = get(name)
    root = voices_root().resolve()
    target = prof.dir.resolve()
    if target.parent != root:
        raise ProfileError("refusing to delete outside the voices directory")
    if default_name() == prof.name:
        (voices_root() / DEFAULT).unlink(missing_ok=True)
    shutil.rmtree(target)


# ---- default voice ---------------------------------------------------------


def set_default(name: str | None) -> None:
    path = voices_root() / DEFAULT
    if name is None:
        path.unlink(missing_ok=True)
        return
    prof = get(name)
    write_json(path, {"name": prof.name})


def default_name() -> str | None:
    path = voices_root() / DEFAULT
    if not path.exists():
        return None
    try:
        n = read_json(path).get("name")
        return str(n) if n else None
    except (OSError, ValueError, AttributeError):
        return None


# ---- export / import --------------------------------------------------------


def export(name: str, dest: Path, overwrite: bool = False) -> Path:
    prof = get(name)
    if dest.is_symlink():
        raise ProfileError(f"{dest} is a symlink")
    if dest.exists() and not overwrite:
        raise ProfileError(f"{dest} exists (use --force)")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(PROFILE, json.dumps(prof.data, indent=2, ensure_ascii=False))
        z.writestr(REFERENCE, prof.reference_bytes())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(buf.getvalue())
    os.replace(tmp, dest)
    return dest


def import_zip(
    src: Path, consent: dict[str, Any], name: str | None = None, overwrite: bool = False
) -> Profile:
    try:
        with zipfile.ZipFile(src) as z:
            members = {i.filename: i for i in z.infolist()}
            if set(members) != {PROFILE, REFERENCE}:
                raise ProfileError("not an aivoice voice export (unexpected files inside)")
            for info in members.values():
                if info.file_size > MAX_EXPORT_MEMBER or info.is_dir():
                    raise ProfileError("voice export is too large or malformed")
            data = json.loads(z.read(PROFILE))
            ref = z.read(REFERENCE)
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError) as exc:
        raise ProfileError(f"{src.name} is not a readable voice export") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ProfileError("unsupported voice export format")
    try:
        with wave.open(io.BytesIO(ref)) as w:
            if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise ProfileError("the exported reference is not 44.1 kHz mono 16-bit")
            audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    except wave.Error as exc:
        raise ProfileError("the exported reference audio is damaged") from exc
    analyse(audio)  # sanity: raises on garbage
    transcript = str((data.get("reference") or {}).get("transcript", ""))
    prof = create(
        name or str(data.get("name", "")),
        audio,
        RATE,
        transcript,
        consent,
        {"kind": "import", "file": src.name, "original_created_at": data.get("created_at")},
        overwrite=overwrite,
    )
    history = [c for c in data.get("consent_history", []) if isinstance(c, dict)]
    prof.data["consent_history"] = [*history, consent]
    write_json(prof.dir / PROFILE, prof.data)
    return prof


__all__ = [
    "CONSENT_STATEMENTS",
    "Profile",
    "ProfileError",
    "ReferenceError",
    "all_profiles",
    "consent_record",
    "create",
    "default_name",
    "delete",
    "export",
    "get",
    "import_zip",
    "set_default",
    "slug",
]
