"""Write the finished narration (WAV or FLAC) and subtitles (SRT / WebVTT).

FLAC is encoded with the ``flac`` tool or ``ffmpeg`` when one is installed.

Subtitle timing: each segment's start and end are exact (they come from the
assembled audio). Inside a segment the text is split into cues of at most two
42-character lines and the segment's time is shared out by character count,
so cue boundaries inside a long segment are approximate.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aivoice.audio_out import to_pcm, write_wav
from aivoice.narration.direction import spoken

LINE = 42
CUE_CHARS = 2 * LINE


class ExportError(RuntimeError):
    pass


def write_audio(
    path: Path, audio: np.ndarray, rate: int, bits: int = 24, overwrite: bool = False
) -> str:
    """Write ``.wav`` or ``.flac``; returns the encoder used."""
    ext = path.suffix.lower()
    if ext == ".wav":
        write_wav(path, audio, rate, bits, overwrite=overwrite)
        return "wav"
    if ext != ".flac":
        raise ExportError("output must end in .wav or .flac")
    if path.is_symlink():
        raise ExportError(f"{path} is a symlink; refusing to write through it")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (use --force to replace it)")
    pcm = to_pcm(audio, bits)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp.flac")
    flac, ffmpeg = shutil.which("flac"), shutil.which("ffmpeg")
    if flac:
        argv = [
            flac,
            "--silent",
            "--force-raw-format",
            "--endian=little",
            "--sign=signed",
            "--channels=1",
            f"--bps={bits}",
            f"--sample-rate={rate}",
            "-8",
            "-o",
            str(tmp),
            "-",
        ]
        tool = "flac"
    elif ffmpeg:
        fmt = "s16le" if bits == 16 else "s24le"
        argv = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            fmt,
            "-ar",
            str(rate),
            "-ac",
            "1",
            "-i",
            "-",
            "-c:a",
            "flac",
            "-compression_level",
            "8",
        ]
        if bits == 24:
            argv += ["-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
        argv += ["-y", str(tmp)]
        tool = "ffmpeg"
    else:
        raise ExportError("FLAC needs the flac tool or ffmpeg; export .wav instead")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(argv, input=pcm, capture_output=True, check=True, timeout=600)  # noqa: S603
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except subprocess.CalledProcessError as exc:
        tmp.unlink(missing_ok=True)
        raise ExportError(
            f"FLAC encoding failed: {exc.stderr.decode(errors='replace')[-300:]}"
        ) from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tool


@dataclass
class Cue:
    start: float
    end: float
    text: str


def _lines(text: str) -> str:
    if len(text) <= LINE:
        return text
    cut = text.rfind(" ", 0, LINE + 1)
    cut = cut if cut > 0 else LINE
    return text[:cut].rstrip() + "\n" + text[cut:].lstrip()


def _chunks(text: str) -> list[str]:
    """Split spoken text into cue-sized pieces at sentence, clause, then word boundaries."""
    out: list[str] = []
    for sentence in re.split(r"(?<=[.!?…])\s+", text):
        s = sentence.strip()
        while len(s) > CUE_CHARS:
            cut = max(s.rfind(", ", 0, CUE_CHARS), s.rfind("; ", 0, CUE_CHARS))
            if cut < CUE_CHARS // 3:
                cut = s.rfind(" ", 0, CUE_CHARS)
            cut = cut if cut > 0 else CUE_CHARS
            out.append(s[: cut + 1].strip())
            s = s[cut + 1 :].strip()
        if s:
            out.append(s)
    return out


def cues(segments: list[tuple[float, float, str, str | None]]) -> list[Cue]:
    """``segments``: (start, end, text, speaker label or None) of each spoken segment."""
    result: list[Cue] = []
    for start, end, text, label in segments:
        words = spoken(text)
        if not words:
            continue
        if label:  # part of the first cue's text, so cue sizing accounts for it
            words = f"{label}: {words}"
        pieces = _chunks(words)
        total = sum(len(p) for p in pieces)
        t = start
        for i, piece in enumerate(pieces):
            share = (end - start) * len(piece) / total
            stop = end if i == len(pieces) - 1 else t + share
            result.append(Cue(t, stop, _lines(piece)))
            t = stop
    return result


def _ts(t: float, sep: str) -> str:
    ms = round(t * 1000)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def srt(cs: list[Cue]) -> str:
    return "\n".join(
        f"{i}\n{_ts(c.start, ',')} --> {_ts(c.end, ',')}\n{c.text}\n" for i, c in enumerate(cs, 1)
    )


def vtt(cs: list[Cue]) -> str:
    return "WEBVTT\n\n" + "\n".join(
        f"{_ts(c.start, '.')} --> {_ts(c.end, '.')}\n{c.text}\n" for c in cs
    )


def write_text(path: Path, text: str, overwrite: bool) -> None:
    if path.is_symlink():
        raise ExportError(f"{path} is a symlink")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (use --force to replace it)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
