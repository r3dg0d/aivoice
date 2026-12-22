"""``drama3-local``: Fish Audio Drama 3 on the local GPU through llama.cpp.

This is the programmatic entry point used by the CLI (and by other local
tools such as FilmCraft): :func:`speak` segments the text, synthesises each
segment on the local server and joins them with short pauses.
Nothing here contacts the network.

Voice anchoring: without a reference, a speaker tag does not give the same
voice in separate requests (measured: one narrator came out at 195 Hz in one
segment and 134 Hz in the next). So the first take of each speaker that is
short enough to be a complete reference (the model reads only 30 s) becomes
that speaker's reference for every later segment. A user reference is
speaker 0's anchor from the start.
"""

from __future__ import annotations

import io
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aivoice.audio_out import to_pcm
from aivoice.drama3.client import Drama3Client, Reference
from aivoice.drama3.runtime import Drama3Error
from aivoice.drama3.text import Segment, frame_budget, segment

BACKEND = "drama3-local"
ATTRIBUTION = "Built with Fish Audio"
LICENSE_NAME = "Fish Audio Community License v1.0"
SENTENCE_PAUSE_S = 0.25
PARAGRAPH_PAUSE_S = 0.6
ANCHOR_MAX_S = 28.0  # a take longer than this would be cut at 30 s, desynchronising its transcript


@dataclass
class SegmentResult:
    index: int
    text: str
    duration_s: float
    ttfa_s: float
    seconds: float
    speaker: int = 0
    reference: str | None = None  # "user", "anchor:<segment index>" or None

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "speaker": self.speaker,
            "reference": self.reference,
            "text": self.text,
            "duration_s": round(self.duration_s, 3),
            "ttfa_s": round(self.ttfa_s, 3),
            "seconds": round(self.seconds, 3),
        }


@dataclass
class Speech:
    sample_rate: int
    audio: np.ndarray
    segments: list[SegmentResult] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0


def speak(
    client: Drama3Client,
    text: str,
    reference: Reference | None = None,
    seed: int | None = None,
    max_chars: int = 600,
    progress: Callable[[Segment, SegmentResult | None, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    anchor: bool = True,
    voices: dict[int, tuple[Reference, str]] | None = None,
) -> Speech:
    """Speak ``text``. ``voices`` maps speaker numbers to (reference, label), e.g. a profile;
    ``reference`` is shorthand for speaker 0. Speakers without one are anchored to their
    first take (unless ``anchor`` is False)."""
    segs = segment(text, max_chars)
    anchors: dict[int, tuple[Reference, str]] = {}
    given = dict(voices or {})
    if reference is not None:
        given.setdefault(0, (reference, "user"))
    for spk, (given_ref, label) in given.items():
        if not 0 <= spk <= 15:
            raise ValueError("speakers are numbered 0 to 15")
        # llama.cpp documents an untagged transcript as speaker 0; tag only the others
        text = given_ref.text
        tagged = text if spk == 0 or text.startswith("<|speaker:") else f"<|speaker:{spk}|> {text}"
        anchors[spk] = (Reference(given_ref.audio, tagged), label)
    t0 = time.perf_counter()
    parts: list[np.ndarray] = []
    results: list[SegmentResult] = []
    rate = 0
    for seg in segs:
        if cancelled and cancelled():
            raise KeyboardInterrupt
        if progress:
            progress(seg, None, len(segs))
        seg_seed = None if seed is None else seed + seg.index
        found = anchors.get(seg.speaker)
        ref: Reference | None = found[0] if found else None
        ref_label: str | None = found[1] if found else None
        syn = client.synthesize(seg.text, ref, seg_seed, frame_budget(seg.text))
        if rate and syn.sample_rate != rate:
            raise Drama3Error("the server changed sample rate between segments")
        rate = syn.sample_rate
        parts.append(syn.audio)
        if seg.index < len(segs) - 1:
            pause = PARAGRAPH_PAUSE_S if seg.paragraph_end else SENTENCE_PAUSE_S
            parts.append(np.zeros(int(pause * rate), np.float32))
        if anchor and seg.speaker not in anchors and syn.duration_s <= ANCHOR_MAX_S:
            wav = wav_bytes(syn.audio, syn.sample_rate)
            anchors[seg.speaker] = (Reference(wav, seg.text), f"anchor:{seg.index}")
        res = SegmentResult(
            seg.index,
            seg.text,
            syn.duration_s,
            syn.ttfa_s,
            syn.seconds,
            seg.speaker,
            ref_label,
        )
        results.append(res)
        if progress:
            progress(seg, res, len(segs))
    audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return Speech(rate, audio, results, time.perf_counter() - t0)


def wav_bytes(audio: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(to_pcm(audio, 16))
    return buf.getvalue()
