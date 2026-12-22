"""Split text into segments that fit Drama 3's 4096-position budget.

The prompt (text tokens, plus up to 30 s of reference codes when cloning)
and the generated frames (one per ~46 ms) share 4096 positions, so long text
is synthesised in segments of whole sentences, and a new segment starts at
every speaker change, so each segment has exactly one speaker and starts with
its tag (``<|speaker:N|>``; untagged text is speaker 0). Inline direction
tags such as ``[whispers]`` pass through unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SPEAKER_RE = re.compile(r"<\|speaker:(\d{1,2})\|>")
_SENTENCE_RE = re.compile("(?<=[.!?\u2026\u3002\uff01\uff1f])[\"')\\]]*\\s+")
FRAME_S = 2048 / 44100
MAX_SEGMENT_CHARS = 600


@dataclass(frozen=True)
class Segment:
    index: int
    text: str  # always starts with its speaker tag
    speaker: int
    paragraph_end: bool  # a paragraph break follows this segment


def _sentences(paragraph: str) -> list[str]:
    out: list[str] = []
    for s in _SENTENCE_RE.split(paragraph.strip()):
        s = s.strip()
        if not s:
            continue
        while len(s) > MAX_SEGMENT_CHARS:  # a single very long sentence: cut at a comma/space
            cut = max(s.rfind(", ", 0, MAX_SEGMENT_CHARS), s.rfind(" ", 0, MAX_SEGMENT_CHARS))
            cut = cut if cut > MAX_SEGMENT_CHARS // 2 else MAX_SEGMENT_CHARS
            out.append(s[: cut + 1].strip())
            s = s[cut + 1 :].strip()
        if s:
            out.append(s)
    return out


def _turns(paragraph: str, speaker: int) -> tuple[list[tuple[int, str]], int]:
    """Split a paragraph at speaker tags into (speaker, text) turns."""
    turns: list[tuple[int, str]] = []
    pos = 0
    for m in SPEAKER_RE.finditer(paragraph):
        before = paragraph[pos : m.start()].strip()
        if before:
            turns.append((speaker, before))
        speaker = int(m.group(1))
        if speaker > 15:
            raise ValueError("speaker tags go from <|speaker:0|> to <|speaker:15|>")
        pos = m.end()
    rest = paragraph[pos:].strip()
    if rest:
        turns.append((speaker, rest))
    return turns, speaker


def segment(text: str, max_chars: int = MAX_SEGMENT_CHARS) -> list[Segment]:
    """One speaker per segment, whole sentences, at most ``max_chars`` of spoken text."""
    if not 50 <= max_chars <= MAX_SEGMENT_CHARS:
        raise ValueError(f"max_chars must be 50 to {MAX_SEGMENT_CHARS}")
    paragraphs = [p for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if p.strip()]
    raw: list[tuple[int, str, bool]] = []
    speaker = 0
    for para in paragraphs:
        turns, speaker = _turns(" ".join(para.split()), speaker)
        for t_i, (spk, turn) in enumerate(turns):
            chunk = ""
            for sent in _sentences(turn):
                if chunk and len(chunk) + 1 + len(sent) > max_chars:
                    raw.append((spk, chunk, False))
                    chunk = sent
                else:
                    chunk = f"{chunk} {sent}" if chunk else sent
            if chunk:
                raw.append((spk, chunk, t_i == len(turns) - 1))
    if not raw:
        raise ValueError("there is no text to speak")
    return [
        Segment(i, f"<|speaker:{spk}|> {t}", spk, para_end)
        for i, (spk, t, para_end) in enumerate(raw)
    ]


def frame_budget(text: str) -> int:
    """A generous cap on frames for ``text`` (stops runaway generation, never truncates speech).

    Typical narration is ~15 characters per second; the cap allows a third of
    that pace, bounded by the position limit.
    """
    spoken = SPEAKER_RE.sub("", text)
    seconds = max(4.0, len(spoken) / 5.0)
    return min(3000, int(seconds / FRAME_S) + 1)
