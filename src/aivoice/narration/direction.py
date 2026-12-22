"""Drama 3 direction controls, as documented in its technical report (Appendix C, Table 10).

* point tag ``[sighs]``, ``[laughs]``, ``[pause]``, ``[clears throat]`` ... at a word
  position: a vocal event or pause there
* scoped tag ``<whisper>...</whisper>``, ``<slow>``, ``<emphasis>``: delivery of the
  enclosed words only
* style prefix ``[with bright eager excitement] We won!``: delivery of the whole line

The wording is free natural language; the examples are not a closed list. A
control is a short span in square or angle brackets, without nested brackets
or line breaks; text in round parentheses is spoken.

Not available with the llama.cpp runtime: relative notes such as
``[happier versus previous]`` (they need earlier takes in context,
``previous_takes``, which only the SGLang-Omni server accepts).

In narration projects a segment's ``direction`` is applied as a style prefix,
so it is unambiguous (a leading ``[sighs]`` in the text stays a point tag).
"""

from __future__ import annotations

import re

MAX_CONTROL = 80
_SPEAKER = re.compile(r"<\|speaker:\d{1,2}\|>")
_POINT = re.compile(r"\[([^\[\]\n]*)\]")
_SCOPED = re.compile(r"<(/?)([A-Za-z][A-Za-z -]{0,40})>")
_RELATIVE = re.compile(r"\b(versus|vs\.?|than) (the )?previous\b", re.IGNORECASE)
EXAMPLES = {
    "point": ["[sighs]", "[laughs]", "[pause]", "[gasps]", "[clears throat]", "[hesitates]"],
    "scoped": ["<whisper>...</whisper>", "<slow>...</slow>", "<emphasis>...</emphasis>"],
    "style": ["[with bright eager excitement]", "[icy calm, as if you already accepted it]"],
}


class DirectionError(ValueError):
    pass


def check(text: str) -> list[str]:
    """Raise on malformed controls; return warnings for ones this runtime cannot honour."""
    warnings: list[str] = []
    body = _SPEAKER.sub(" ", text)
    if body.count("[") != body.count("]"):
        raise DirectionError("unbalanced square brackets")
    if re.search(r"\[[^\]]*\[", body):
        raise DirectionError("controls cannot be nested")
    for m in _POINT.finditer(body):
        inner = m.group(1).strip()
        if not inner:
            raise DirectionError("empty [] control")
        if len(inner) > MAX_CONTROL:
            raise DirectionError(
                f"control too long (max {MAX_CONTROL} characters): [{inner[:30]}...]"
            )
        if _RELATIVE.search(inner):
            warnings.append(
                f"[{inner}] is a relative note; it needs earlier takes in context, which the "
                "llama.cpp runtime does not support - regenerate with a plain direction instead"
            )
    stack: list[str] = []
    for m in _SCOPED.finditer(body):
        closing, name = m.group(1) == "/", m.group(2).strip().lower()
        if not closing:
            if stack:
                raise DirectionError("scoped tags cannot be nested")
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                raise DirectionError(f"</{name}> does not close an open <{name}>")
            stack.pop()
    if stack:
        raise DirectionError(f"<{stack[-1]}> is not closed")
    return warnings


def check_style(direction: str) -> str:
    d = " ".join(direction.split()).strip().strip("[]").strip()
    if not d:
        return ""
    if any(c in d for c in "[]<>"):
        raise DirectionError("a direction is plain words (no brackets)")
    if len(d) > MAX_CONTROL:
        raise DirectionError(f"direction too long (max {MAX_CONTROL} characters)")
    if _RELATIVE.search(d):
        raise DirectionError(
            "relative notes (e.g. 'happier versus previous') need earlier takes in context, "
            "which the llama.cpp runtime does not support; describe the delivery directly"
        )
    return d


def apply_style(text: str, direction: str | None) -> str:
    """Insert ``[direction]`` as a style prefix after the speaker tag."""
    if not direction:
        return text
    m = _SPEAKER.match(text)
    if m:
        return f"{m.group(0)} [{direction}] {text[m.end() :].lstrip()}"
    return f"[{direction}] {text}"


def spoken(text: str) -> str:
    """The words a listener hears: controls and speaker tags removed (for subtitles)."""
    t = _SPEAKER.sub(" ", text)
    t = _POINT.sub(" ", t)
    t = _SCOPED.sub("", t)
    t = re.sub(r"\s+([,.;:!?…])", r"\1", t)
    return " ".join(t.split())
