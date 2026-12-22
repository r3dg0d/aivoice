"""Local speech recognition: NVIDIA Parakeet TDT 0.6B v3 (int8) through sherpa-onnx, on the CPU.

Chosen by measurement (i9-14900K, 8 threads; 24 LibriSpeech clips and 20 Drama 3 sentences):
Parakeet had 2.2 % word errors on human speech and 0 % on Drama 3 speech at 0.12-0.2 s per
clip. Whisper small.en: 4.2 % / 0.5 % at ~1.2 s. Whisper large-v3-turbo: 2.7 % / 0 % at ~4.5 s
(subset). Moonshine base v2's ONNX export failed on clips of about 10 s and longer.

``sherpa-onnx`` is an optional dependency (``pip install aivoice[asr]``). The model files are
pinned by revision, size and SHA-256 and only downloaded by ``aivoice asr install --yes``.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from aivoice.resumable import fetch
from aivoice.storage import data_dir

NAME = "parakeet-tdt-0.6b-v3-int8"
RATE = 16000
_PARAKEET = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/"
    "47ae16ffe8296c615b38407145d645adf5f9e8c0/"
)
_VAD = "https://huggingface.co/csukuangfj/vad/resolve/fba88cd2e921609e7675c3aaf51e0b9b295da4bc/"
FILES: tuple[tuple[str, str, int, str], ...] = (
    (
        _PARAKEET,
        "encoder.int8.onnx",
        653312901,
        "269c3819b33395c9a85b68afa6378d76cb52ccb2f38cb9e657285c23e0a1ebe8",
    ),
    (
        _PARAKEET,
        "decoder.int8.onnx",
        11845274,
        "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
    ),
    (
        _PARAKEET,
        "joiner.int8.onnx",
        6355277,
        "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
    ),
    (
        _PARAKEET,
        "tokens.txt",
        93939,
        "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    ),
    (
        _VAD,
        "silero_vad.onnx",
        1807522,
        "a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28",
    ),
)
LICENSES = {
    "model": "NVIDIA Parakeet TDT 0.6B v3, CC-BY-4.0",
    "vad": "Silero VAD, MIT",
    "runtime": "sherpa-onnx, Apache-2.0",
}


class ASRError(RuntimeError):
    pass


def model_dir() -> Path:
    return data_dir() / "asr" / NAME


def runtime_available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        return False
    return True


def missing_files() -> list[str]:
    d = model_dir()
    return [
        n for _u, n, size, _s in FILES if not (d / n).is_file() or (d / n).stat().st_size != size
    ]


def status() -> dict[str, Any]:
    missing = missing_files()
    return {
        "model": NAME,
        "installed": not missing,
        "missing": missing,
        "runtime": runtime_available(),
        "ready": not missing and runtime_available(),
        "download_bytes": sum(s for _u, n, s, _h in FILES if n in missing),
        "licenses": LICENSES,
    }


def install(
    on_progress: Callable[[str, int, int | None], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> None:
    for url, name, size, sha in FILES:

        def report(got: int, total: int, name: str = name) -> None:
            if on_progress:
                on_progress(name, got, total)

        fetch(
            url + name,
            model_dir() / name,
            size=size,
            sha256=sha,
            on_progress=report,
            should_cancel=should_cancel,
        )


def uninstall() -> bool:
    d = model_dir()
    if not d.is_dir() or d.is_symlink():
        return False
    shutil.rmtree(d)
    return True


def _require() -> Any:
    if missing_files():
        raise ASRError("the speech recogniser is not installed (aivoice asr install)")
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise ASRError("sherpa-onnx is not installed (pip install 'aivoice[asr]')") from exc
    return sherpa_onnx


class Recognizer:
    """Offline transcription of one utterance at a time."""

    def __init__(self, threads: int = 8) -> None:
        so, d = _require(), model_dir()
        self._r = so.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=threads,
            model_type="nemo_transducer",
        )

    def transcribe(self, audio: np.ndarray, rate: int) -> str:
        s = self._r.create_stream()
        s.accept_waveform(rate, np.asarray(audio, np.float32))  # resamples to 16 kHz itself
        self._r.decode_stream(s)
        return str(s.result.text).strip()


class Endpointer:
    """Splits a 16 kHz stream into utterances (Silero VAD)."""

    window = 512

    def __init__(self, min_silence_s: float = 0.5, max_speech_s: float = 15.0) -> None:
        so = _require()
        c = so.VadModelConfig()
        c.silero_vad.model = str(model_dir() / "silero_vad.onnx")
        c.silero_vad.min_silence_duration = min_silence_s
        c.silero_vad.min_speech_duration = 0.25
        c.silero_vad.max_speech_duration = max_speech_s
        c.sample_rate = RATE
        self.min_silence_s = min_silence_s
        self._v = so.VoiceActivityDetector(c, buffer_size_in_seconds=60)

    def feed(self, block: np.ndarray) -> list[np.ndarray]:
        self._v.accept_waveform(block)
        out = []
        while not self._v.empty():
            out.append(np.array(self._v.front.samples, dtype=np.float32))
            self._v.pop()
        return out

    @property
    def speaking(self) -> bool:
        return bool(self._v.is_speech_detected())


# ---- comparing what was heard with the script ------------------------------------------

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def _number(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10 - 2] + (" " + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + _number(n % 100) if n % 100 else "")
    return _number(n // 1000) + " thousand" + (" " + _number(n % 1000) if n % 1000 else "")


def _spelling(w: str) -> str:
    """Fold British/American spellings, which sound the same."""
    if len(w) > 4:
        w = re.sub(r"our(s|ed|ing|ite|ful|able)?$", r"or\1", w)
        w = re.sub(r"is(e|es|ed|ing|ation)$", r"iz\1", w)
        w = re.sub(r"tre(s)?$", r"ter\1", w)
    return {"grey": "gray", "mr": "mister", "mrs": "missus", "dr": "doctor", "ok": "okay"}.get(w, w)


def words(text: str) -> list[str]:
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"\d{1,6}(?!\d)", lambda m: f" {_number(int(m.group()))} ", t)
    return [_spelling(w) for w in re.sub(r"[^\w' ]", " ", t).split() if w.strip("'")]


@dataclass
class Comparison:
    error_rate: float
    differences: list[dict[str, str]]  # {"script": ..., "heard": ...}

    @property
    def ok(self) -> bool:
        return self.error_rate <= 0.1


def compare(script: str, heard: str) -> Comparison:
    a, b = words(script), words(heard)
    errors, diffs = 0, []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal" and "".join(a[i1:i2]) != "".join(b[j1:j2]):  # "light house" = "lighthouse"
            errors += max(i2 - i1, j2 - j1)
            diffs.append({"script": " ".join(a[i1:i2]), "heard": " ".join(b[j1:j2])})
    return Comparison(errors / max(1, len(a)), diffs)
