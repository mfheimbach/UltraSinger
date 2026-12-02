"""Shared helpers: the 10 ms grid, rasterized charts, pitch-class distance, text normalisation."""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from evaluation.usdx import Song

HOP = 0.01

def _grid(songs: list[Song]) -> np.ndarray:
    end = max((n.end for s in songs for n in s.notes), default=0.0) + 1.0
    return np.arange(0.0, end, HOP)


def _rasterize(song: Song, t: np.ndarray):
    voiced = np.zeros(t.size, bool)
    pitched = np.zeros(t.size, bool)
    golden = np.zeros(t.size, bool)
    pitch = np.full(t.size, np.nan)
    for n in song.notes:
        a, b = np.searchsorted(t, [n.start, n.end])
        voiced[a:b] = True
        if n.pitched:
            pitched[a:b] = True
            pitch[a:b] = n.pitch
        if n.golden:
            golden[a:b] = True
    return voiced, pitched, golden, pitch


def _chroma_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % 12
    return np.minimum(d, 12 - d)


def _f1(a: float, b: float) -> float:
    return 2 * a * b / (a + b) if a == a and b == b and a + b > 0 else float("nan")


def _safe(num, den):
    return float(num) / float(den) if den else float("nan")


def _norm_words(words: list[str]) -> str:
    out = []
    for w in words:
        w = unicodedata.normalize("NFC", w.lower())
        w = re.sub(r"[’‘´`]", "'", w)  # typographic apostrophes (common in charts) = ASCII
        w = re.sub(r"[^\w']", "", w).strip("'")
        if w:
            out.append(w)
    return " ".join(out)


# Charts in these languages are usually romanized while ASR writes native script,
# so word error rates would be meaningless.
NON_LATIN = ("japan", "chinese", "mandarin", "cantonese", "korean", "russian", "greek", "arab",
             "hebrew", "hindi", "thai", "ukrain")


def use_text(song: Song) -> bool:
    """False for languages whose charts are romanized while transcription writes native script."""
    lang = song.language.lower()
    return not ("roman" in lang or any(x in lang for x in NON_LATIN))


def _syllable(text: str) -> str:
    return _norm_words([text.replace("~", "")])
