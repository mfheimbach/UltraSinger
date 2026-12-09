"""Style and placement: what a note score does not see. Adapted from the chart benchmark of MrDix's
UltraSinger fork (tools/chart_benchmark.py, MIT, github.com/MrDix/UltraSinger).

  octave_agree          where the pitch class agrees (within 1 semitone): the share in the octave most of
                        them share with the chart (the score ignores octaves, the games draw them)
  lyrics_agreement      share of the chart's sung time (notes with text) on which ours sings the same word
  lyrics_agree_both     the same, only where both have a note
  repeat_consistency_*  how alike repeated lines (3+ words, same text) are charted, 0..1, ours and the chart's
  notes_per_word_*      notes per word, ours and the chart's
  two_word_notes_*      share of notes that carry more than one word ("up that" on one note), ours and the chart's
  median_line_s_*       median line length (first note start to last note end)
  line_start_250 / _500 chart line starts with one of ours within 0.25 / 0.5 s; line_start_precision_500 the
                        other way
  golden_f1             time F1 of golden notes ("*", "G") between ours and the chart (1 when neither has
                        any: golden notes where the chart has none cost); golden_share_ours / _chart: the share
                        of notes that are golden
"""

from __future__ import annotations

import unicodedata

import numpy as np

from evaluation.metrics.common import _f1, _grid, _rasterize, use_text
from evaluation.metrics.registry import family
from evaluation.usdx import Song


def _norm(text: str) -> str:
    """Word key without case, accents, apostrophes and punctuation ("Don't" -> "dont")."""
    s = unicodedata.normalize("NFKD", text)
    return "".join(c for c in s if c.isalnum() and not unicodedata.combining(c)).casefold()


def _lines(song: Song) -> list[list[int]]:
    out: list[list[int]] = []
    for i, n in enumerate(song.notes):
        if n.line_start or not out:
            out.append([])
        out[-1].append(i)
    return out


def _words(song: Song) -> list[tuple[str, list[int]]]:
    """(normalized word, its notes) as the games join syllables: a space or a line start begins a word,
    "~" holds continue it."""
    out: list[tuple[str, list[int]]] = []
    cur, notes, closed = "", [], True
    for i, n in enumerate(song.notes):
        t = n.text
        hold = t.strip().startswith("~")
        new = n.line_start or ((t.startswith(" ") or closed) and not hold)
        if new and notes:
            out.append((cur, notes))
            cur, notes = "", []
        cur += _norm(t.replace("~", ""))
        notes.append(i)
        closed = t.endswith(" ")
    if notes:
        out.append((cur, notes))
    return [(w, ns) for w, ns in out if w]


def _line_words(words: list[tuple[str, list[int]]], line: list[int]) -> tuple[str, ...]:
    keep = set(line)
    return tuple(w for w, ns in words if ns[0] in keep)


def _pair_starts(a: list[float], b: list[float], tol: float) -> list[tuple[int, int]]:
    """Order-keeping pairs of starts within tol (the most pairs; DP)."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = max(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1] + (abs(a[i - 1] - b[j - 1]) <= tol))
    out, i, j = [], n, m
    while i and j:
        if abs(a[i - 1] - b[j - 1]) <= tol and D[i, j] == D[i - 1, j - 1] + 1:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif D[i - 1, j] >= D[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _line_similarity(sa: Song, a: list[int], sb: Song, b: list[int], tol: float = 0.1, anchors: int = 3) -> float:
    """0..1: one line laid onto the other at the best shift pairing one of the first `anchors` starts; a
    pair scores a third for pairing, a third for a length within tol, a third for the same pitch class
    (after the transposition most pairs share) or both unpitched; over the longer line's note count."""
    na, nb = [sa.notes[i] for i in a], [sb.notes[i] for i in b]
    best = 0.0
    for x in na[:anchors]:
        for y in nb[:anchors]:
            shift = x.start - y.start
            pairs = [(na[i], nb[j]) for i, j in _pair_starts([n.start for n in na], [n.start + shift for n in nb], tol)]
            steps = [int((p.pitch - q.pitch) % 12) for p, q in pairs if p.pitched and q.pitched]
            tr = max(set(steps), key=lambda k: (steps.count(k), -min(k, 12 - k))) if steps else 0
            score = 0.0
            for p, q in pairs:
                same_len = abs((p.end - p.start) - (q.end - q.start)) <= tol
                same_pitch = (int((p.pitch - q.pitch) % 12) == tr) if p.pitched and q.pitched else p.pitched == q.pitched
                score += (1 + same_len + same_pitch) / 3
            best = max(best, score)
    return best / max(len(na), len(nb))


def _repeat_consistency(song: Song, min_words: int = 3) -> float | None:
    groups: dict[tuple, list[list[int]]] = {}
    words = _words(song)
    for line in _lines(song):
        w = _line_words(words, line)
        if len(w) >= min_words:
            groups.setdefault(w, []).append(line)
    scores = []
    for occ in groups.values():
        if len(occ) >= 2:
            scores.append(float(np.mean([_line_similarity(song, x, song, y) for k, x in enumerate(occ) for y in occ[k + 1:]])))
    return float(np.mean(scores)) if scores else None


def _hits(starts: np.ndarray, others: np.ndarray, tol: float) -> float | None:
    if not len(starts):
        return None
    if not len(others):
        return 0.0
    others = np.sort(others)
    pos = np.searchsorted(others, starts)
    near = np.minimum(np.abs(starts - others[np.clip(pos - 1, 0, len(others) - 1)]),
                      np.abs(others[np.clip(pos, 0, len(others) - 1)] - starts))
    return float(np.mean(near <= tol))


def _octave_agree(gt: Song, pred: Song, t: np.ndarray) -> float | None:
    g = np.full(t.size, np.nan)
    p = np.full(t.size, np.nan)
    for song, arr in ((gt, g), (pred, p)):
        for n in song.notes:
            if n.pitched:
                a, b = np.searchsorted(t, [n.start, n.end])
                arr[a:b] = n.pitch
    both = ~np.isnan(g) & ~np.isnan(p)
    d = p[both] - g[both]
    folded = (d + 6) % 12 - 6
    agree = np.abs(folded) <= 1
    if not agree.any():
        return None
    octaves = np.round((d[agree] - folded[agree]) / 12).astype(int)
    return float(np.bincount(octaves - octaves.min()).max() / agree.sum())


def _word_grid(song: Song, t: np.ndarray, vocab: dict) -> np.ndarray:
    grid = np.full(t.size, -1, dtype=np.int64)
    for w, ns in _words(song):
        wid = vocab.setdefault(w, len(vocab))
        for i in ns:
            a, b = np.searchsorted(t, [song.notes[i].start, song.notes[i].end])
            grid[a:b] = wid
    return grid


@family("style", order=7)
def style(gt: Song, pred: Song) -> dict:
    t = _grid([gt, pred])
    out = {"octave_agree": _octave_agree(gt, pred, t)}
    if use_text(gt):
        vocab: dict = {}
        r, g = _word_grid(gt, t, vocab), _word_grid(pred, t, vocab)
        on, both = r >= 0, (r >= 0) & (g >= 0)
        same = on & (g == r)
        out["lyrics_agreement"] = float(same.sum() / on.sum()) if on.any() else None
        out["lyrics_agree_both"] = float(same.sum() / both.sum()) if both.any() else None
    out["repeat_consistency_ours"] = _repeat_consistency(pred)
    out["repeat_consistency_chart"] = _repeat_consistency(gt)
    for name, song in (("ours", pred), ("chart", gt)):
        lines = _lines(song)
        words = len(_words(song))
        out[f"notes_per_word_{name}"] = len(song.notes) / words if words else None
        out[f"two_word_notes_{name}"] = (sum(len(n.text.split()) > 1 for n in song.notes) / len(song.notes)
                                         if song.notes else None)
        out[f"median_line_s_{name}"] = float(np.median([song.notes[ln[-1]].end - song.notes[ln[0]].start for ln in lines])) \
            if lines else None
    rs = np.array([gt.notes[ln[0]].start for ln in _lines(gt)])
    ps = np.array([pred.notes[ln[0]].start for ln in _lines(pred)])
    out["line_start_250"] = _hits(rs, ps, 0.25)
    out["line_start_500"] = _hits(rs, ps, 0.5)
    out["line_start_precision_500"] = _hits(ps, rs, 0.5)
    gg, pg = _rasterize(gt, t)[2], _rasterize(pred, t)[2]
    both = float((gg & pg).sum())
    out["golden_f1"] = 1.0 if not (gg.any() or pg.any()) else _f1(both / pg.sum(), both / gg.sum()) if both else 0.0
    for name, song in (("ours", pred), ("chart", gt)):
        out[f"golden_share_{name}"] = sum(n.golden for n in song.notes) / len(song.notes) if song.notes else None
    return {k: v for k, v in out.items() if v is not None}
