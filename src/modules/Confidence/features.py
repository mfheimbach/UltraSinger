"""What a finished chart and the vocal's pitch track say about the chart's quality, without a reference.

The idea follows MrDix's chart confidence (MIT, github.com/MrDix/UltraSinger, #230); the features are our
own, from what every run has: the chart (notes and lines) and the pitch track (its voiced frames, MIDI).
Song features describe the whole chart, line features one line (plus the song's, prefixed sc_).
"""

from __future__ import annotations

import numpy as np

HOP = 0.01
SONG_FEATURES = (
    "n_notes", "n_lines", "notes_per_s", "mean_note_s", "short_share", "step_mean", "big_step_share",
    "line_s_median", "notes_per_line_median", "unpitched_share",
    "voiced_in_notes", "voiced_out", "dev_mean", "within_one", "within_half", "notes_tracked", "sung_spread",
    "octave_jump_share", "duration_s",
)
LINE_OWN = (
    "n_notes", "notes_per_s", "mean_note_s", "short_share", "step_mean", "unpitched_share",
    "voiced_in_notes", "voiced_out", "dev_mean", "within_one", "within_half", "notes_tracked", "sung_spread",
    "line_s", "gap_before", "gap_after", "position",
)
LINE_FEATURES = LINE_OWN + tuple("sc_" + f for f in SONG_FEATURES)


def _fold(d):
    return (np.asarray(d, float) + 6.0) % 12.0 - 6.0


def lines_of(notes) -> list[list[int]]:
    out: list[list[int]] = []
    for i, n in enumerate(notes):
        if getattr(n, "line_start", False) or not out:
            out.append([])
        out[-1].append(i)
    return out


def _stats(notes, idx, t, m, voiced, lo: float, hi: float) -> dict:
    """The note and pitch-track numbers of the notes idx, in the window lo..hi seconds."""
    ns = [notes[i] for i in idx]
    pitched = [n for n in ns if n.pitched]
    span = max(hi - lo, 1e-3)
    lens = np.array([n.end - n.start for n in ns]) if ns else np.zeros(0)
    pp = np.array([n.pitch for n in pitched], float)
    steps = np.abs(np.diff(pp)) if len(pp) > 1 else np.zeros(0)
    win = (t >= lo) & (t < hi)
    inside = np.zeros(t.size, bool)
    target = np.full(t.size, np.nan)
    for n in pitched:
        a, b = np.searchsorted(t, [n.start, n.end])
        inside[a:b] = True
        target[a:b] = n.pitch
    note_frames = inside & win
    sung = note_frames & voiced
    d = np.abs(_fold(m[sung] - target[sung])) if sung.any() else np.zeros(0)
    tracked, spread = [], []
    for n in pitched:
        a, b = np.searchsorted(t, [n.start, n.end])
        v = voiced[a:b]
        if v.sum() >= 2:
            x = m[a:b][v]
            tracked.append(abs(_fold(np.median(x) - n.pitch)) <= 1)
            spread.append(float(np.std(x)))
        else:
            tracked.append(False)
    out_frames = win & ~inside
    return {
        "n_notes": len(ns),
        "notes_per_s": len(ns) / span,
        "mean_note_s": float(lens.mean()) if len(lens) else 0.0,
        "short_share": float(np.mean(lens < 0.15)) if len(lens) else 0.0,
        "step_mean": float(steps.mean()) if len(steps) else 0.0,
        "big_step_share": float(np.mean(steps > 7)) if len(steps) else 0.0,
        "unpitched_share": 1.0 - len(pitched) / max(len(ns), 1),
        "voiced_in_notes": float(voiced[note_frames].mean()) if note_frames.any() else 0.0,
        "voiced_out": float(voiced[out_frames].mean()) if out_frames.any() else 0.0,
        "dev_mean": float(d.mean()) if len(d) else 6.0,
        "within_one": float(np.mean(d <= 1)) if len(d) else 0.0,
        "within_half": float(np.mean(d <= 0.5)) if len(d) else 0.0,
        "notes_tracked": float(np.mean(tracked)) if tracked else 0.0,
        "sung_spread": float(np.mean(spread)) if spread else 0.0,
        "octave_jump_share": float(np.mean(steps >= 12)) if len(steps) else 0.0,
    }


def chart_features(notes, t, m) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """(song features, line features (lines x LINE_FEATURES), the lines' note indices). notes: the
    chart's notes in order (start, end, pitch, pitched, line_start); t, m: the pitch track's times and
    MIDI pitches (NaN: not voiced)."""
    t, m = np.asarray(t, float), np.asarray(m, float)
    voiced = ~np.isnan(m)
    lines = lines_of(notes)
    if not notes:
        return np.zeros(len(SONG_FEATURES)), np.zeros((0, len(LINE_FEATURES))), lines
    lo, hi = notes[0].start, notes[-1].end
    s = _stats(notes, range(len(notes)), t, m, voiced, lo, hi)
    line_s = [notes[ln[-1]].end - notes[ln[0]].start for ln in lines]
    s.update(n_lines=len(lines), line_s_median=float(np.median(line_s)),
             notes_per_line_median=float(np.median([len(ln) for ln in lines])), duration_s=hi - lo)
    song = np.array([s[k] for k in SONG_FEATURES], float)
    rows = []
    for k, ln in enumerate(lines):
        a, b = notes[ln[0]].start, notes[ln[-1]].end
        prev_end = notes[lines[k - 1][-1]].end if k else a - 2.0
        next_start = notes[lines[k + 1][0]].start if k + 1 < len(lines) else b + 2.0
        w0, w1 = max(a - 0.15, (prev_end + a) / 2), min(b + 0.15, (b + next_start) / 2)
        r = _stats(notes, ln, t, m, voiced, w0, w1)
        r.update(line_s=b - a, gap_before=min(a - prev_end, 5.0), gap_after=min(next_start - b, 5.0),
                 position=(a - lo) / max(hi - lo, 1e-3))
        rows.append([r[f] for f in LINE_OWN] + list(song))
    return song, np.array(rows, float).reshape(len(rows), len(LINE_FEATURES)), lines


def line_f1(chart, ref, window: tuple[float, float]) -> float:
    """F1 of a line against the reference in its window, 10 ms grid, pitch within one semitone (octaves
    folded); NaN when neither has a pitched note there."""
    lo, hi = window
    t = np.arange(lo, hi, HOP)
    g = np.full(t.size, np.nan)
    r = np.full(t.size, np.nan)
    for notes, arr in ((chart, g), (ref, r)):
        for n in notes:
            if n.pitched and n.end > lo and n.start < hi:
                a, b = np.searchsorted(t, [n.start, n.end])
                arr[a:b] = n.pitch
    gp, rp = ~np.isnan(g), ~np.isnan(r)
    if not gp.any() and not rp.any():
        return float("nan")
    hit = gp & rp
    agree = np.zeros(t.size, bool)
    agree[hit] = np.abs(_fold(g[hit] - r[hit])) <= 1
    rec = agree.sum() / rp.sum() if rp.any() else 0.0
    prec = agree.sum() / gp.sum() if gp.any() else 0.0
    return float(2 * rec * prec / (rec + prec)) if rec + prec else 0.0


def line_windows(notes, lines) -> list[tuple[float, float]]:
    out = []
    for k, ln in enumerate(lines):
        a, b = notes[ln[0]].start, notes[ln[-1]].end
        prev_end = notes[lines[k - 1][-1]].end if k else a - 2.0
        next_start = notes[lines[k + 1][0]].start if k + 1 < len(lines) else b + 2.0
        out.append((max(a - 0.15, (prev_end + a) / 2), min(b + 0.15, (b + next_start) / 2)))
    return out
