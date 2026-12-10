"""Timing onto the song's beat grid. Hand-made charts start their notes on the grid (half and quarter beats);
ours scatter around it (scripts/beat_grid.py: median 29 ms from the sixteenth grid for the charts, 44 ms
for ours). The grid's subdivision is read per song from our own starts (the one they concentrate on most),
and so is its phase (the tracker's beats lead or lag the singing; overall timing stays calibrate's job);
a song whose starts show no grid (rubato, a lost beat) is left as it is.
"""

from __future__ import annotations

import numpy as np


def grid_position(starts: np.ndarray, beats: np.ndarray, div: int) -> np.ndarray:
    """Each start in grid steps (div per beat) from the first beat, following the beats' own spacing."""
    i = np.clip(np.searchsorted(beats, starts) - 1, 0, len(beats) - 2)
    period = beats[i + 1] - beats[i]
    return i * div + (starts - beats[i]) / period * div


def concentration(starts: np.ndarray, beats: np.ndarray, div: int) -> float:
    """0 (spread evenly) .. 1 (all on the grid): the mean resultant length of the starts' grid phases."""
    if len(starts) == 0 or len(beats) < 2:
        return 0.0
    return float(abs(np.mean(np.exp(2j * np.pi * grid_position(starts, beats, div)))))


def choose_div(starts: np.ndarray, beats: np.ndarray, divs: list[int]) -> tuple[int, float]:
    """The subdivision our starts sit on most (ties: the coarser), and its concentration."""
    best = max(((concentration(starts, beats, d), -d) for d in divs))
    return -best[1], best[0]


def snap(items: list, beats: list[float], divs: list[int], max_shift: float, min_r: float, min_len: float,
         touch: float = 0.02) -> tuple[int, int, float]:
    """Starts of items (anything with .start/.end, in order) moved to the nearest grid point when it is at most
    max_shift grid steps away (0.5: always the nearest); never past the item's end - min_len nor before the
    previous item's start. A previous item that touched it (gap <= touch s) keeps touching: its end follows.
    Returns (moved, div, R);
    nothing moves when the concentration is below min_r."""
    b = np.asarray(beats, dtype=float)
    if len(items) < 2 or len(b) < 2:
        return 0, 0, 0.0
    starts = np.array([x.start for x in items], dtype=float)
    inside = (starts >= b[0]) & (starts <= b[-1])
    div, r = choose_div(starts[inside], b, divs)
    if r < min_r:
        return 0, div, r
    pos = grid_position(starts, b, div)
    z = np.mean(np.exp(2j * np.pi * pos[inside]))
    offset = float(np.angle(z) / (2 * np.pi))       # where on the grid our starts sit (the tracker's beats lead or
    target_pos = np.round(pos - offset) + offset     # lag the singing): the grid shifted there, no overall shift
    beat_i = np.clip((target_pos // div).astype(int), 0, len(b) - 2)
    frac = (target_pos - beat_i * div) / div
    target = b[beat_i] + frac * (b[beat_i + 1] - b[beat_i])
    moved = 0
    for k, x in enumerate(items):
        if not inside[k] or abs(pos[k] - target_pos[k]) > max_shift:
            continue
        t = min(float(target[k]), x.end - min_len)
        if k > 0:
            t = max(t, items[k - 1].start + min_len)
        if abs(t - x.start) < 1e-9:
            continue
        if k > 0:
            prev = items[k - 1]
            if prev.end > t or x.start - prev.end <= touch:     # touching notes stay touching: the boundary
                prev.end = max(t, prev.start + min_len)          # moves, no gap opens (sung time is kept)
        x.start = t
        moved += 1
    return moved, div, r
