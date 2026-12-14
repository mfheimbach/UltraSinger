"""Gaps between notes ("Gaps between notes").

Measured 2026-12-14 (scripts/word_slots.py --detail, 3 songs): 81-89 % of our consecutive notes touch
(gap under 50 ms, median 0), while the hand-made charts leave a gap between nearly every pair (0 % touch,
76-86 % between 50 and 300 ms, median 55-165 ms). This ends each note early enough to leave a gap before
the next one; starts stay where they are.
"""

from __future__ import annotations

import copy


def open_gaps(notes: list, gap: float, min_len: float) -> tuple[list, int]:
    """notes (time-sorted, .start/.end in s) -> copies where each note ends at least `gap` before the next
    starts, but never shorter than `min_len` (nor longer than it was). Returns (notes, how many ends moved)."""
    out = [copy.copy(n) for n in notes]
    moved = 0
    for a, b in zip(out, out[1:]):
        if b.start - a.end < gap:
            end = max(a.start + min_len, b.start - gap)
            if end < a.end:
                a.end = end
                moved += 1
    return out, moved
