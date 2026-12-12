"""Syllables that found no note and sit where the voice is silent ("Unsung syllables without a note").

After "Syllables onto GAME's notes" about 14 % of syllables have no GAME note (placement room, squeezed or
kept). Measured on 30 fresh songs (scripts/word_slots.py, 2026-12-12): more than half of them sit where the
chart sings nothing, against 4 % of the placed ones; many are lyrics the recording does not sing (an
outro, extra repeats). This drops them, or moves their text onto the nearest syllable, when the pitch
track hears too little voice under them.
"""

from __future__ import annotations

import numpy as np

WITHOUT_NOTE = ("room", "squeezed", "kept")


def voiced_share(t: np.ndarray, voiced: np.ndarray, a: float, b: float) -> float:
    """Share of pitch frames in [a, b] that are voiced (0 when no frame falls inside)."""
    i, j = np.searchsorted(t, a), np.searchsorted(t, b, side="right")
    return float(voiced[i:j].mean()) if j > i else 0.0


def remove_unsung(syllables: list, t: np.ndarray, voiced: np.ndarray, min_voiced: float, pad: float,
                  action: str) -> tuple[list, int]:
    """syllables (time-sorted, each with .placement from segment.onto_notes) -> the kept ones and how many
    went. action drop: the syllable and its text go; merge: its text joins the nearest remaining syllable
    in time (before it or after it), the word boundary kept. Placed syllables are never touched."""
    import copy
    out = [copy.copy(s) for s in syllables]
    gone = [getattr(s, "placement", None) in WITHOUT_NOTE and voiced_share(t, voiced, s.start - pad, s.end + pad) < min_voiced
            for s in out]
    keep = [i for i, g in enumerate(gone) if not g]
    if not keep:                       # never empty the song
        return out, 0
    if action == "merge":
        for i, g in enumerate(gone):
            if not g:
                continue
            before = max((k for k in keep if k < i), default=None)
            after = min((k for k in keep if k > i), default=None)
            near = before if after is None or (before is not None and out[i].start - out[before].end
                                                <= out[after].start - out[i].end) else after
            s, n = out[i], out[near]
            if near < i:
                n.word = f"{n.word.rstrip()} {s.word.lstrip()}" if getattr(n, "is_word_end", True) else n.word + s.word.lstrip()
                n.is_word_end = getattr(s, "is_word_end", True)
            else:
                n.word = f"{s.word.rstrip()} {n.word.lstrip()}" if getattr(s, "is_word_end", True) else s.word.rstrip() + n.word
    elif action != "drop":
        raise ValueError(f"syllables.drop_unsung: action {action!r} (drop | merge)")
    else:
        for i, g in enumerate(gone):   # a dropped word end: the syllable before it ends the word
            if g and getattr(out[i], "is_word_end", False):
                prev = max((k for k in keep if k < i), default=None)
                if prev is not None and not getattr(out[prev], "is_word_end", True):
                    out[prev].is_word_end = True
    return [out[k] for k in keep], sum(gone)
