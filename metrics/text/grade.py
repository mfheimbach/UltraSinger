"""Grade steps: (pairs, tokens) in, pairs out. The last step must leave category and cost on every pair;
any other column you add (a shift, a note) shows in the workbench."""
import pandas as pd

from .pair import similarity


def text(pairs, t, spelling_at=0.8, extra=1.0):
    """Text only, no times: right (same text, 0), spelling (at least spelling_at alike: 1 - similarity),
    changed (1), missing (1), extra (`extra`). Pairs of two tokens with one compare them joined."""
    cats, costs = [], []
    for c, o in zip(pairs["chart_text"], pairs["ours_text"]):
        if not o:
            cats.append("missing"); costs.append(1.0)
        elif not c:
            cats.append("extra"); costs.append(extra)
        else:
            s = similarity(c.replace(" ", ""), o.replace(" ", ""))
            cats.append("right" if s == 1 else "spelling" if s >= spelling_at else "changed")
            costs.append(0.0 if s == 1 else 1 - s if s >= spelling_at else 1.0)
    return pairs.assign(category=cats, cost=costs)


def shift(pairs, t):
    """The time shift of every pair with both sides: ours - chart start, in seconds (None otherwise)."""
    return pairs.assign(shift=[round(b - a, 3) if pd.notna(a) and pd.notna(b) else None
                               for a, b in zip(pairs["chart_t0"], pairs["ours_t0"])])


def timing(pairs, t, cap=1.0, only=("right", "spelling")):
    """Timing of the words whose text matched (category in `only`): cost |shift| / cap, at most 1; every
    other pair costs nothing here (its text error belongs to the text metric). Needs shift."""
    cats, costs = [], []
    for cat, s in zip(pairs["category"], pairs["shift"]):
        if cat in only and pd.notna(s):
            c = min(abs(s) / cap, 1.0)
            cats.append("in time" if c < 0.1 else "early" if s < 0 else "late"); costs.append(c)
        else:
            cats.append("not matched"); costs.append(0.0)
    return pairs.assign(text_category=pairs["category"], category=cats, cost=costs)
