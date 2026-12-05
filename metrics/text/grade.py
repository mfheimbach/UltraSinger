"""Grade steps: (pairs, tokens) in, pairs out. The last step must leave category and cost on every pair;
any other column you add (a shift, a note) shows in the workbench."""
import pandas as pd

from . import sounds as _sounds
from .pair import similarity

# what each category means: shown when you hover it in the workbench (any file may have a CATEGORIES)
CATEGORIES = {
    "right": "Same word on both sides (after the parse steps). Costs nothing.",
    "spelling": "Letters at least spelling_at alike (colour / color). Costs 1 - letter similarity.",
    "sounds alike": "Letters less alike, but the IPA at least spelling_at alike (nite / night). Costs 1 - sound similarity.",
    "changed": "Another word where the chart has one. Costs 1, on both sides.",
    "missing": "A chart word with nothing of ours paired to it. Costs 1 on the chart's side only.",
    "extra": "A word of ours with no chart word. Costs `extra` on our side only.",
    "repeats": "The same word, but a run of another length (oh oh oh / oh oh; parse.repeats). Costs per_repeat for each "
               "repeat more or fewer (grade.repeats), plus any spelling cost.",
    "in time": "Text matched and less than 0.1 s off. Costs |shift| / cap.",
    "early": "Text matched, ours starts more than 0.1 s before the chart. Costs |shift| / cap (at most 1).",
    "late": "Text matched, ours starts more than 0.1 s after the chart. Costs |shift| / cap (at most 1).",
    "not matched": "No text match, so no timing to judge (the text metric counts it). Costs nothing here.",
}


def text(pairs, t, spelling_at=0.8, extra=1.0, sounds=False):
    """Text only, no times: right (same text, 0), spelling (letters at least spelling_at alike:
    1 - similarity), changed (1), missing (1), extra (`extra`). sounds: where the sounds are more alike
    than the letters (chart_ipa, ours_ipa; parse.phonemes), that similarity counts instead, and a pair
    alike by sound only is "sounds alike". Pairs of two tokens with one compare them joined."""
    cats, costs = [], []
    if sounds and "chart_ipa" not in pairs:
        raise ValueError("text(sounds=True) needs chart_ipa and ours_ipa: add parse.phonemes to the parse steps")
    ipas = zip(pairs["chart_ipa"], pairs["ours_ipa"]) if sounds else [(None, None)] * len(pairs)
    for c, o, (ci, oi) in zip(pairs["chart_text"], pairs["ours_text"], ipas):
        if not o:
            cats.append("missing"); costs.append(1.0)
        elif not c:
            cats.append("extra"); costs.append(extra)
        else:
            s = similarity(c.replace(" ", ""), o.replace(" ", ""))
            v = _sounds.similarity(ci, oi) if sounds and s < 1 else None
            if v is not None and v > s and v >= spelling_at:
                cats.append("spelling" if s >= spelling_at else "sounds alike"); costs.append(1 - v)
            else:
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


def repeats(pairs, t, per_repeat=0.0):
    """Runs (parse.repeats first; after text): a run paired with the same word is "repeats" if the counts
    differ ("oh oh oh" / "oh"), costing per_repeat for every repeat more or fewer (0: the count does not
    matter). Other pairs keep their category and cost."""
    if "repeat" not in t.columns:
        raise ValueError("grade.repeats needs the repeat column: add parse.repeats to the parse steps")
    rep = dict(zip(t["id"], t["repeat"]))
    cats, costs = list(pairs["category"]), list(pairs["cost"])
    for k, (c, o, cat) in enumerate(zip(pairs["chart"], pairs["ours"], cats)):
        if c and o and cat in ("right", "spelling", "sounds alike"):
            dn = abs(sum(rep[i] for i in c) - sum(rep[i] for i in o))
            if dn:
                cats[k], costs[k] = "repeats", min(1.0, costs[k] + per_repeat * dn)
    return pairs.assign(category=cats, cost=costs)
