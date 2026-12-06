"""note_score, a soft note F1: the guard of tuning (and the objective until 2026-12-06).

Notes are paired one-to-one (starts within pair_window, the pairing maximises total similarity); a pair's
similarity is 1 - weighted mean of its aspect costs: start and end errors linear up to their caps,
pitch-class distance linear up to pitch_cap (octaves free; unpitched notes must meet unpitched), syllable
text by edit similarity. Unpaired notes score 0. It is 1 only for the chart itself; longer, shorter,
shifted, split, merged, extra or missing notes all cost, and there is no tolerance edge to optimise
towards. pytest/test_metrics.py proves every degradation lowers it.
"""

from __future__ import annotations

import numpy as np

from evaluation.metrics.common import _chroma_dist, _syllable, use_text
from evaluation.metrics.registry import family
from evaluation.usdx import Song

DEFAULT_WEIGHTS = {"start": 1.0, "end": 1.0, "pitch": 1.0, "text": 1.0}


def note_pairing(gt: Song, pred: Song, pair_window: float = 1.0, start_cap: float = 1.0, end_cap: float = 1.0,
                 pitch_cap: float = 6.0, weights: dict | None = None, weighting: str = "notes") -> dict | None:
    """The pairing behind note_score: chart notes x our notes. Pair similarity = 1 - weighted mean of
    the aspect costs (start, end, pitch, text; each min(error / cap, 1)); pairs are one-to-one and
    maximise total similarity (starts within pair_window). Unpitched notes (freestyle, rap) meet
    unpitched at no pitch cost and pitched at full cost; text is skipped for languages whose charts are
    romanized. weighting: what a note counts: "notes" (each note 1) or "duration" (its length in seconds,
    closer to the game's per-beat score); a pair counts its two notes' weights. Returns the paired indices
    (rows: chart, cols: ours), the n x m aspect costs, aspect weights, note weights (wg, wp), similarities
    and signed errors; None when either chart has no notes."""
    import Levenshtein
    from scipy.optimize import linear_sum_assignment
    g, p = gt.notes, pred.notes
    n, m = len(g), len(p)
    if n == 0 or m == 0:
        return None
    gs, ge = np.array([x.start for x in g]), np.array([x.end for x in g])
    ps, pe = np.array([x.start for x in p]), np.array([x.end for x in p])
    ds, de = ps[None, :] - gs[:, None], pe[None, :] - ge[:, None]
    gpitch, ppitch = np.array([x.pitch for x in g]), np.array([x.pitch for x in p])
    dp = _chroma_dist(gpitch[:, None], ppitch[None, :]).astype(float)
    pitched = np.array([x.pitched for x in g])
    p_pitched = np.array([x.pitched for x in p])
    both = pitched[:, None] & p_pitched[None, :]
    text_on = use_text(gt)
    weights = weights or DEFAULT_WEIGHTS
    near = np.abs(ds) < pair_window
    text_cost = np.zeros((n, m))
    if text_on:
        gt_syl, pr_syl = [_syllable(x.text) for x in g], [_syllable(x.text) for x in p]
        for i, j in zip(*np.nonzero(near)):
            a, b = gt_syl[i], pr_syl[j]
            text_cost[i, j] = 0.0 if a == b else 1.0 - Levenshtein.ratio(a, b)
    cost = {"start": np.minimum(np.abs(ds) / start_cap, 1.0),
            "end": np.minimum(np.abs(de) / end_cap, 1.0),
            # pitched vs pitched: pitch-class distance; unpitched (freestyle, rap) must meet unpitched
            "pitch": np.where(both, np.minimum(dp / pitch_cap, 1.0),
                              np.where(pitched[:, None] == p_pitched[None, :], 0.0, 1.0)),
            "text": text_cost}
    w = {k: float(v) for k, v in weights.items() if k != "text" or text_on}
    sim = 1.0 - sum(w[k] * cost[k] for k in w) / sum(w.values())
    sim = np.where(near, sim, 0.0)
    if weighting == "notes":
        wg, wp = np.ones(n), np.ones(m)
    elif weighting == "duration":
        wg, wp = np.maximum(ge - gs, 1e-3), np.maximum(pe - ps, 1e-3)
    else:
        raise ValueError(f"note_score.weighting: notes | duration, not {weighting!r}")
    pair_w = wg[:, None] + wp[None, :]
    rows, cols = linear_sum_assignment(-(sim * pair_w))
    keep = sim[rows, cols] > 0
    return {"n": n, "m": m, "rows": rows[keep], "cols": cols[keep], "cost": cost, "weights": w, "sim": sim,
            "wg": wg, "wp": wp, "pair_w": pair_w, "total_w": float(wg.sum() + wp.sum()),
            "ds": ds, "de": de, "dp": dp, "both": both, "pitched": pitched, "p_pitched": p_pitched,
            "use_text": text_on, "text_cost": text_cost}


def note_score(gt: Song, pred: Song, **params) -> dict:
    """Soft note F1 over note_pairing: score = sum over pairs of similarity x the pair's two note weights /
    all note weights (weighting notes: 2 x total pair similarity / (chart notes + our notes)).
    Also per aspect the same score with only that aspect, signed mean errors of the pairs (biases),
    missing / extra counts and pitched-unpitched pairs."""
    pr = note_pairing(gt, pred, **params)
    if pr is None:
        return {"note_score": 0.0} if gt.notes or pred.notes else {}
    n, m, rows, cols, cost, w, sim = pr["n"], pr["m"], pr["rows"], pr["cols"], pr["cost"], pr["weights"], pr["sim"]
    ds, de, dp, both, pitched, p_pitched = pr["ds"], pr["de"], pr["dp"], pr["both"], pr["pitched"], pr["p_pitched"]
    use_text, text_cost = pr["use_text"], pr["text_cost"]
    k = len(rows)
    pw, total = pr["pair_w"][rows, cols], pr["total_w"]
    out = {"note_score": float((sim[rows, cols] * pw).sum() / total),
           "note_pairs": k, "note_missing": n - k, "note_extra": m - k}
    for a in w:
        out[f"note_score_{a}"] = float(((1.0 - cost[a][rows, cols]) * pw).sum() / total)
    if k:
        out["start_bias_ms"] = float(ds[rows, cols].mean() * 1000)
        out["end_bias_ms"] = float(de[rows, cols].mean() * 1000)
        out["duration_bias_ms"] = float((de - ds)[rows, cols].mean() * 1000)
        out["start_mae_ms"] = float(np.abs(ds[rows, cols]).mean() * 1000)
        out["end_mae_ms"] = float(np.abs(de[rows, cols]).mean() * 1000)
        pr = both[rows, cols]
        if pr.any():
            out["pitch_err_semitones"] = float(dp[rows, cols][pr].mean())
        out["kind_mismatch"] = int((pitched[rows] != p_pitched[cols]).sum())   # pitched paired with unpitched
        if use_text:
            out["syllable_text_sim"] = float(1.0 - text_cost[rows, cols].mean())
    return out


@family("note_score", order=7, pair_window=1.0, start_cap=1.0, end_cap=1.0, pitch_cap=6.0,
        weights=dict(DEFAULT_WEIGHTS), weighting="notes")
def score(gt: Song, pred: Song, **p) -> dict:
    return note_score(gt, pred, **p)
