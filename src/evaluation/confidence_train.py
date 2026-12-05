"""Training the chart confidence estimator (`us train chart-confidence`; modules.Confidence).

From the stored runs of train songs (never holdout or test): every chart made for a song whose pitch track
is stored (--steps) is one example. The song target is its note score against the hand-made chart, a
line's target its F1 against the chart in the line's window (10 ms grid, pitch within one semitone).
Cross validation by song (five folds) tells how good the estimate is and sets the thresholds (red: the
worst fifth of the cross-validated predictions, yellow: the next fifth); then the trees are fitted on
everything. Idea after MrDix's chart confidence (MIT).
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np

from modules.Confidence import features as cf
from modules.Confidence import trees as ct

log = logging.getLogger("ultrasinger.confidence_train")
DEFAULT_MODEL = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "models", "chart_confidence.npz")
BAD_LINE = 0.5


def _track(view: dict):
    t = np.asarray(view["t"], float)
    m = np.array([np.nan if x is None else x for x in view["m"]], float)
    return t, m


def examples(plan: dict):
    """(song, song features, note score, line features, line F1s) per stored chart of a train song."""
    from evaluation import usdx
    from evaluation.metrics.note_score import note_score
    from evaluation.review import _parse
    from evaluation.songs import songs as select
    from evaluation.steps_report import _table
    from evaluation.store import read_views, views_path
    root = plan["evaluation"]["results"]
    train = {s.name: s for s in select(plan, {"split": "train"})}
    charts = _table(root, "charts", ["song", "gt_sha", "key", "chart", "created"])
    out = []
    for name, sha, key, chart in zip(charts.song, charts.gt_sha, charts.key, charts.chart):
        s = train.get(name)
        if s is None or sha != s.gt_sha() or not chart or not os.path.isfile(views_path(root, name, sha, key)):
            continue
        view = next((v for v in read_views(root, name, sha, key) or [] if v["artifact"] == "pitch"), None)
        if view is None:
            continue
        gt, pred = usdx.read(s.txt), _parse(chart)
        t, m = _track(view["data"])
        song, lines, idx = cf.chart_features(pred.notes, t, m)
        f1 = np.array([cf.line_f1(pred.notes, gt.notes, w) for w in cf.line_windows(pred.notes, idx)])
        score = note_score(gt, pred).get("note_score")
        if score is not None:
            out.append((name, song, float(score), lines, f1))
    return out


def _fit(x, y, names, trees: int, seed: int) -> ct.Trees:
    from sklearn.ensemble import HistGradientBoostingRegressor
    reg = HistGradientBoostingRegressor(max_iter=trees, learning_rate=0.06, max_depth=5, l2_regularization=1.0,
                                        min_samples_leaf=10, random_state=seed)
    reg.fit(x, y)
    return ct.from_sklearn([reg], names, x)


def _auc(score, positive) -> float:
    """Probability that a positive ranks above a negative (Mann-Whitney)."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = positive.sum()
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(score) - n1)))


def train(plan: dict, out: str = DEFAULT_MODEL, trees: int = 200, seed: int = 0, min_songs: int = 30, folds: int = 5) -> dict:
    ex = examples(plan)
    songs = sorted({e[0] for e in ex})
    if len(songs) < min_songs:
        raise SystemExit(f"chart confidence: {len(songs)} train songs with a stored chart and pitch track, {min_songs} "
                         "needed: measure more train songs with --steps")
    order = songs[:]
    random.Random(seed).shuffle(order)
    fold_of = {s: k % folds for k, s in enumerate(order)}
    xs = np.array([e[1] for e in ex])
    ys = np.array([e[2] for e in ex])
    fs = np.array([fold_of[e[0]] for e in ex])
    lx = np.vstack([e[3] for e in ex])
    ly = np.concatenate([e[4] for e in ex])
    lf = np.concatenate([[fold_of[e[0]]] * len(e[4]) for e in ex])
    keep = ~np.isnan(ly)
    lx, ly, lf = lx[keep], ly[keep], lf[keep]
    ps, pl = np.zeros(len(ys)), np.zeros(len(ly))
    for k in range(folds):
        a, b = fs != k, fs == k
        if b.any() and a.any():
            ps[b] = _fit(xs[a], ys[a], cf.SONG_FEATURES, trees, seed).predict(xs[b])[:, 0]
        a, b = lf != k, lf == k
        if b.any() and a.any():
            pl[b] = _fit(lx[a], ly[a], cf.LINE_FEATURES, trees, seed).predict(lx[b])[:, 0]
    red, yellow = float(np.quantile(ps, 0.2)), float(np.quantile(ps, 0.4))
    worst = ys <= np.quantile(ys, 0.2)
    bad = ly < BAD_LINE
    doubtful = pl < BAD_LINE
    cv = {"charts": len(ys), "songs": len(songs), "lines": int(len(ly)),
          "song_mae": float(np.mean(np.abs(ps - ys))), "song_auc_worst_fifth": _auc(-ps, worst),
          "line_auc_bad": _auc(-pl, bad), "bad_line_share": float(bad.mean()),
          "doubtful_share": float(doubtful.mean()),
          "doubtful_precision": float(bad[doubtful].mean()) if doubtful.any() else float("nan"),
          "doubtful_recall": float(doubtful[bad].mean()) if bad.any() else float("nan")}
    models = {"song": _fit(xs, ys, cf.SONG_FEATURES, trees, seed), "line": _fit(lx, ly, cf.LINE_FEATURES, trees, seed)}
    info = {"red_at_most": red, "yellow_at_most": yellow, "doubtful_below": BAD_LINE, "cv": cv, "trees": trees}
    ct.save(models, out, info)
    return {"model": out, **cv, "red_at_most": red, "yellow_at_most": yellow}


def rate(model_path: str, notes, t, m) -> dict:
    """The estimate for one chart: expected note score, light, and each line's expected F1 and doubt."""
    models, info = ct.load(model_path)
    song, lines, idx = cf.chart_features(notes, t, m)
    if tuple(models["song"].names) != cf.SONG_FEATURES or tuple(models["line"].names) != cf.LINE_FEATURES:
        raise ValueError("the model was made for other features: train a new one")
    exp = float(models["song"].predict(song[None])[0, 0])
    light = "red" if exp <= info["red_at_most"] else "yellow" if exp <= info["yellow_at_most"] else "green"
    pl = models["line"].predict(lines)[:, 0] if len(lines) else np.zeros(0)
    rows = []
    for k, (ln, p) in enumerate(zip(idx, pl)):
        words = "".join(notes[i].text for i in ln).strip()
        rows.append({"line": k + 1, "start_s": round(notes[ln[0]].start, 3), "end_s": round(notes[ln[-1]].end, 3),
                     "expected_f1": round(float(p), 3), "doubtful": bool(p < info["doubtful_below"]),
                     "text": words[:40]})
    return {"expected_note_score": round(exp, 4), "light": light, "lines": rows,
            "thresholds": {k: info[k] for k in ("red_at_most", "yellow_at_most", "doubtful_below")}}
