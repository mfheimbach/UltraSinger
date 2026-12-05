"""Chart confidence: features from a chart and a pitch track, line F1, trees export/save/load, rating."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluation import confidence_train as ctr, usdx  # noqa: E402
from evaluation.metrics.note_score import note_score  # noqa: E402
from evaluation.metrics.steps import ULTRASTAR_C4_MIDI  # noqa: E402
from modules.Confidence import features as cf, trees as ct  # noqa: E402

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")


def _sung(gt):
    t = np.arange(0.0, gt.notes[-1].end + 1, 0.01)
    m = np.full(t.size, np.nan)
    for n in gt.notes:
        if n.pitched:
            m[(t >= n.start) & (t < n.end)] = n.pitch + ULTRASTAR_C4_MIDI
    return t, m


def _worse(gt, k, rng):
    """The chart with a share k of its notes moved off pitch and in time."""
    out = copy.deepcopy(gt)
    for n in out.notes:
        if rng.random() < k:
            n.pitch += int(rng.choice([-3, 3, 5]))
            d = rng.normal(0, 0.15)
            n.start, n.end = n.start + d, n.end + d
    out.notes.sort(key=lambda n: n.start)
    return out


def test_features_line_f1_and_a_trained_rating(tmp_path):
    gt = usdx.read(CHART)
    t, m = _sung(gt)
    song, lines, idx = cf.chart_features(gt.notes, t, m)
    assert song.shape == (len(cf.SONG_FEATURES),) and lines.shape == (len(idx), len(cf.LINE_FEATURES))
    assert song[cf.SONG_FEATURES.index("within_one")] == 1.0
    assert all(cf.line_f1(gt.notes, gt.notes, w) == 1.0 for w in cf.line_windows(gt.notes, idx))
    rng = np.random.default_rng(0)
    xs, ys, lx, ly = [], [], [], []
    for k in np.linspace(0, 0.8, 40):
        pred = _worse(gt, k, rng)
        s, ln, ix = cf.chart_features(pred.notes, t, m)
        xs.append(s)
        ys.append(note_score(gt, pred)["note_score"])
        lx.append(ln)
        ly.append([cf.line_f1(pred.notes, gt.notes, w) for w in cf.line_windows(pred.notes, ix)])
    xs, ys = np.array(xs), np.array(ys)
    lx, ly = np.vstack(lx), np.concatenate(ly)
    keep = ~np.isnan(ly)
    models = {"song": ctr._fit(xs, ys, cf.SONG_FEATURES, 50, 0), "line": ctr._fit(lx[keep], ly[keep], cf.LINE_FEATURES, 50, 0)}
    path = str(tmp_path / "cc.npz")
    ct.save(models, path, {"red_at_most": 0.4, "yellow_at_most": 0.6, "doubtful_below": 0.5})
    good = ctr.rate(path, gt.notes, t, m)
    worse = _worse(gt, 0.8, rng)
    bad = ctr.rate(path, worse.notes, t, m)
    real = note_score(gt, worse)["note_score"]                           # the note score is lenient: ~0.8
    assert good["expected_note_score"] > bad["expected_note_score"] + 0.08 and good["light"] == "green"
    assert abs(bad["expected_note_score"] - real) < 0.08
    assert sum(x["doubtful"] for x in bad["lines"]) > sum(x["doubtful"] for x in good["lines"])
    assert ctr._auc([0.1, 0.2, 0.9, 0.8], [False, False, True, True]) == 1.0
