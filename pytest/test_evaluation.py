"""Evaluation library: results store, reports, experiment expansion, song selection."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "eval")]

from evaluation import report  # noqa: E402
from evaluation.experiments import configs  # noqa: E402
from evaluation.songs import songs, subset  # noqa: E402
from evaluation.store import Store  # noqa: E402
from pipeline import config  # noqa: E402

CFG = config.load(config.ROOT)


def test_store_roundtrip_and_lookup(tmp_path):
    s = Store(str(tmp_path), flush_every=1)
    s.put("A", "g1", "k1", "cur", "[]", "cpu", "chart A", 1.0, "m1", {"x": 0.5, "y": 1})
    s.put("A", "g1", "k1", "cur", "[]", "cpu", "chart A", 1.0, "m1", {"x": 0.9})   # same key: kept once
    s.flush()
    r = Store(str(tmp_path))
    assert r.chart("A", "g1", "k1") == "chart A"
    assert r.metric_values("A", "g1", "k1", "m1") == {"x": 0.5, "y": 1.0}
    assert r.metric_values("A", "g1", "k1", "m2") is None        # other metrics code: recompute from chart
    assert r.chart("A", "g2", "k1") is None                      # other reference chart
    assert len(r.charts) == 1 and len(r.metrics) == 2


def test_objective_matches_the_tuner():
    import tune
    spec = CFG["tuning"]["objective"]
    w = pd.DataFrame({"conpoff_f1": [0.1, 0.3], "conp_f1": [0.2, np.nan], "line_f1": [0.5, 0.4],
                      "lyrics_acc": [0.8, np.nan]})
    ev = tune.Evaluator.__new__(tune.Evaluator)
    ev.terms, ev.factors = dict(spec["sum"]), {k: float(v) for k, v in spec["multiply"].items()}
    want = [ev.song_objective(r) for r in w.to_dict("records")]
    assert np.allclose(report.objective(w, spec).to_numpy(), want)


def test_paired_and_noise_reports():
    rows = []
    rng = np.random.default_rng(1)
    for i in range(20):
        base = rng.uniform(0.2, 0.4)
        rows += [(f"s{i}", "ref", base), (f"s{i}", "better", base + 0.05)]
        rows += [(f"s{i}", f"g seed {k}", base + rng.normal(0, 0.01)) for k in range(3)]
    w = pd.DataFrame(rows, columns=["song", "label", "objective"])
    text = report.paired(w, "ref", ["objective"], 500, 0)
    assert "+0.0500" in text
    _, m = report.noise(w, {"g": ["g seed 0", "g seed 1", "g seed 2"]})
    assert 0.001 < m["g"]["sd"] < 0.005 and m["g"]["changed"] == 20


def test_experiment_expansion_uses_declared_seeds():
    labels = configs(CFG, {"configs": {"cur": []}, "sweeps": {"notes.calibrate.offset": [0.0, -0.05]},
                           "replicates": {"engines": ["segment.game"], "seeds": [0, 1]}})
    assert labels["cur"] == [] and labels["notes.calibrate.offset=-0.05"] == ["notes.calibrate.offset=-0.05"]
    assert labels["segment.game seed 1"] == ["segment.game.seed=1"]
    with pytest.raises(ValueError, match="chaos"):
        configs(CFG, {"replicates": {"engines": ["notes.merge"], "seeds": [0, 1]}})


def test_subset_is_a_prefix_of_one_shuffle():
    names = [f"s{i}" for i in range(30)]
    assert set(subset(names, 5, 0)) <= set(subset(names, 12, 0))
    assert subset(names, "all", 0) == sorted(names)


def test_protected_set_needs_explicit_permission():
    with pytest.raises(PermissionError):
        songs(CFG, {"set": CFG["evaluation"]["protected"][0]})


def test_every_experiment_is_well_formed():
    for name, spec in CFG["experiments"].items():
        assert spec["songs"]["set"] in CFG["evaluation"]["sets"], name
        assert configs(CFG, spec), name
        assert set(spec["report"]) <= {"summary", "paired", "noise"}, name
        if "paired" in spec["report"]:
            assert spec["reference"] in configs(CFG, spec), name
