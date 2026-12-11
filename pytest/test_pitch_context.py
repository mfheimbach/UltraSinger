"""The pitch context model: rows from a chart and a pitch track, training, export, loading, shifts."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluation import pitch_context_train as pct, usdx  # noqa: E402
from evaluation.metrics.steps import ULTRASTAR_C4_MIDI  # noqa: E402
from modules.Pitcher import pitch_context as pc  # noqa: E402

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")


def _view(gt, seed):
    """A pitch track that sings the chart, but every third note a semitone flat."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, gt.notes[-1].end + 1, 0.01)
    m = np.full(t.size, np.nan)
    for k, n in enumerate(gt.notes):
        if n.pitched:
            sel = (t >= n.start) & (t < n.end)
            m[sel] = n.pitch + ULTRASTAR_C4_MIDI - (1.0 if k % 3 == 0 else 0.0) + rng.normal(0, 0.15, sel.sum())
    return {"t": t.tolist(), "m": [None if np.isnan(x) else float(x) for x in m]}


def test_rows_train_export_load_and_shift(tmp_path):
    gt = usdx.read(CHART)
    rows = [pct.song_rows(f"s{i}", gt, _view(gt, i), min_ref_fit=0.0, min_notes=5) for i in range(6)]
    assert all(r is not None and len(r.weights) > 10 for r in rows)
    r0 = rows[0]
    flat = r0.within_one[:, pc.SHIFTS.index(1)]                       # +1 fixes the flat notes
    assert r0.features.shape[1] == pc.N_FEATURES and (r0.exact[:, pc.SHIFTS.index(0)] < 0.5).any() and flat.max() > 0.9
    model = pct.fit(pct.stacked(rows), trees=40, seed=0)
    path = tmp_path / "pc.npz"
    model.save(path)
    loaded = pc.load_model(path)
    res = pct.evaluate(loaded, pct.stacked(rows))
    assert res["strong"]["exact"] > res["off"]["exact"] + 0.1        # it learned to lift the flat notes
    with pytest.raises(ValueError):
        pc.load_model(tmp_path / "missing.npz")


def test_the_stage_fails_without_a_model_instead_of_doing_nothing(tmp_path):
    """A silent no-op looked like a measured effect of 0 (disabled_stages, 2026-12-10)."""
    import pytest

    from pipeline.stages.notes.notes_pitch_context import PitchContext
    st = PitchContext({"model": str(tmp_path / "none.pt"), "strength": "medium", "weight": None, "margin": None})
    with pytest.raises(FileNotFoundError, match="us train pitch-context"):
        st.run(None, [], None)
