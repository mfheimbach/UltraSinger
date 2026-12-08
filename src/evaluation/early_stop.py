"""Early stop: a configuration whose paired difference to its reference is significantly below 0 on the songs
done so far stops; its remaining songs never run (us exp configurations, tuning trials, the tuner's confirm).

    evaluation.early_stop: {level: 0.95, min_songs: 5}     # experiments.yaml; false switches it off

The test is the two-sided `level` t interval of the mean paired difference, looked at after every song from
`min_songs` on. Looking repeatedly raises the chance that a configuration equal to the reference stops by
chance (one-sided 2.5% per look, more over many looks); a stopped configuration is reported with the songs it
ran, and a stop only ever ends a configuration that was losing, so nothing worse is adopted because of it.
"""

from __future__ import annotations

import numpy as np


def settings(plan: dict, spec: dict | None = None) -> dict | None:
    """{level, min_songs} or None (off): evaluation.early_stop, an experiment's own `early_stop` over it."""
    on = (plan.get("evaluation") or {}).get("early_stop")
    if spec is not None and "early_stop" in spec:
        on = spec["early_stop"] if spec["early_stop"] is not True else (on or {})
    if not on:
        return None
    return {"level": float(on.get("level", 0.95)), "min_songs": max(2, int(on.get("min_songs", 5)))}


def upper(d, level: float = 0.95) -> float | None:
    """Upper bound of the two-sided `level` t interval of the mean of d (None below 2 values)."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if d.size < 2:
        return None
    from scipy import stats
    sd = float(np.std(d, ddof=1))
    return float(d.mean() + stats.t.ppf(0.5 + level / 2, d.size - 1) * sd / np.sqrt(d.size))


def worse(d, s: dict | None) -> float | None:
    """The upper bound when it is below 0 on at least min_songs songs (stop), else None."""
    if not s or np.count_nonzero(~np.isnan(np.asarray(d, dtype=float))) < s["min_songs"]:
        return None
    hi = upper(d, s["level"])
    return hi if hi is not None and hi < 0 else None
