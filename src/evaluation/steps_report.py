"""Step values of a configuration: every checkpoint after its step against the chart, over songs.

    summary(plan, overrides)   # the latest measured run of these overrides per song (us exp --steps)

Reads results/charts (which key a configuration produced per song) and results/steps (the values), for
the plan's current metric version. A step's effect is its headline value minus the previous step's that
wrote the same artifact, over the same songs, with the half-width of its 95% interval (the workbench shows both).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from evaluation import metrics
from evaluation.metrics.steps import headline

_CACHE: dict = {}


def _table(root: str, table: str, cols: list[str]) -> pd.DataFrame:
    """A store table (only these columns), re-read when its part files change."""
    d = os.path.join(root, table)
    files = sorted(f for f in os.listdir(d) if f.endswith(".parquet")) if os.path.isdir(d) else []
    sig = (table, tuple(cols), tuple((f, os.path.getmtime(os.path.join(d, f))) for f in files))
    if _CACHE.get((root, table, tuple(cols)), (None,))[0] != sig:
        df = (pd.concat([pd.read_parquet(os.path.join(d, f), columns=cols) for f in files], ignore_index=True)
              if files else pd.DataFrame(columns=cols))
        _CACHE[(root, table, tuple(cols))] = (sig, df)
    return _CACHE[(root, table, tuple(cols))][1]


def _same(config_json: str, overrides: list[str]) -> bool:
    try:
        return sorted(json.loads(config_json or "[]")) == sorted(overrides)
    except (TypeError, ValueError):
        return False


def latest_runs(plan: dict, overrides: list[str]) -> list[tuple[str, str, str]]:
    """(song, gt_sha, key) of the newest measured run of these overrides per song."""
    root = plan["evaluation"]["results"]
    version = metrics.version(plan.get("metrics"))
    charts = _table(root, "charts", ["song", "gt_sha", "key", "config", "created"])
    steps = _table(root, "steps", ["song", "gt_sha", "key", "metrics_version"])
    measured = set(zip(*[steps[steps.metrics_version == version][c] for c in ("song", "gt_sha", "key")]))
    mine = charts[[_same(c, overrides) and (s, g, k) in measured
                   for c, s, g, k in zip(charts.config, charts.song, charts.gt_sha, charts.key)]] if len(charts) else charts
    if not len(mine):
        return []
    latest = mine.sort_values("created").groupby("song").tail(1)
    return sorted(zip(latest.song, latest.gt_sha, latest.key))


def half(d: list[float]) -> float | None:
    """Half-width of the 95% t interval of the mean of paired differences (None below 2 songs): a change
    smaller than this is within the songs' noise."""
    if len(d) < 2:
        return None
    from scipy import stats
    return float(stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d)))


def summary(plan: dict, overrides: list[str]) -> dict:
    root = plan["evaluation"]["results"]
    version = metrics.version(plan.get("metrics"))
    charts = _table(root, "charts", ["song", "gt_sha", "key", "config", "created"])
    steps = _table(root, "steps", ["song", "gt_sha", "key", "metrics_version", "position", "step", "artifact", "metric", "value"])
    steps = steps[steps.metrics_version == version]
    mine = charts[[_same(c, overrides) for c in charts.config]] if len(charts) else charts
    measured = set(zip(steps.song, steps.gt_sha, steps.key))
    mine = mine[[(s, g, k) in measured for s, g, k in zip(mine.song, mine.gt_sha, mine.key)]] if len(mine) else mine
    if not len(mine):
        return {"songs": [], "steps": [], "headline": headline(plan.get("metrics")), "version": version}
    latest = mine.sort_values("created").groupby("song").tail(1)           # the newest measured run per song
    keep = set(zip(latest.song, latest.gt_sha, latest.key))
    rows = steps[[(s, g, k) in keep for s, g, k in zip(steps.song, steps.gt_sha, steps.key)]]
    out = []
    for (pos, step, art), grp in rows.groupby(["position", "step", "artifact"], sort=True):
        vals = {}
        for m, g in grp.groupby("metric"):
            per = {s: float(v) for s, v in zip(g.song, g.value)}
            finite = [v for v in per.values() if np.isfinite(v)]
            vals[m] = {"mean": float(np.mean(finite)) if finite else None, "songs": per}
        out.append({"position": int(pos), "step": step, "artifact": art, "metrics": vals})
    prev: dict = {}
    for row in out:                                 # the effect of a step: against the previous writer
        head = headline(plan.get("metrics")).get(row["artifact"])
        before = prev.get(row["artifact"]) or (prev.get("notes") if row["artifact"] == "file.txt" else None)   # writing the chart
        h = row["metrics"].get(head) if head else None
        if h and before and head in before["metrics"]:
            b = before["metrics"][head]["songs"]
            d = [h["songs"][s] - b[s] for s in h["songs"] if s in b and np.isfinite(h["songs"][s]) and np.isfinite(b[s])]
            row["effect"] = {"metric": head, "mean": float(np.mean(d)) if d else None, "songs": len(d), "half": half(d),
                             "better": sum(x > 1e-9 for x in d), "worse": sum(x < -1e-9 for x in d),
                             "before_step": before["step"]}
        prev[row["artifact"]] = row
    return {"songs": sorted(latest.song), "steps": out, "headline": headline(plan.get("metrics")), "version": version,
            "measured": str(latest.created.max())}
