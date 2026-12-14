"""Stored runs seen per song (the workbench's way from a result to one song's lines, no new run).

    report_songs(plan, report_dir)   # an experiment report: per song and configuration its key, objective, gain
    song_runs(plan, song)            # every stored run of one song: configuration, when, objective, measured steps

Both read the store (results/charts, results/metrics) and the views folder; the written chart of every run is
stored, so its lines need no `--steps`; the checkpoints of the steps before it only exist for measured runs.
Train songs only: holdout and test are for decisions.
"""

from __future__ import annotations

import csv
import json
import os

import pandas as pd

from evaluation import metrics, report


def _tables(plan: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from evaluation.steps_report import _table
    root = plan["evaluation"]["results"]
    version = metrics.version(plan.get("metrics"))
    charts = _table(root, "charts", ["song", "gt_sha", "key", "label", "config", "created"])
    m = _table(root, "metrics", ["song", "gt_sha", "key", "metrics_version", "metric", "value"])
    return charts, m[m.metrics_version == version] if len(m) else m


def _objectives(plan: dict, m: pd.DataFrame) -> dict:
    """(song, gt_sha, key) -> objective (None where a term is missing)."""
    if not len(m):
        return {}
    w = m.pivot_table(index=["song", "gt_sha", "key"], columns="metric", values="value", aggfunc="last")
    try:
        obj = report.objective(w, plan["objective"])
    except KeyError:
        return {}
    return {k: (None if pd.isna(v) else float(v)) for k, v in obj.items()}


def _train(plan: dict) -> dict:
    from evaluation.songs import songs as select
    return {s.name: s for s in select(plan, {"split": "train"})}


def report_songs(plan: dict, report_dir: str) -> dict:
    """{experiment, reference, labels, songs: [{song, measured_any, cells: {label: {key, objective, gain, measured}}}]}
    from the report's jobs.csv, songs by the first configuration's gain (largest loss first)."""
    from evaluation.store import views_path
    path = os.path.join(report_dir, "jobs.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: no jobs.csv (not an experiment report)")
    exp = os.path.basename(os.path.dirname(os.path.abspath(report_dir)))
    ref = (plan["experiments"].get(exp) or {}).get("reference")
    with open(path, encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if r.get("key")]
    labels = list(dict.fromkeys(r["label"] for r in jobs))
    train = _train(plan)
    _, m = _tables(plan)
    obj = _objectives(plan, m)
    root = plan["evaluation"]["results"]
    rows: dict = {}
    for j in jobs:
        s = train.get(j["song"])
        if s is None:
            continue
        sha = s.gt_sha()
        rows.setdefault(s.name, {})[j["label"]] = {
            "key": j["key"], "objective": obj.get((s.name, sha, j["key"])),
            "measured": os.path.isfile(views_path(root, s.name, sha, j["key"]))}
    out = []
    for song, cells in rows.items():
        base = (cells.get(ref) or {}).get("objective") if ref else None
        for c in cells.values():
            c["gain"] = None if base is None or c["objective"] is None else c["objective"] - base
        out.append({"song": song, "cells": cells, "measured_any": any(c["measured"] for c in cells.values())})
    first = next((lb for lb in labels if lb != ref), None)
    out.sort(key=lambda r: ((r["cells"].get(first) or {}).get("gain") is None,
                            (r["cells"].get(first) or {}).get("gain") or 0.0, r["song"]))
    return {"experiment": exp, "reference": ref, "labels": labels, "songs": out}


def song_runs(plan: dict, song: str) -> dict:
    """{song, runs: [{key, label, config, created, objective, measured}]} newest first, for this chart version."""
    from evaluation.store import views_path
    s = _train(plan).get(song)
    if s is None:
        raise ValueError(f"{song!r} is not a train song (holdout and test are for decisions)")
    sha = s.gt_sha()
    charts, m = _tables(plan)
    mine = charts[(charts.song == song) & (charts.gt_sha == sha)] if len(charts) else charts
    obj = _objectives(plan, m[(m.song == song) & (m.gt_sha == sha)] if len(m) else m)
    root = plan["evaluation"]["results"]
    runs = []
    for r in mine.sort_values("created", ascending=False).itertuples():
        try:
            config = json.loads(r.config or "[]")
        except (TypeError, ValueError):
            config = []
        runs.append({"key": r.key, "label": r.label, "config": config, "created": r.created,
                     "objective": obj.get((song, sha, r.key)),
                     "measured": os.path.isfile(views_path(root, song, sha, r.key))})
    return {"song": song, "runs": runs}
