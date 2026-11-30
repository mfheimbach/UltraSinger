"""Experiments: declared in experiments.yaml `experiments`, run by the engine, reported in one standard form.

    us exp gaming_check [--device cuda] [--allow-protected]

A spec names songs ({split, n?}: chosen by evaluation.songs), configurations (label -> overrides), sweeps (step.param ->
values, one configuration each), replicates (re-rolled seeds of random stages), rescores (the reference
configuration's stored charts edited and scored again, no pipeline run: end_shift moves every note end)
and reports. Everything
lands in the results store; the report folder (results/reports/<name>/<time>/) holds summary.md and
jobs.csv (song, label, key: join it with the store's Parquet tables, e.g. in R via arrow).
"""

from __future__ import annotations

import csv
import datetime
import os
import time

import pandas as pd

from evaluation import report
from evaluation.engine import Engine, Job
from evaluation.songs import songs as select


def configs(plan: dict, spec: dict) -> dict[str, list[str]]:
    """label -> overrides from configs, sweeps and replicates."""
    from pipeline import config
    out = dict(spec.get("configs") or {})
    for key, values in (spec.get("sweeps") or {}).items():
        for v in values:
            out[f"{key}={config._fmt(v)}"] = [f"{key}={config._fmt(v)}"]
    rep = spec.get("replicates")
    if rep:
        for engine in rep["engines"]:
            seed = config.chaos_param(plan["config"], engine)
            if seed is None:
                raise ValueError(f"replicates: stage {engine} declares no chaos seed (stages.{engine}.chaos)")
            for s in rep["seeds"]:
                out[f"{engine} seed {s}"] = [f"{engine}.{seed}={s}"]
    if not out:
        raise ValueError("experiment has no configs, sweeps or replicates")
    return out


def rescores(eng: Engine, spec: dict, results: list) -> list[dict]:
    """Rows for spec `rescore`: the reference configuration's charts, edited, scored again."""
    from evaluation import usdx
    from evaluation.engine import chart_metrics
    edits = {"end_shift": usdx.shift_ends}
    rows = []
    for kind, values in (spec.get("rescore") or {}).items():
        if kind not in edits:
            raise ValueError(f"unknown rescore {kind!r} ({sorted(edits)})")
        for r in results:
            if r.job.label != spec["reference"] or r.key is None:
                continue
            chart = eng.store.chart(r.job.song.name, r.job.song.gt_sha(), r.key)
            if chart is None:
                continue
            for v in values:
                m = chart_metrics(eng.gt(r.job.song), chart, lambda s, v=v: edits[kind](s, float(v)))
                rows += [{"song": r.job.song.name, "label": f"{kind}={float(v):+g}", "metric": k, "value": x}
                         for k, x in m.items()]
    return rows


def run(plan: dict, name: str, device: str, allow_protected: bool = False, progress=None) -> str:
    from pipeline.log import console
    progress = progress or console
    spec = plan["experiments"].get(name)
    if spec is None:
        raise SystemExit(f"no experiment {name!r} (experiments.yaml: {sorted(plan['experiments'])})")
    songs = select(plan, spec["songs"], allow_protected)
    labels = configs(plan, spec)
    jobs = [Job(s, label, ov) for s in songs for label, ov in labels.items()]
    progress(f"experiment {name}: {len(songs)} songs x {len(labels)} configurations = {len(jobs)} jobs on {device}")
    eng = Engine(plan, device, progress=progress)
    t0 = time.time()
    results = eng.evaluate(jobs)
    rows = [{"song": r.job.song.name, "label": r.job.label, "metric": m, "value": v}
            for r in results if r.values for m, v in r.values.items()]
    rows += rescores(eng, spec, results)
    df = pd.DataFrame(rows, columns=["song", "label", "metric", "value"])
    failed = [r for r in results if r.status == "failed"]

    out = os.path.join(plan["evaluation"]["results"], "reports", name, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "jobs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["song", "label", "key", "status", "seconds", "error"])
        for r in results:
            w.writerow([r.job.song.name, r.job.label, r.key, r.status, round(r.seconds, 1),
                        (r.error or "").strip().splitlines()[-1] if r.error else ""])
    ev = plan["evaluation"]
    lines = [f"# Experiment {name}", "", f"{len(songs)} songs ({spec['songs']}), {len(labels)} configurations, "
             f"device {device}, {(time.time() - t0) / 60:.0f} min; {len(failed)} failed jobs.", "",
             f"objective: {plan['objective']}", ""]
    if not df.empty:
        wtab = report.with_objective(df, plan["objective"])
        shown = ["objective"] + [m for m in ev["report_metrics"] if m in wtab.columns]
        for kind in spec["report"]:
            if kind == "summary":
                lines += ["## Summary", "", report.summary(wtab, shown), ""]
            elif kind == "paired":
                lines += ["## Paired", "", report.paired(wtab, spec["reference"], shown, int(ev["bootstrap"]),
                                                         int(ev["report_seed"])), ""]
            elif kind == "noise":
                groups = {e: [lb for lb in labels if lb.startswith(f"{e} seed ")] for e in spec["replicates"]["engines"]}
                table, _ = report.noise(wtab, groups)
                lines += ["## Noise", "", table, ""]
            else:
                raise ValueError(f"unknown report {kind!r} (summary | paired | noise)")
    if failed:
        lines += ["## Failed jobs", ""] + [f"- {r.job.label} | {r.job.song.name}: "
                                          f"{(r.error or '').strip().splitlines()[-1]}" for r in failed] + [""]
    text = "\n".join(lines)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    progress("\n" + text + f"\nwritten: {out}/summary.md, jobs.csv; store: {plan['evaluation']['results']}/")
    return out
