"""Rescore: an experiment's stored charts under other metric parameters, to see what the metric decides.

    us rescore engines                       every variant of experiments.yaml (metric_variants)
    us rescore engines --variants a,b        some of them

A variant changes metric parameters (`metrics:`), the objective (`objective:`), or both.

Reads only stored charts (nothing is computed by the pipeline; charts that were never made are listed)
and adds the metric values of each variant to the results store (keyed by the metric version, so a
second rescore is a lookup). Runs alongside a tuning run: it needs no GPU and takes no run lock.

The report (results/rescore/<time>-<experiment>.md):
  * objective per configuration under each variant, with its rank
  * with a reference configuration: the paired difference to it under each variant [bootstrap 95% CI],
    i.e. whether a variant changes a decision
  * agreement with the plan's metric: Spearman correlation of the per-song objective, and of the
    configurations' means (Kendall's tau), and whether the best configuration stays the same
"""

from __future__ import annotations

import copy
import datetime
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from evaluation import metrics, report

PLAN_VARIANT = "plan"           # the plan's own metric parameters


def merge(base: dict, over: dict) -> dict:
    """over on top of base, nested dicts key by key."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def variants(plan: dict, names: list[str] | None = None) -> dict[str, dict]:
    """{name: resolved metric parameters}: the plan's own first, then the declared variants."""
    declared = plan.get("metric_variants") or {}
    unknown = [n for n in names or [] if n not in declared and n != PLAN_VARIANT]
    if unknown:
        raise SystemExit(f"no metric variant {unknown} (experiments.yaml metric_variants: {sorted(declared)})")
    out = {PLAN_VARIANT: plan["metrics"]}
    for n, over in declared.items():
        if names is None or n in names:
            out[n] = metrics.resolve(merge(plan["metrics"], {k: v for k, v in (over or {}).items() if k != "objective"}))
    return out


def objectives(plan: dict) -> dict[str, dict]:
    """{variant: objective}: a variant may carry its own `objective:` (e.g. the previous one); else the plan's."""
    declared = plan.get("metric_variants") or {}
    return {n: (over or {}).get("objective") or plan["objective"] for n, over in declared.items()}


def _score(gt_txt: str, chart: str, params: dict) -> dict:
    """One chart's metrics under params (in a worker process)."""
    from evaluation.engine import chart_metrics
    from evaluation.usdx import read
    return chart_metrics(read(gt_txt), chart, params=params)


def compare(long: pd.DataFrame, objective: dict, reference: str | None, boot: int, seed: int,
            per_variant: dict | None = None) -> str:
    """long: variant, song, label, metric, value -> the report's tables (markdown). per_variant: a variant's
    own objective (else `objective`)."""
    per_variant = per_variant or {}
    tabs = {v: report.with_objective(d.drop(columns="variant"), per_variant.get(v, objective))
            for v, d in long.groupby("variant", sort=False)}
    names = list(tabs)
    labels = list(tabs[names[0]]["label"].unique())
    means = pd.DataFrame({v: t.groupby("label")["objective"].mean() for v, t in tabs.items()}).reindex(labels)
    ranks = means.rank(ascending=False, method="min").astype(int)
    lines = ["## Objective per configuration (rank)", "", "| configuration | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for lb in labels:
        lines.append(f"| {lb} | " + " | ".join(f"{means.loc[lb, v]:.4f} ({ranks.loc[lb, v]})" for v in names) + " |")
    if reference and reference in labels and len(labels) > 1:
        rng = np.random.default_rng(seed)
        lines += ["", f"## Paired difference to {reference} [bootstrap 95% CI]", "",
                  "| configuration | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for lb in labels:
            if lb == reference:
                continue
            cells = []
            for v in names:
                y = tabs[v].pivot_table(index="song", columns="label", values="objective")
                d = (y[lb] - y[reference]).dropna().to_numpy() if lb in y and reference in y else np.array([])
                if d.size == 0:
                    cells.append("-")
                    continue
                lo, hi = np.percentile(rng.choice(d, (boot, d.size)).mean(axis=1), [2.5, 97.5])
                mark = " *" if lo > 0 or hi < 0 else ""
                cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{mark}")
            lines.append(f"| {lb} | " + " | ".join(cells) + " |")
        lines.append("\nMarked with *: the interval excludes 0.")
    def diffs(v):                       # per song and configuration: the difference to the reference
        y = tabs[v].pivot_table(index="song", columns="label", values="objective")
        return pd.concat({lb: y[lb] - y[reference] for lb in y if lb != reference}) if reference in y else None

    def spearman(a, b):
        ok = a.notna() & b.notna()
        return a[ok].rank().corr(b[ok].rank()) if ok.sum() > 2 else float("nan")
    base = tabs[names[0]].set_index(["song", "label"])["objective"]
    use_ref = bool(reference and reference in labels and len(labels) > 1)
    lines += ["", f"## Agreement with {names[0]}", "",
              "| variant | songs x configurations (Spearman) | "
              + (f"differences to {reference} (Spearman) | " if use_ref else "")
              + "configuration means (Kendall) | best configuration |",
              "|---|---|" + ("---|" if use_ref else "") + "---|---|"]
    best0, d0 = means[names[0]].idxmax(), diffs(names[0]) if use_ref else None
    for v in names[1:]:
        rho = spearman(base, tabs[v].set_index(["song", "label"])["objective"].reindex(base.index))
        rho_d = f"{spearman(d0, diffs(v).reindex(d0.index)):.3f} | " if use_ref else ""
        tau = means[names[0]].corr(means[v], method="kendall") if len(labels) > 2 else float("nan")
        best = means[v].idxmax()
        lines.append(f"| {v} | {rho:.3f} | {rho_d}{tau:.3f} | {best}{'' if best == best0 else ' (changed)'} |")
    lines.append("\nSongs x configurations mostly measures songs (easy songs score high under any metric); "
                 "the differences to the reference are what decisions rest on.")
    return "\n".join(lines)


def run(plan: dict, name: str, device: str, names: list[str] | None = None, workers: int | None = None) -> str:
    from evaluation.engine import Engine
    from evaluation.experiments import configs
    from evaluation.songs import songs as select
    from pipeline.log import console
    spec = plan["experiments"].get(name)
    if spec is None:
        raise SystemExit(f"no experiment {name!r} (experiments.yaml: {sorted(plan['experiments'])})")
    songs = select(plan, spec["songs"])
    labels = configs(plan, spec)
    eng = Engine(plan, device)
    found, missing = [], []
    for s in songs:
        sha = s.gt_sha()
        for lb, ov in labels.items():
            key = eng.key(eng.pipeline(s, ov))
            chart = eng.store.chart(s.name, sha, key)
            (found if chart else missing).append((s, sha, lb, ov, key, chart))
    made = {f[2] for f in found}
    labels = {lb: ov for lb, ov in labels.items() if lb in made} or labels    # configurations never run: left out
    console(f"rescore {name}: {len(found)} stored charts ({len(missing)} never made) x "
            f"{len(variants(plan, names))} metric variants")
    rows = []
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    for vname, params in variants(plan, names).items():
        version = metrics.version(params)
        todo = [f for f in found if eng.store.metric_values(f[0].name, f[1], f[4], version) is None]
        if todo:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
                results = list(ex.map(_score, [f[0].txt for f in todo], [f[5] for f in todo], [params] * len(todo),
                                      chunksize=4))
            for f, values in zip(todo, results):
                eng.store.put(f[0].name, f[1], f[4], f[2], json.dumps(f[3]), device, None, None, version, values)
            eng.store.flush()
        for s, sha, lb, _ov, key, _chart in found:
            for m, v in (eng.store.metric_values(s.name, sha, key, version) or {}).items():
                rows.append({"variant": vname, "song": s.name, "label": lb, "metric": m, "value": v})
        console(f"  {vname}: {len(todo)} computed, {len(found) - len(todo)} from the store")
    long = pd.DataFrame(rows, columns=["variant", "song", "label", "metric", "value"])
    ev = plan["evaluation"]
    declared = {k: v for k, v in (plan.get("metric_variants") or {}).items() if names is None or k in names}
    text = "\n".join([f"# Rescore {name}", "", f"{len({f[0].name for f in found})} songs, {len(labels)} configurations, "
                      f"{len(found)} stored charts ({len(missing)} never made: run `us exp {name}`).",
                      f"objective: {plan['objective']}", "",
                      "variants (over the plan's `metrics:`; `objective`: the variant's own objective):", ""]
                     + [f"- {k}: {json.dumps(v)}" for k, v in declared.items()] + [""]
                     + ([compare(long, plan["objective"], spec.get("reference"), int(ev["bootstrap"]),
                                 int(ev["report_seed"]), objectives(plan))] if not long.empty else ["no stored charts"]))
    out_dir = os.path.join(ev["results"], "rescore")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{name}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    console("\n" + text + f"\n\nwritten: {path}")
    return path
