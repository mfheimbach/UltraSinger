"""Experiments: declared in experiments.yaml `experiments`, run by the engine, reported in one standard form.

    us exp noise [--device cuda]

A spec names songs ({split, n?}: chosen by evaluation.songs), configurations (label -> overrides), sweeps (step.param ->
values, one configuration each), replicates (re-rolled seeds of random stages) and reports. Everything
lands in the results store; the report folder (results/reports/<name>/<time>/) holds summary.md and
jobs.csv (song, label, key: join it with the store's Parquet tables, e.g. in R via arrow).
"""

from __future__ import annotations

import csv
import datetime
import os
import logging
import time

import pandas as pd

from evaluation import early_stop, report
from evaluation.engine import Engine, Job, error_summary
from evaluation.songs import songs as select

log = logging.getLogger("ultrasinger.experiments")


def configs(plan: dict, spec: dict, resolve: bool = True) -> dict[str, list[str]]:
    """label -> overrides from configs, sweeps and replicates. A configuration {candidate: GROUP} is the
    latest tuning result that searched GROUP (its candidate.yaml overrides: tuned against tuned);
    {candidate: GROUP, pick: true} takes the group's best settings even when the tuning did not adopt them
    (the comparison decides). With resolve=False (checking the plan) only the group's name is checked."""
    from pipeline import config
    out = {}
    for label, ov in (spec.get("configs") or {}).items():
        if isinstance(ov, dict):
            group = ov.get("candidate")
            names = [g.get("name") for g in (plan.get("tuning") or {}).get("groups") or []]
            if not set(ov) <= {"candidate", "pick"} or group not in names or not isinstance(ov.get("pick", False), bool):
                raise ValueError(f"configuration {label}: {{candidate: GROUP}} (optionally pick: true) with a "
                                 f"tuning group's name, got {ov!r}")
            if resolve:
                from evaluation.tuning import latest_candidate
                ov = latest_candidate(plan["evaluation"]["results"], group, pick=ov.get("pick", False))
            else:
                ov = []
        out[label] = ov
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


def _write_gains(out: str, plan: dict, labels: dict, ref: str | None, df: pd.DataFrame, n_songs: int,
                 reduced: bool) -> None:
    """gains.json: per configuration its mean paired objective difference to the reference and the songs it ran
    (tuning groups with a `gate` read the latest one: tuning.Tuner._gate)."""
    import json
    if not ref or ref not in labels or df.empty:
        return
    w = report.with_objective(df, plan["objective"])
    if "objective" not in w:
        return
    base = w[w["label"] == ref].set_index("song")["objective"]
    gains = {}
    for lb in labels:
        if lb == ref:
            continue
        d = (w[w["label"] == lb].set_index("song")["objective"] - base).dropna()
        gains[lb] = {"gain": float(d.mean()) if len(d) else None, "songs": int(len(d)), "complete": len(d) == n_songs}
    with open(os.path.join(out, "gains.json"), "w", encoding="utf-8") as f:
        json.dump({"reference": ref, "songs": n_songs, "reduced": reduced, "configs": gains}, f, indent=1)


def latest_gains(plan: dict, name: str) -> dict | None:
    """The newest gains.json of an experiment's full (not --songs reduced) runs, or None."""
    import glob
    import json
    for path in sorted(glob.glob(os.path.join(plan["evaluation"]["results"], "reports", name, "*", "gains.json")),
                       reverse=True):
        with open(path, encoding="utf-8") as f:
            g = json.load(f)
        if not g.get("reduced"):
            return {**g, "path": path}
    return None


def _promote(plan: dict, name: str, labels: dict, ref: str, df: pd.DataFrame, n_songs: int, reduced: bool) -> str:
    """The best configuration whose paired 95% t interval against the reference is above 0 and whose guard
    metrics are not significantly worse, every song run, into the working best."""
    from evaluation import best
    from evaluation.steps_report import half
    if reduced:
        return "not updated (a reduced run: --songs)"
    w = report.with_objective(df, plan["objective"])

    def diff(m: str, lb: str) -> pd.Series:
        a, b = (w[w["label"] == x].set_index("song")[m] for x in (lb, ref))
        return (a - b).dropna()
    found = []
    for lb in labels:
        if lb == ref or "objective" not in w:
            continue
        d = diff("objective", lb)
        if len(d) < n_songs:
            continue                              # stopped early or failed somewhere
        h = half(list(d))
        lo = float(d.mean()) - (float("inf") if h is None else h)
        guard_bad = [m for m in plan.get("guard") or [] if m in w
                     and float(diff(m, lb).mean()) + (half(list(diff(m, lb))) or 0.0) < 0]
        if lo > 0 and not guard_bad:
            found.append((float(d.mean()), lo, lb))
    if not found:
        return f"not updated: no configuration is significantly better than {ref} with its guard intact"
    gain, lo, lb = max(found)
    best.add(plan, f"exp {name} {lb}", labels[lb], {"gain_vs_reference": gain, "lower": lo, "reference": ref,
                                                    "songs": n_songs})
    return f"added {lb} ({gain:+.4f}, lower bound {lo:+.4f} vs {ref}): {labels[lb]}"


def run(plan: dict, name: str, device: str, allow_protected: bool = False, progress=None,
        only: list[str] | None = None, steps: bool = False, use_best: bool = True, promote: bool = True) -> str:
    """only: these configurations and the reference (the rest of the experiment is left out);
    steps: measure every checkpoint after its step against the chart too (Engine(steps=True));
    use_best: every configuration on top of the working best (results/best.yaml; evaluation/best.py), and
    with `promote: true` the winner is added there."""
    from evaluation import best
    from pipeline.log import console
    progress = progress or console
    spec = plan["experiments"].get(name)
    if spec is None:
        raise SystemExit(f"no experiment {name!r} (experiments.yaml: {sorted(plan['experiments'])})")
    songs = select(plan, spec["songs"], allow_protected)
    labels = configs(plan, spec)
    if only:
        unknown = sorted(set(only) - set(labels))
        if unknown:
            raise SystemExit(f"experiment {name}: no configuration {unknown} (has {sorted(labels)})")
        labels = {k: v for k, v in labels.items() if k in only or k == spec.get("reference")}
    ref = spec.get("reference")
    es = early_stop.settings(plan, spec) if ref in labels and "paired" in spec["report"] else None
    if es:                                        # the reference first on every song: pairs complete early
        labels = {ref: labels[ref], **{k: v for k, v in labels.items() if k != ref}}
    base = best.overrides(plan) if use_best and spec.get("best", True) else []
    jobs = [Job(s, label, best.merge(base, ov)) for s in songs for label, ov in labels.items()]
    eng = Engine(plan, device, steps=steps)
    new = {j.song.name for j in jobs if not eng.stored(j)}  # where anything runs, everything runs: every pair
    for j in jobs:                                # from one stage cache (a stored chart may come from an older one)
        j.fresh = j.song.name in new or bool(spec.get("fresh"))   # fresh: true (intake): replace what is stored
    progress(f"experiment {name}: {len(songs)} songs x {len(labels)} configurations = {len(jobs)} jobs on {device}")
    from pipeline import bars
    bars.run(f"exp {name}", total=1, done=0, detail=f"{len(songs)} songs × {len(labels)} configurations")
    bars.expect(len(jobs))
    t0 = time.time()
    obj: dict[str, dict[str, float]] = {}         # label -> song -> objective
    stops: dict[str, tuple] = {}                  # label -> (songs run, mean difference, upper bound)

    def stop(r):
        if not r.values:
            return ()
        try:
            obj.setdefault(r.job.label, {})[r.job.song.name] = float(report.objective(pd.DataFrame([r.values]),
                                                                                       plan["objective"]).iloc[0])
        except KeyError:
            return ()
        out = set()
        for lb in ([x for x in obj if x != ref] if r.job.label == ref else [r.job.label]):
            if lb == ref or lb in stops:
                continue
            both = [s for s in obj[lb] if s in obj.get(ref, {})]
            d = [obj[lb][s] - obj[ref][s] for s in both]
            hi = early_stop.worse(d, es)
            if hi is not None:
                stops[lb] = (len(obj[lb]), sum(d) / len(d), hi)
                out.add(lb)
        return out
    results = eng.evaluate(jobs, stop=stop if es else None)
    bars.run(done=1, detail="report")
    rows = [{"song": r.job.song.name, "label": r.job.label, "metric": m, "value": v}
            for r in results if r.values for m, v in r.values.items()]
    df = pd.DataFrame(rows, columns=["song", "label", "metric", "value"])
    failed = [r for r in results if r.status == "failed"]

    out = os.path.join(plan["evaluation"]["results"], "reports", name,
                       datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{len(songs)}songs" if plan.get("songs_override") else ""))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "jobs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["song", "label", "key", "status", "seconds", "error"])
        for r in results:
            w.writerow([r.job.song.name, r.job.label, r.key, r.status, round(r.seconds, 1),
                        error_summary(r.error) if r.error else ""])
    _write_gains(out, plan, labels, ref, df, len(songs), bool(plan.get("songs_override")))
    ev = plan["evaluation"]
    lines = [f"# Experiment {name}" + (f" ({len(songs)} songs, reduced)" if plan.get("songs_override") else ""), "", f"{len(songs)} songs ({spec['songs']}), {len(labels)} configurations, "
             f"device {device}, {(time.time() - t0) / 60:.0f} min; {len(failed)} failed jobs.", "",
             f"objective: {plan['objective']}", ""]
    if base:
        lines += [f"every configuration on top of the working best (results/best.yaml): {base}", ""]
    if not df.empty:
        wtab = report.with_objective(df, plan["objective"])
        shown = report.shown(wtab, ev["report_metrics"])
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
        pref = ref if "paired" in spec["report"] else None
        language = {s.name: eng.gt(s).language or "?" for s in songs}
        edition = {s.name: s.edition or "?" for s in songs}
        for title, group in (("language", language), ("edition", edition)):
            if len(set(group.values())) > 1:
                lines += [f"## By {title}", "", report.by_group(wtab, group, title, pref, int(ev["bootstrap"]),
                                                               int(ev["report_seed"])), ""]
    if stops:
        lines += ["## Stopped early", "", f"significantly worse than {ref} (paired {es['level']:.0%} t interval of the "
                  f"objective below 0 from {es['min_songs']} songs on); their remaining songs did not run:", ""]
        lines += [f"- {lb}: after {k} of {len(songs)} songs, {m:+.4f} (upper bound {hi:+.4f})"
                  for lb, (k, m, hi) in stops.items()] + [""]
    if spec.get("promote") and use_best and promote and ref in labels and not df.empty:
        lines += ["## Working best", "", _promote(plan, name, labels, ref, df, len(songs),
                                                    bool(plan.get("songs_override"))), ""]
    if failed:
        lines += ["## Failed jobs", ""] + [f"- {r.job.label} | {r.job.song.name}: "
                                          f"{error_summary(r.error)}" for r in failed] + [""]
    text = "\n".join(lines)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    progress("\n" + text + f"\nwritten: {out}/summary.md, jobs.csv; store: {plan['evaluation']['results']}/")
    # a configuration failing everywhere is a finding (an extra not installed); nothing to compare is an error
    dead = sorted({r.job.label for r in results} - {r.job.label for r in results if r.status != "failed"})
    if results and (len(failed) == len(results) or ref in dead):
        raise RuntimeError(f"experiment {name}: " + ("every job failed" if len(failed) == len(results) else
                           f"the reference {ref!r} failed on every song") + f" (e.g. {error_summary(failed[0].error)})")
    if dead:
        log.warning(f"experiment {name}: failed on every song: {', '.join(dead)}")
    return out
