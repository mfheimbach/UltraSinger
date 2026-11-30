"""Experiments: declared in config.yaml `experiments`, run by the engine, reported in one standard form.

    python src/cli.py exp gaming_check [--device cuda] [--allow-protected]

A spec names songs ({set, n?, seed?}), configurations (label -> overrides), sweeps (step.param ->
values, one configuration each), replicates (re-rolled seeds of random stages) and reports. Everything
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


def configs(cfg: dict, spec: dict) -> dict[str, list[str]]:
    """label -> overrides from configs, sweeps and replicates."""
    from pipeline import config
    out = dict(spec.get("configs") or {})
    for key, values in (spec.get("sweeps") or {}).items():
        for v in values:
            out[f"{key}={v}"] = [f"{key}={v}"]
    rep = spec.get("replicates")
    if rep:
        for engine in rep["engines"]:
            seed = config.chaos_param(cfg, engine)
            if seed is None:
                raise ValueError(f"replicates: stage {engine} declares no chaos seed (stages.{engine}.chaos)")
            for s in rep["seeds"]:
                out[f"{engine} seed {s}"] = [f"{engine}.{seed}={s}"]
    if not out:
        raise ValueError("experiment has no configs, sweeps or replicates")
    return out


def run(cfg: dict, name: str, device: str, allow_protected: bool = False, progress=None) -> str:
    from pipeline.log import console
    progress = progress or console
    spec = (cfg.get("experiments") or {}).get(name)
    if spec is None:
        raise SystemExit(f"no experiment {name!r} in the config (experiments: {sorted(cfg.get('experiments') or {})})")
    songs = select(cfg, spec["songs"], allow_protected)
    labels = configs(cfg, spec)
    jobs = [Job(s, label, ov) for s in songs for label, ov in labels.items()]
    progress(f"experiment {name}: {len(songs)} songs x {len(labels)} configurations = {len(jobs)} jobs on {device}")
    eng = Engine(cfg, device, progress=progress)
    t0 = time.time()
    results = eng.evaluate(jobs)
    rows = [{"song": r.job.song.name, "label": r.job.label, "metric": m, "value": v}
            for r in results if r.values for m, v in r.values.items()]
    df = pd.DataFrame(rows, columns=["song", "label", "metric", "value"])
    failed = [r for r in results if r.status == "failed"]

    out = os.path.join(cfg["evaluation"]["results"], "reports", name, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "jobs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["song", "label", "key", "status", "seconds", "error"])
        for r in results:
            w.writerow([r.job.song.name, r.job.label, r.key, r.status, round(r.seconds, 1),
                        (r.error or "").strip().splitlines()[-1] if r.error else ""])
    ev = cfg["evaluation"]
    lines = [f"# Experiment {name}", "", f"{len(songs)} songs ({spec['songs']}), {len(labels)} configurations, "
             f"device {device}, {(time.time() - t0) / 60:.0f} min; {len(failed)} failed jobs.", "",
             f"objective: {cfg['tuning']['objective']}", ""]
    if not df.empty:
        wtab = report.with_objective(df, cfg["tuning"]["objective"])
        shown = ["objective"] + [m for m in ev["report_metrics"] if m in wtab.columns]
        for kind in spec["report"]:
            if kind == "summary":
                lines += ["## Summary", "", report.summary(wtab, shown), ""]
            elif kind == "paired":
                lines += ["## Paired", "", report.paired(wtab, spec["reference"], shown, int(ev["bootstrap"]),
                                                         int(ev["report_seed"])), ""]
            elif kind == "noise":
                groups = {e: [lb for lb in labels if lb.startswith(f"{e} seed ")] for e in spec["replicates"]["engines"]}
                table, measured = report.noise(wtab, groups)
                lines += ["## Noise", "", table, ""]
                _legacy_noise_yaml(cfg, spec, measured, eng)
            else:
                raise ValueError(f"unknown report {kind!r} (summary | paired | noise)")
    if failed:
        lines += ["## Failed jobs", ""] + [f"- {r.job.label} | {r.job.song.name}: "
                                          f"{(r.error or '').strip().splitlines()[-1]}" for r in failed] + [""]
    text = "\n".join(lines)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    progress("\n" + text + f"\nwritten: {out}/summary.md, jobs.csv; store: {cfg['evaluation']['results']}/")
    return out


def _legacy_noise_yaml(cfg: dict, spec: dict, measured: dict, eng: Engine) -> None:
    """Write the measurement to tune/noise.yaml for eval/tune.py, which reads noise from there until it
    runs on the engine (then it queries the store directly)."""
    import yaml

    from pipeline.core import load_preset
    path = os.path.join(os.path.dirname(os.path.abspath(cfg["evaluation"]["results"])), "tune", "noise.yaml")
    song_set = cfg["evaluation"]["sets"][spec["songs"]["set"]]
    keys = {st.name: report.engine_key(st) for st in load_preset(cfg).stages}
    with open(path, encoding="utf-8") as f:
        text = f.read()
    header = "".join(ln for ln in _leading(text.splitlines(keepends=True)))
    data = yaml.safe_load(text) or {}
    table = data.setdefault(song_set, {})
    obj = cfg["tuning"]["objective"]
    for engine, m in measured.items():
        e = {"sd": round(m["sd"], 5), "songs": m["songs"], "n": m["n"],
             "how": f"experiment noise (src/evaluation): sqrt(mean per-song seed variance / songs); SD of the "
                    f"seed means {m['sd_seed_means']:.4f}; {m['changed']}/{m['songs']} songs changed",
             "date": datetime.date.today().isoformat(), "objective": obj}
        old = table.get(keys[engine]) or []
        old = old if isinstance(old, list) else [old]
        table[keys[engine]] = [o for o in old if o.get("objective") != obj] + [e]

    class NoAlias(yaml.SafeDumper):
        def ignore_aliases(self, d):
            return True
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + yaml.dump(data, Dumper=NoAlias, sort_keys=False, allow_unicode=True, width=110))


def _leading(lines):
    for ln in lines:
        if ln.startswith("#") or not ln.strip():
            yield ln
        else:
            return
