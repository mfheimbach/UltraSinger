"""Measure the tuner's noise levels: re-roll each chaotic engine's seed on the spec's train songs (its
train_songs subset) and write the SD of the mean objective to tune/noise.yaml, for the spec's objective.

    .venv/bin/python eval/experiments/measure_noise.py tune/staged_singstar_v2.yaml
    options: --seeds 0 1 2   --engines segment.game separate   --device cuda   --dry (don't write)

Seed 0 is the base config, i.e. what the tuner computes first anyway (its cache is shared).
Per-song replicate metrics (every metric, not only the objective's) are kept in
tune/out/noise/<song set>__<engine>.csv and reused: a new objective is re-graded from them without
running anything, and an interrupted run continues where it stopped.

SD of the mean over N songs: sqrt(mean over songs of the per-song seed variance / N). Songs are
independent, so this uses every song's replicates; the SD of the N-song means over 3 seeds would rest on
3 numbers. The SD across the seed means is printed next to it as a check.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))]
import tune  # noqa: E402
from gaming_check import _all_metrics  # noqa: E402
from run_eval import discover  # noqa: E402

SEED_STEP = {"segment.game": "segment.game", "separate": "separate"}   # engine stage -> step id of its seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--engines", nargs="+", default=["segment.game", "separate"])   # cheap one first
    ap.add_argument("--work", default="eval_work_ng")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry", action="store_true", help="print the entries, don't write tune/noise.yaml")
    ap.add_argument("--limit", type=int, help="first N songs of the subset (a quick test; implies --dry)")
    a = ap.parse_args()
    if len(a.seeds) < 2:
        raise SystemExit("need at least 2 seeds")
    os.chdir(ROOT)
    with open(a.spec, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    tune.DEVICE = a.device
    song_set = spec["data"]["train"]
    songs = discover(song_set, None)
    names = tune.train_subset(spec, [n for n, _ in songs])[: a.limit]
    a.dry = a.dry or a.limit is not None
    ev = tune.Evaluator(spec, a.work, [s for s in songs if s[0] in names])
    base_ov = list(spec.get("overrides") or [])
    stages = {st.name: st for st in ev.pipeline([], names[0]).stages}
    out_dir = os.path.join("tune", "out", "noise")
    os.makedirs(out_dir, exist_ok=True)

    entries = {}
    for engine in a.engines:
        if engine not in stages:
            raise SystemExit(f"{engine} is not in the base pipeline")
        key = tune.engine_key(stages[engine])
        path = os.path.join(out_dir, f"{song_set.replace('/', '_')}__{key}" + ("_test" if a.limit else "") + ".csv")
        done = _load(path)   # (song, seed) -> metrics
        todo = [(n, s) for s in a.seeds for n in names if (n, s) not in done]
        print(f"{key}: {len(names)} songs x seeds {a.seeds}; {len(todo)} runs to do ({len(done)} saved)", flush=True)
        t0 = time.time()
        for i, (n, s) in enumerate(todo, 1):
            ev.base_overrides = base_ov + [f"{SEED_STEP[engine]}.seed={s}"]
            m = _all_metrics(ev, n)
            done[(n, s)] = {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}
            _append(path, n, s, done[(n, s)])
            eta = (time.time() - t0) / i * (len(todo) - i) / 60
            print(f"  [{i}/{len(todo)}] seed {s} {n}  (ETA {eta:.0f} min)", flush=True)
        y = np.array([[ev.song_objective(done[(n, s)]) for s in a.seeds] for n in names])
        sd = float(np.sqrt(y.var(axis=1, ddof=1).mean() / len(names)))
        sd_means = float(y.mean(axis=0).std(ddof=1))
        changed = int((y.max(axis=1) - y.min(axis=1) > 1e-9).sum())
        print(f"{key}: SD of the {len(names)}-song mean {sd:.4f} (per-song variances); SD of the seed means "
              f"{sd_means:.4f}; {changed}/{len(names)} songs changed; mean objective {y.mean():.4f}")
        entries[key] = {"sd": round(sd, 5), "songs": len(names), "n": len(a.seeds),
                        "how": f"{SEED_STEP[engine]}.seed {a.seeds}, eval/experiments/measure_noise.py, "
                               f"sqrt(mean per-song seed variance / songs); SD of the seed means {sd_means:.4f}; "
                               f"{changed}/{len(names)} songs changed; spec {os.path.basename(a.spec)}",
                        "date": datetime.date.today().isoformat(), "objective": spec["objective"]}
    if a.dry:
        print(yaml.safe_dump({song_set: entries}, sort_keys=False, allow_unicode=True))
        return
    write_noise(song_set, entries)
    print(f"written: {tune.NOISE_FILE} ({song_set}: {', '.join(entries)})")


def write_noise(song_set: str, entries: dict, path: str | None = None) -> None:
    """Put each measurement into tune/noise.yaml: an engine holds a list, one entry per objective; the
    entry for this objective is replaced, the others are kept. The header comment block is kept."""
    path = path or tune.NOISE_FILE
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.splitlines(keepends=True)
    header = "".join(l for l in _leading_comments(lines))
    data = yaml.safe_load(text) or {}
    table = data.setdefault(song_set, {})
    for key, e in entries.items():
        old = table.get(key) or []
        old = old if isinstance(old, list) else [old]
        table[key] = [o for o in old if o.get("objective") != e["objective"]] + [e]

    class NoAlias(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + yaml.dump(data, Dumper=NoAlias, sort_keys=False, allow_unicode=True, width=110))


def _leading_comments(lines):
    for l in lines:
        if l.startswith("#") or not l.strip():
            yield l
        else:
            return


def _load(path: str) -> dict:
    done: dict = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.setdefault((r["song"], int(r["seed"])), {})[r["metric"]] = float(r["value"])
    return done


def _append(path: str, song: str, seed: int, m: dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["song", "seed", "metric", "value"])
        w.writerows([song, seed, k, v] for k, v in m.items())


if __name__ == "__main__":
    main()
