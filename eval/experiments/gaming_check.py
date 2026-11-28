"""Is the tuned gain real or metric gaming? Score songs under the tuned config (current best), the
start config (values before the 2026-11-28 tuning) and single reversions, with ALL metrics.

    .venv/bin/python eval/experiments/gaming_check.py tune/staged_singstar_v2.yaml [--set holdout]
(the spec decides the `objective` column: v2 = COnPOff-based)

Reading the holdout here is diagnosis, not selection: nothing is tuned on it.
Outputs tune/out/gaming_check/per_song.csv (song x config x metric) and summary.md: per config the
paired mean difference to `tuned` with a bootstrap 95% CI.

Gaming signatures to look for:
- recall-type metrics up (usdx_medium, usdx_hard, voicing_recall) while precision-type ones fall
  (usdx_medium_precision, voicing_precision): notes longer than the chart
- time_ratio (our sung time / chart sung time) rising above 1
- end_extension curve: objective keeps rising with longer ends while end_score / precision fall
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "src")]
import tune  # noqa: E402
from run_eval import discover  # noqa: E402

# values in best.yaml before the 2026-11-28 tuning (commit 4953f9c changed them)
OLD = {
    "prep": ["prepare.denoise=true", "prepare.mute_silence=true"],
    "pitch": ["notes.from_pitch.method=chroma_mode", "notes.from_pitch.conf_threshold=0.4",
              "notes.from_pitch.edge_trim=0.0", "notes.from_pitch.fmax=20000.0"],
    "key": ["notes.quantize_key.enabled=true"],
    "merge": ["notes.merge.breath_pause_sixteenths=1.0"],
    "snap": ["notes.snap_edges.max_shift=0.5", "notes.snap_edges.conf=0.1", "notes.snap_edges.min_gap=0.03",
             "notes.snap_edges.min_len=0.05"],
    "calib": ["notes.calibrate.offset=-0.07", "notes.calibrate.end_extension=0.06", "notes.calibrate.min_len=0.01"],
    "lines": ["notes.line_breaks.intercept=1.355", "notes.line_breaks.w_pause=0.688", "notes.line_breaks.w_punct=0.248",
              "notes.line_breaks.chars_mean=23.0", "notes.line_breaks.chars_sd=9.0", "notes.line_breaks.dur_median=1.9",
              "notes.line_breaks.dur_log_sd=0.57", "notes.line_breaks.prior_weight=1.0", "notes.line_breaks.max_words=16",
              "notes.line_breaks.pause_floor=0.02", "notes.line_breaks.prob_floor=0.001"],
}

CONFIGS = {
    "tuned": [],
    "start": sum(OLD.values(), []),
    "prep_old": OLD["prep"],
    "pitch_old": OLD["pitch"],
    "key_on": OLD["key"],
    "merge_old": OLD["merge"],
    "snap_old": OLD["snap"],
    "offset_old": ["notes.calibrate.offset=-0.07"],
    "minlen_old": ["notes.calibrate.min_len=0.01"],
    "lines_old": OLD["lines"],
    # end extension curve (tuned: 0.093; old: 0.06)
    **{f"end_ext_{v:.2f}": [f"notes.calibrate.end_extension={v}"] for v in (-0.06, -0.03, 0.0, 0.03, 0.06, 0.15, 0.25)},
}

METRICS = ["objective", "conpoff_f1", "conp_f1", "con_f1", "off_f1", "usdx_medium", "usdx_medium_precision", "usdx_medium_f1", "usdx_hard", "voicing_recall",
           "voicing_precision", "time_ratio", "start_score", "end_score", "line_f1", "lyrics_acc",
           "note_count_ratio", "onset_f1_50ms", "best_offset_ms"]
BOOT = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--set", choices=["holdout", "train"], default="holdout")
    ap.add_argument("--work", default="eval_work_ng")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N songs only (a quick test)")
    a = ap.parse_args()
    os.chdir(ROOT)
    with open(a.spec, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    tune.DEVICE = a.device
    songs = discover(spec["data"][a.set], None)[: a.limit]
    ev = tune.Evaluator(spec, a.work, songs)
    out_dir = os.path.join("tune", "out", "gaming_check")
    os.makedirs(out_dir, exist_ok=True)

    rows = []   # (song, config, metric, value)
    for i, (name, _) in enumerate(songs, 1):
        for cfg, ov in CONFIGS.items():
            ev.base_overrides = list(spec.get("overrides") or []) + ov
            d = _all_metrics(ev, name)
            for k in METRICS:
                v = d.get(k)
                rows.append((name, cfg, k, float(v) if v is not None else float("nan")))
        print(f"[{i}/{len(songs)}] {name}", flush=True)

    with open(os.path.join(out_dir, "per_song.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["song", "config", "metric", "value"])
        w.writerows(rows)

    table = {(s, c, k): v for s, c, k, v in rows}
    names = [n for n, _ in songs]
    rng = np.random.default_rng(0)
    lines = [f"# Gaming check ({a.set}, {len(names)} songs)", "",
             "Paired difference config − tuned, mean over songs, bootstrap 95% CI. "
             "time_ratio = our sung time / chart sung time (voicing recall / precision).", ""]
    lines.append("| config | " + " | ".join(METRICS) + " |")
    lines.append("|---|" + "---|" * len(METRICS))
    tuned_means = [np.nanmean([table[(n, "tuned", k)] for n in names]) for k in METRICS]
    lines.append("| tuned (mean) | " + " | ".join(f"{m:.4f}" for m in tuned_means) + " |")
    for cfg in CONFIGS:
        if cfg == "tuned":
            continue
        cells = []
        for k in METRICS:
            diff = np.array([table[(n, cfg, k)] - table[(n, "tuned", k)] for n in names])
            diff = diff[~np.isnan(diff)]
            if diff.size == 0:
                cells.append("–")
                continue
            boots = rng.choice(diff, (BOOT, diff.size)).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            cells.append(f"{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir}/per_song.csv, {out_dir}/summary.md")


def _all_metrics(ev: tune.Evaluator, name: str) -> dict:
    """Every metric of metrics.evaluate for this song under ev.base_overrides, plus the objective and the
    sung-time ratio (the evaluator keeps only the objective's metrics, so evaluate() is wrapped here)."""
    import metrics
    full = {}
    orig = metrics.evaluate

    def capture(gt, pred):
        res = orig(gt, pred)
        full.update(res)
        return res
    metrics.evaluate = capture
    try:
        d = ev.score(name, (), [], tune._write_index(ev, name))
    finally:
        metrics.evaluate = orig
    full["objective"] = ev.song_objective(d)
    r, p = full.get("voicing_recall"), full.get("voicing_precision")
    full["time_ratio"] = r / p if r is not None and p else float("nan")
    return full


if __name__ == "__main__":
    main()
