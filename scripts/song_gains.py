"""Which songs gain from a configuration, and could it be switched on per song?

    python scripts/song_gains.py gaps_fresh                 # newest full report of that experiment
    python scripts/song_gains.py results/reports/X/TIME --ref current

Per song: the objective gain of every configuration over the reference, next to
  * features of OUR chart (the reference's output): usable to switch a step on per song, since they need no chart;
  * features that need the hand-made chart: they explain, but cannot select.
Then the Spearman correlation of each feature with each configuration's gain, and for the usable features a
leave-one-song-out check of a one-threshold rule ("on where feature >= t" or "<= t"): the threshold and direction
are picked on the other songs, so the reported gain is not fitted to the song it is scored on.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from word_slots import report_dir  # noqa: E402

TOUCH = 0.05   # s; a gap below this counts as notes touching (the word_slots.py gap table uses the same edge)


def chart_features(song, prefix: str) -> dict:
    """Timing features of one chart (ours or the hand-made one)."""
    notes = sorted(song.notes, key=lambda n: n.start)
    if len(notes) < 2:
        return {}
    gaps = [b.start - a.end for a, b in zip(notes, notes[1:])]
    small = [g for g in gaps if g < 0.3]
    span = (notes[-1].end - notes[0].start) / 60.0 or 1.0
    return {f"{prefix}bpm": float(song.headers.get("BPM", "0").replace(",", ".") or 0),
            f"{prefix}notes_per_min": len(notes) / span,
            f"{prefix}note_len_median": statistics.median(n.end - n.start for n in notes),
            f"{prefix}touching": sum(g < TOUCH for g in gaps) / len(gaps),
            f"{prefix}small_gap_median": statistics.median(small) if small else float("nan")}


def spearman(x: pd.Series, y: pd.Series) -> float:
    ok = x.notna() & y.notna()
    if ok.sum() < 5 or x[ok].nunique() < 2:
        return float("nan")
    return float(x[ok].rank().corr(y[ok].rank()))


def rule_gain(f: np.ndarray, g: np.ndarray) -> tuple[float, float, int]:
    """Best one-threshold rule on these songs: (mean gain over all songs, threshold, direction +1 '>=' / -1 '<=')."""
    best = (0.0, float("inf"), 1)                    # off everywhere: gain 0
    for t in np.unique(f):
        for d in (1, -1):
            on = f >= t if d == 1 else f <= t
            m = float(np.where(on, g, 0.0).mean())
            if m > best[0]:
                best = (m, float(t), d)
    return best


def loo(f: np.ndarray, g: np.ndarray) -> float:
    """Leave one song out: the rule picked on the others decides the left-out song. Mean gain over songs."""
    out = []
    for i in range(len(f)):
        keep = np.arange(len(f)) != i
        _, t, d = rule_gain(f[keep], g[keep])
        on = (f[i] >= t) if d == 1 else (f[i] <= t)
        out.append(g[i] if on else 0.0)
    return float(np.mean(out))


def main() -> None:
    from evaluation import labels, metrics, report, usdx
    from evaluation import plan as plan_mod
    from evaluation.store import Store
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--ref", default="current")
    ap.add_argument("--top", type=int, default=8, help="songs shown at each end of the gain list")
    a = ap.parse_args()
    plan = plan_mod.load()
    a.report = report_dir(a.report, plan["evaluation"]["results"])
    cat, _ = labels.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    store = Store(plan["evaluation"]["results"])
    version = metrics.version(plan.get("metrics"))
    with open(os.path.join(a.report, "jobs.csv"), encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if r["key"]]

    rows, feats = [], {}
    for j in jobs:
        s = known.get(j["song"])
        if not s:
            continue
        vals = store.metric_values(s.name, s.gt_sha(), j["key"], version)
        if not vals:
            continue
        rows += [{"song": s.name, "label": j["label"], "metric": m, "value": v} for m, v in vals.items()]
        if j["label"] == a.ref and s.name not in feats:
            ft = {"language": s.language or "", "edition": s.edition or ""}
            text = store.chart(s.name, s.gt_sha(), j["key"])
            if text:
                with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as t:
                    t.write(text)
                try:
                    ft.update(chart_features(usdx.read(t.name), "ours_"))
                finally:
                    os.unlink(t.name)
            ft.update(chart_features(usdx.read(s.txt), "chart_"))
            for m in ("end_bias_ms", "start_bias_ms", "duration_bias_ms", "time_ratio", "best_offset_ms",
                      "usdx_medium_precision", "usdx_medium", "voicing_precision", "objective"):
                if m in vals:
                    ft["ref_" + m] = vals[m]
            feats[s.name] = ft
    if not rows:
        raise SystemExit(f"no stored metrics for {a.report} (metrics version {version})")
    w = report.with_objective(pd.DataFrame(rows), plan["objective"])
    obj = w.pivot_table(index="song", columns="label", values="objective")
    if a.ref not in obj:
        raise SystemExit(f"reference {a.ref!r} not in {list(obj.columns)}")
    others = [c for c in obj.columns if c != a.ref]
    gain = obj[others].sub(obj[a.ref], axis=0).dropna()
    F = pd.DataFrame.from_dict(feats, orient="index").reindex(gain.index)
    F["ref_objective"] = obj[a.ref].reindex(gain.index)

    print(f"# Per-song gains over {a.ref} ({len(gain)} songs, {os.path.relpath(a.report)})\n")
    print("| configuration | mean gain | songs ahead | best song | worst song | per-song oracle |")
    print("|---|---|---|---|---|---|")
    for c in others:
        g = gain[c]
        print(f"| {c} | {g.mean():+.4f} | {(g > 0).sum()}/{len(g)} | {g.max():+.4f} | {g.min():+.4f} | "
              f"{g.clip(lower=0).mean():+.4f} |")
    print("\n(per-song oracle: switched on exactly where it gains; the ceiling of any selection, not reachable)\n")

    c0 = others[0]
    order = gain[c0].sort_values(ascending=False)
    shown = list(order.index[:a.top]) + (["..."] if len(order) > 2 * a.top else []) + list(order.index[-a.top:])
    cols = [c for c in ("language", "ours_bpm", "ours_touching", "ours_note_len_median", "chart_small_gap_median",
                        "ref_end_bias_ms", "ref_best_offset_ms") if c in F]
    print(f"## Songs by gain of {c0}\n")
    print("| song | " + " | ".join(others) + " | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * (len(others) + len(cols)))
    for name in dict.fromkeys(shown):
        if name == "...":
            print("| ... |" + " |" * (len(others) + len(cols)))
            continue
        cells = [f"{gain.loc[name, c]:+.4f}" for c in others]
        for c in cols:
            v = F.loc[name, c]
            cells.append(v if isinstance(v, str) else f"{v:.3g}")
        print(f"| {name} | " + " | ".join(cells) + " |")

    num = [c for c in F.columns if pd.api.types.is_numeric_dtype(F[c])]
    print("\n## Spearman correlation of each feature with the gain\n")
    print("Usable = from our own chart (no hand-made chart needed); explains = needs the hand-made chart.\n")
    print("| feature | kind | " + " | ".join(others) + " |")
    print("|---|---|" + "---|" * len(others))
    for c in sorted(num, key=lambda c: -abs(spearman(F[c], gain[c0]) if not np.isnan(spearman(F[c], gain[c0])) else 0)):
        kind = "usable" if c.startswith("ours_") else "explains"
        print(f"| {c} | {kind} | " + " | ".join(f"{spearman(F[c], gain[o]):+.2f}" for o in others) + " |")
    for col in ("language", "edition"):
        if col in F:
            print(f"\n## Mean gain by {col}\n")
            t = gain.groupby(F[col]).agg(["mean", "count"])
            print("| " + col + " | songs | " + " | ".join(others) + " |")
            print("|---|---|" + "---|" * len(others))
            for k in t.index:
                print(f"| {k or '-'} | {int(t.loc[k, (c0, 'count')])} | "
                      + " | ".join(f"{t.loc[k, (o, 'mean')]:+.4f}" for o in others) + " |")

    usable = [c for c in num if c.startswith("ours_")]
    print("\n## Switched on per song by one threshold on one usable feature (leave one song out)\n")
    print("Mean gain over all songs when each song's on/off is decided by a rule picked on the other songs; "
          "0 = never on. With ~30 songs, a few thousandths are noise.\n")
    print("| feature | " + " | ".join(others) + " |")
    print("|---|" + "---|" * len(others))
    for c in usable:
        cells = []
        for o in others:
            ok = F[c].notna()
            cells.append(f"{loo(F[c][ok].to_numpy(float), gain[o][ok].to_numpy(float)):+.4f}")
        print(f"| {c} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
