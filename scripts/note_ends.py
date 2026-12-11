"""Where our note ends sit against the hand-made chart's, and whether the objective pays for long notes.

    python scripts/note_ends.py results/reports/<experiment>/<time> [--label current] [--shifts ...] [--where all|pauses]

Part 1, by context: every chart note is paired with the our note that overlaps it most (one each way); the
end error (ours - chart, ms) is split by what follows the chart note: the next chart note touching (gap
under --touch s), a short gap, a pause, the line's end. Also what the chart leaves there: its gap to the
next note (a breath the charter leaves before the next syllable).
Part 2, counterfactual: our charts with every note end moved by each shift (never past the next note,
never shorter than 20 ms), scored again: if shorter ends lose objective while they cut the end error,
the objective rewards long notes. --where pauses moves only the ends before one of our own pauses (our
next note at least --pause s later, or the next line): what a step could do without the chart. Played
window as in the metrics. Markdown on stdout.
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

CONTEXTS = ("touching", "short gap", "pause", "line end")


def context(gt_notes, i: int, touch: float, pause: float) -> tuple[str, float]:
    n = gt_notes[i]
    if i + 1 >= len(gt_notes) or gt_notes[i + 1].line_start:
        return "line end", (gt_notes[i + 1].start - n.end) if i + 1 < len(gt_notes) else float("nan")
    gap = gt_notes[i + 1].start - n.end
    return ("touching" if gap < touch else "short gap" if gap < pause else "pause"), gap


def shift_some(song, d: float, pause: float, min_len: float = 0.02):
    """Every note's end before one of its own pauses (next note >= pause later, or a new line) moved by d."""
    ns = song.notes
    for i, n in enumerate(ns):
        last = i + 1 >= len(ns)
        if not (last or ns[i + 1].line_start or ns[i + 1].start - n.end >= pause):
            continue
        end = max(n.end + d, n.start + min_len)
        if not last:
            end = min(end, max(n.start + min_len, ns[i + 1].start))
        n.end = end
    return song


def pairs(gt_notes, ours) -> list[tuple[int, object]]:
    """(chart note index, our note) for chart notes whose most-overlapping note of ours also overlaps them most."""
    def best(a, cands):
        top, ov = None, 0.0
        for c in cands:
            o = min(a.end, c.end) - max(a.start, c.start)
            if o > ov:
                top, ov = c, o
        return top
    out = []
    for i, g in enumerate(gt_notes):
        near = [o for o in ours if o.end > g.start - 1 and o.start < g.end + 1]
        o = best(g, near)
        if o is not None and best(o, [x for x in gt_notes if x.end > o.start - 1 and x.start < o.end + 1]) is g:
            out.append((i, o))
    return out


def main() -> None:
    from evaluation import labels, usdx
    from evaluation import plan as plan_mod
    from evaluation.engine import chart_metrics
    from evaluation.report import objective
    from evaluation.review import _parse
    from evaluation.store import Store
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--label", default="current")
    ap.add_argument("--shifts", default="-0.2,-0.15,-0.1,-0.05,0,0.05")
    ap.add_argument("--touch", type=float, default=0.03, help="gap below this (s): the next note touches")
    ap.add_argument("--pause", type=float, default=0.3, help="gap from this (s): a pause")
    ap.add_argument("--where", choices=("all", "pauses"), default="all", help="pauses: only ends before our own pauses")
    a = ap.parse_args()
    plan = plan_mod.load()
    cat, _ = labels.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    store = Store(plan["evaluation"]["results"])
    spec = plan["objective"]
    shifts = [float(x) for x in a.shifts.split(",")]
    with open(os.path.join(a.report, "jobs.csv"), encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if r["label"] == a.label and r["key"]]
    err = {c: [] for c in CONTEXTS}
    gaps = {c: [] for c in CONTEXTS}
    start_err = []
    rows = []
    for j in jobs:
        s = known.get(j["song"])
        c = store.chart(s.name, s.gt_sha(), j["key"]) if s else None
        if c is None:
            continue
        ref, ours = usdx.read(s.txt), _parse(c)
        w = usdx.played_window(ref)
        if w is not None:
            ref, ours = usdx.crop(ref, w), usdx.crop(ours, w)
        g = [n for n in ref.notes if n.kind != "freestyle"]
        for i, o in pairs(g, ours.notes):
            ctx, gap = context(g, i, a.touch, a.pause)
            err[ctx].append((o.end - g[i].end) * 1000)
            if gap == gap:
                gaps[ctx].append(gap * 1000)
            start_err.append((o.start - g[i].start) * 1000)
        for d in shifts:
            if a.where == "all":
                tf = lambda song, d=d: usdx.shift_ends(song, d)                     # noqa: E731
            else:
                tf = lambda song, d=d: shift_some(song, d, a.pause)                 # noqa: E731
            m = chart_metrics(ref, c, transform=tf, params=plan.get("metrics"))
            rows.append({"song": s.name, "shift": d, **m})
    print(f"# Note ends ({len(jobs)} songs, label {a.label})\n")
    print(f"start error, median: {statistics.median(start_err):+.0f} ms (for comparison)\n")
    print("| after the chart note | notes | end error median ms | IQR ms | chart's gap to the next note, median ms |")
    print("|---|---|---|---|---|")
    for c in CONTEXTS:
        e = sorted(err[c])
        if not e:
            continue
        q1, q3 = e[len(e) // 4], e[3 * len(e) // 4]
        gm = f"{statistics.median(gaps[c]):.0f}" if gaps[c] else "-"
        print(f"| {c} | {len(e)} | {statistics.median(e):+.0f} | {q1:+.0f} .. {q3:+.0f} | {gm} |")
    df = pd.DataFrame(rows)
    df["objective"] = objective(df, spec)
    cols = ["objective"] + list(spec["sum"]) + ["usdx_medium_f1", "time_ratio", "note_score", "note_score_end",
                                                 "end_bias_ms", "end_mae_ms"]
    cols = [k for k in dict.fromkeys(cols) if k in df]
    base = df[df["shift"] == 0].set_index("song")
    what = "Every end" if a.where == "all" else f"Ends before our own pauses (>= {a.pause} s, line ends)"
    print(f"\n## {what} moved (paired difference to unmoved, mean over songs)\n")
    print("| shift s | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for d in shifts:
        cur = df[df["shift"] == d].set_index("song")
        diff = (cur[cols] - base[cols]).mean()
        print(f"| {d:+.2f} | " + " | ".join(f"{diff[k]:+.4f}" if abs(diff[k]) < 10 else f"{diff[k]:+.0f}" for k in cols) + " |")


if __name__ == "__main__":
    main()
