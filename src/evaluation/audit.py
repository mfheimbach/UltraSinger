"""Which reference charts can be trusted: a chart that covers only part of the audio (another edit of the song),
long sung stretches the chart has and our charts never have (scat, backing vocals, a missed verse), or the
reverse. Read from our newest stored chart per song (any configuration), so it costs no run.

    us songs --audit            results/audit/<time>.md and .csv; nothing is relabelled

Per song:
  ours_outside   share of our note time where the chart has no singing nearby (chart covers part of the audio)
  chart_missed   share of the chart's note time in stretches of >= missed_s where we have no note at all
  longest_missed the longest such stretch, s
  audio_cover    the chart's span (first to last note) / the audio's length
  ref_fit        how well the chart's notes fit our pitch track of its vocal (pitch step, from runs with
                 --steps; median over runs): low = bad timing, another version, or a voice the tracker loses
Charts with #START/#END are judged on the played part only (as the metrics do since 2026-12-10).
Thresholds: experiments.yaml audit:. Protected splits (holdout, test) are listed by these coverage numbers only, never by a score. Relabel by hand:
us songs --label hard "Artist - Title" --note "why".
"""

from __future__ import annotations

import datetime
import os

from evaluation import usdx

DEFAULTS = {"near_s": 4.0, "pad_s": 1.5, "missed_s": 8.0, "flag_outside": 0.15, "flag_missed": 0.15,
            "flag_ref_fit": 0.5}  # experiments.yaml audit:


def stretches(notes, near: float, pad: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for n in sorted(notes, key=lambda n: n.start):
        if out and n.start - out[-1][1] < near:
            out[-1][1] = max(out[-1][1], n.end)
        else:
            out.append([n.start, n.end])
    return [(a - pad, b + pad) for a, b in out]


def _inside(t0: float, t1: float, spans) -> float:
    return sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in spans)


def coverage(ref: usdx.Song, ours: usdx.Song, audio_s: float | None = None, p: dict | None = None) -> dict:
    p = {**DEFAULTS, **(p or {})}
    ref_sp = stretches(ref.notes, p["near_s"], p["pad_s"])
    total = sum(n.end - n.start for n in ours.notes) or 1e-9
    outside = sum((n.end - n.start) - _inside(n.start, n.end, ref_sp) for n in ours.notes) / total
    ours_sp = stretches(ours.notes, near=0.0, pad=0.0)
    missed, longest = 0.0, 0.0
    for a, b in stretches(ref.notes, p["near_s"], 0.0):
        gaps, t = [], a                             # parts of this chart stretch without any of our notes
        for x, y in ours_sp:
            if y <= a or x >= b:
                continue
            if x > t:
                gaps.append((t, x))
            t = max(t, y)
        if t < b:
            gaps.append((t, b))
        for g0, g1 in gaps:
            if g1 - g0 >= p["missed_s"]:
                longest = max(longest, g1 - g0)
                missed += sum(max(0.0, min(g1, n.end) - max(g0, n.start)) for n in ref.notes)
    ref_total = sum(n.end - n.start for n in ref.notes) or 1e-9
    span = (max(n.end for n in ref.notes) - min(n.start for n in ref.notes)) if ref.notes else 0.0
    return {"ours_outside": outside, "chart_missed": missed / ref_total, "longest_missed": longest,
            "audio_cover": span / audio_s if audio_s else None}


def run(plan: dict) -> tuple[str, list[dict]]:
    import pandas as pd

    from evaluation import labels
    from evaluation.review import _parse
    from evaluation.songs import _audio_seconds
    from evaluation.steps_report import _table
    root = plan["evaluation"]["results"]
    p = {**DEFAULTS, **(plan.get("audit") or {})}
    cat, doc = labels.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    charts = _table(root, "charts", ["song", "gt_sha", "chart", "created"])
    steps = _table(root, "steps", ["song", "gt_sha", "metric", "value"])
    fits = (steps[steps.metric == "ref_fit"].groupby(["song", "gt_sha"]).value.median().to_dict()
            if len(steps) else {})
    rows = []
    if len(charts):
        newest = charts.sort_values("created").groupby("song").tail(1)
        for r in newest.itertuples():
            s = known.get(r.song)
            if s is None or r.gt_sha != s.gt_sha() or not r.chart:
                continue
            ref = usdx.read(s.txt)
            if not ref.notes:
                continue
            ours, w = _parse(r.chart), usdx.played_window(ref)
            if w is not None:                       # only the played part counts, as in the metrics
                ref, ours = usdx.crop(ref, w), usdx.crop(ours, w)
            c = coverage(ref, ours, _audio_seconds(ref.audio_path()) if ref.audio_path() else None, p)
            split = doc["songs"].get(s.name, {}).get("split", "?")
            c["ref_fit"] = fits.get((s.name, s.gt_sha()))
            flag = (c["ours_outside"] > p["flag_outside"] or c["chart_missed"] > p["flag_missed"]
                    or (c["ref_fit"] is not None and c["ref_fit"] < p["flag_ref_fit"]))
            rows.append({"song": s.name, "split": split, "flag": flag, **c})
    rows.sort(key=lambda x: (-x["flag"], x["ref_fit"] if x["ref_fit"] is not None else 1.0,
                             -max(x["ours_outside"], x["chart_missed"])))
    out_dir = os.path.join(root, "audit")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    pd.DataFrame(rows).to_csv(stem + ".csv", index=False)
    lines = ["# Reference audit", "",
             f"{len(rows)} songs with a stored chart; flagged: ours_outside > {p['flag_outside']}, chart_missed > "
             f"{p['flag_missed']} or ref_fit < {p['flag_ref_fit']}.",
             "Relabel by hand: `us songs --label hard \"Artist - Title\" --note \"why\"` (or exclude).", "",
             "| song | split | ref_fit | ours_outside | chart_missed | longest_missed s | audio_cover |",
             "|---|---|---|---|---|---|---|"]
    for x in rows:
        if x["flag"]:
            cov = f"{x['audio_cover']:.2f}" if x["audio_cover"] else "–"
            fit = f"{x['ref_fit']:.2f}" if x["ref_fit"] is not None else "–"
            lines.append(f"| {x['song']} | {x['split']} | {fit} | {x['ours_outside']:.2f} | {x['chart_missed']:.2f} | "
                         f"{x['longest_missed']:.0f} | {cov} |")
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return stem + ".md", rows
