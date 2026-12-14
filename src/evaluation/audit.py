"""Which reference charts can be trusted: a chart that covers only part of the audio (another edit of the song),
long sung stretches the chart has and our charts never have (scat, backing vocals, a missed verse), or the
reverse. Read from our newest stored chart per song (any configuration), so it costs no run.

    us songs --audit            results/audit/<time>.md and .csv; nothing is relabelled

Per song:
  ours_outside   share of our note time where the chart has no singing nearby (chart covers part of the audio)
  chart_missed   share of the chart's note time in stretches of >= missed_s where we have no note at all
  longest_missed the longest such stretch, s
  audio_cover    the chart's span (first to last note) / the audio's length
  offset         how late our notes sit against the chart overall (best_offset_ms, median over every stored run
                 of the song): far from 0 in every configuration = the chart's #GAP or another edit of the audio
  ref_fit        how well the chart's notes fit our pitch track of its vocal (pitch step, from runs with
                 --steps; median over runs): low = bad timing, another version, or a voice the tracker loses
Charts with #START/#END are judged on the played part only (as the metrics do since 2026-12-10).
Thresholds: experiments.yaml audit:. Protected splits (holdout, test) are listed by these coverage numbers only, never by a score. Relabel by hand:
us songs --label hard "Artist - Title" --note "why".
"""

from __future__ import annotations

import datetime
import os

import numpy as np

from evaluation import usdx

DEFAULTS = {"near_s": 4.0, "pad_s": 1.5, "missed_s": 8.0, "flag_outside": 0.15, "flag_missed": 0.15,
            "flag_ref_fit": 0.5, "flag_offset_ms": 200.0, "wide_s": 20.0, "words_ok": 0.6}  # experiments.yaml audit:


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


def wide_fit(ref: usdx.Song, t, m, wide_s: float, hop: float = 0.05) -> tuple[float, int, float]:
    """The reference fit (voiced frames on the chart's pitched notes within one semitone, octaves folded) at the
    best key shift (-5..+6 semitones) and start shift (within +-wide_s, hop s): (fit, semitones, seconds).
    ref_fit searches +-1.2 s in the chart's own key; a chart of another version fits only further away."""
    import numpy as np
    t, m = np.asarray(t, float), np.asarray(m, float)
    keep = ~np.isnan(m)
    t, m = t[keep], m[keep]
    step = max(1, int(round(hop / max(1e-3, float(np.median(np.diff(t))) if t.size > 1 else hop))))
    t, m = t[::step], m[::step]                      # one frame per hop is enough to compare
    if t.size < 50:
        return float("nan"), 0, 0.0
    end = max((n.end for n in ref.notes), default=0.0) + wide_s + 1.0
    grid = np.full(int(end / hop) + 1, np.nan)
    for n in ref.notes:
        if n.pitched:
            grid[int(n.start / hop): max(int(n.start / hop) + 1, int(n.end / hop))] = n.pitch
    idx = np.round(t / hop).astype(int)
    best = (-1.0, float("nan"), 0, 0.0)
    for s_ in range(-int(wide_s / hop), int(wide_s / hop) + 1):
        j = idx - s_
        ok = (j >= 0) & (j < grid.size)
        target = np.full(idx.size, np.nan)
        target[ok] = grid[j[ok]]
        inside = ~np.isnan(target)
        if inside.sum() < 50:
            continue
        d = (m[inside] - target[inside]) % 12
        for k in range(-5, 7):
            dk = (d - k) % 12
            dist = np.minimum(dk, 12 - dk)
            exact = float(np.mean(dist <= 0.5)) * inside.sum()   # chooses the shift (the nearest semitone)
            if exact > best[0]:
                best = (exact, float(np.mean(dist <= 1)), k, s_ * hop)
    return best[1], best[2], best[3]


def diagnose(fit: float | None, wide: tuple | None, words: float | None, p: dict) -> str:
    """exclude (the chart belongs to another version of the audio) or hard (our tracker loses the voice)."""
    if fit is None or fit >= p["flag_ref_fit"]:
        return ""
    if wide and wide[0] == wide[0] and wide[0] >= p["flag_ref_fit"] and (wide[1] != 0 or abs(wide[2]) > 1.2):
        what = ([f"{wide[1]:+d} semitones"] if wide[1] else []) + ([f"{wide[2]:+.1f} s"] if abs(wide[2]) > 1.2 else [])
        return f"exclude: fits {wide[0]:.2f} at {', '.join(what)} (another version)"
    if words is not None and words >= p["words_ok"]:
        return f"hard: no shift helps but the words land (words_timing {words:.2f}): the tracker loses the voice"
    return "exclude: no shift helps and the words miss too (another version, other tempo)" if words is not None \
        else "exclude?: no shift helps (no words_timing stored)"


def run(plan: dict, only: list[str] | None = None) -> tuple[str, list[dict]]:
    """only: these songs (us songs --audit --pick-file), every row listed, not only the flagged ones."""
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
    fit_keys = (_table(root, "steps", ["song", "gt_sha", "key", "metric"]).query("metric == 'ref_fit'")
                .groupby(["song", "gt_sha"]).key.last().to_dict() if len(steps) else {})
    metrics = _table(root, "metrics", ["song", "gt_sha", "metric", "value"])
    offsets = (metrics[metrics.metric == "best_offset_ms"].groupby(["song", "gt_sha"]).value.median().to_dict()
               if len(metrics) else {})
    words = (metrics[metrics.metric == "words_timing"].groupby(["song", "gt_sha"]).value.median().to_dict()
             if len(metrics) else {})
    rows = []
    if len(charts):
        shas = {name: s.gt_sha() for name, s in known.items()}
        charts = charts[charts.chart.notna() & (charts.chart != "")]
        charts = charts[[shas.get(n) == g for n, g in zip(charts.song, charts.gt_sha)]]   # the chart file as it is now
        if only is not None:
            charts = charts[charts.song.isin(set(only))]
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
            c["words_timing"] = words.get((s.name, s.gt_sha()))
            c["offset_ms"] = offsets.get((s.name, s.gt_sha()))
            c["wide"], c["diagnosis"] = None, ""
            off = c["offset_ms"] is not None and abs(c["offset_ms"]) >= p["flag_offset_ms"]
            if off:
                c["diagnosis"] = (f"offset: ours sit {c['offset_ms']:+.0f} ms against the chart in every run "
                                  "(its #GAP, or another edit of the audio)")
            if c["ref_fit"] is not None and c["ref_fit"] < p["flag_ref_fit"]:
                from evaluation.store import read_views
                views = read_views(root, s.name, s.gt_sha(), fit_keys.get((s.name, s.gt_sha()), "")) or []
                curve = next((v["data"] for v in views if v.get("artifact") == "pitch" and v.get("data")), None)
                if curve:
                    c["wide"] = wide_fit(usdx.read(s.txt), curve["t"], [np.nan if x is None else x for x in curve["m"]],
                                         p["wide_s"])
                c["diagnosis"] = "; ".join(x for x in (c["diagnosis"], diagnose(c["ref_fit"], c["wide"], c["words_timing"], p)) if x)
            flag = (off or c["ours_outside"] > p["flag_outside"] or c["chart_missed"] > p["flag_missed"]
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
             f"{p['flag_missed']}, ref_fit < {p['flag_ref_fit']} or |offset| >= {p['flag_offset_ms']:.0f} ms.",
             "Relabel by hand: `us songs --label hard \"Artist - Title\" --note \"why\"` (or exclude).", "",
             "| song | split | offset ms | ref_fit | ours_outside | chart_missed | longest_missed s | audio_cover | diagnosis |",
             "|---|---|---|---|---|---|---|---|---|"]
    if only is not None:
        missing = sorted(set(only) - {x["song"] for x in rows})
        lines[2] = f"{len(rows)} of {len(only)} listed songs with a stored chart; " + lines[2].split("; ", 1)[1]
        if missing:
            lines[4:4] = [f"Not measured yet ({len(missing)}): " + ", ".join(missing), ""]
    for x in rows:
        if x["flag"] or only is not None:
            cov = f"{x['audio_cover']:.2f}" if x["audio_cover"] else "–"
            fit = f"{x['ref_fit']:.2f}" if x["ref_fit"] is not None else "–"
            ofs = f"{x['offset_ms']:+.0f}" if x["offset_ms"] is not None else "–"
            lines.append(f"| {x['song']} | {x['split']} | {ofs} | {fit} | {x['ours_outside']:.2f} | {x['chart_missed']:.2f} | "
                         f"{x['longest_missed']:.0f} | {cov} | {x['diagnosis']} |")
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return stem + ".md", rows
