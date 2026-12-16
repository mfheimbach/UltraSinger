"""Reference charts that sit off their audio as a whole: estimate the shift and move their #GAP.

    us songs --offsets            what would move (results/offsets/<time>.md); changes nothing
    us songs --offsets --apply    move the #GAP lines; the original files are kept under results/offsets/<time>/

The newest `us songs --refcheck` report decides every song it checked (chart unchanged since): its "offset" shift,
net of the tracker's own lag, moves the chart where at least min_offset_s (refcheck:). Songs it has not checked fall
back to our own notes: the median, over its newest stored charts (any configuration), of how late our notes sit
against the reference overall (metrics.frames.best_offset, searched over +-offset_search_s). It is moved only where
  * it is at least flag_offset_ms (smaller ones mix with our own timing errors),
  * the runs agree on it within offset_agree_ms (one number for the song, not a configuration's quirk),
  * the chart fits our pitch track of its vocal (ref_fit >= flag_ref_fit, or not measured). A low fit that a larger
    shift mends in the chart's own key (audit.wide_fit: fit >= flag_ref_fit at 0 semitones, within wide_s) is moved
    by that shift instead: another edit of the audio with a longer or shorter intro. Another key, or no shift that
    fits, is another version or a voice the tracker loses, which no shift mends (us songs --audit says which),
and the song is not excluded. A moved chart has a new content hash, so every stored run of it no longer counts and
the next run measures it again. Thresholds: experiments.yaml audit:.
"""

from __future__ import annotations

import datetime
import os
import re
import shutil

import numpy as np

from evaluation import usdx

DEFAULTS = {"flag_offset_ms": 200.0, "flag_ref_fit": 0.5, "offset_search_s": 3.0, "offset_runs": 5,
            "offset_agree_ms": 100.0, "wide_s": 20.0}   # experiments.yaml audit:
DEFAULTS_RC = {"min_offset_s": 0.2}   # experiments.yaml refcheck:
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def estimate(plan: dict) -> list[dict]:
    """Per song with stored charts: {song, split, path, offset_ms, spread_ms, runs, ref_fit, move, why}."""
    from evaluation import labels
    from evaluation.metrics.frames import best_offset
    from evaluation.review import _parse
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
    rows, checked = _from_refcheck(root, known, doc, {**DEFAULTS_RC, **(plan.get("refcheck") or {})})
    if len(charts):
        charts = charts[charts.chart.notna() & (charts.chart != "")]
    for name, grp in (charts.groupby("song") if len(charts) else []):
        s = known.get(name)
        if s is None or name in checked:           # the reference check decides: it is independent of our pipeline
            continue
        sha = s.gt_sha()
        mine = grp[grp.gt_sha == sha].sort_values("created").tail(int(p["offset_runs"]))
        if not len(mine):
            continue
        ref = usdx.read(s.txt)
        if not ref.notes:
            continue
        w = usdx.played_window(ref)
        vals = []
        for text in mine.chart:
            ours = _parse(text)
            r, o = (usdx.crop(ref, w), usdx.crop(ours, w)) if w is not None else (ref, ours)
            if r.notes and o.notes:
                vals.append(best_offset(r, o, max_shift=float(p["offset_search_s"])) * 1000.0)
        if not vals:
            continue
        split = doc["songs"].get(name, {}).get("split", "?")
        off, spread, fit = float(np.median(vals)), float(max(vals) - min(vals)), fits.get((name, sha))
        why = ("" if abs(off) >= p["flag_offset_ms"] else "small")
        source = "our notes"
        if not why and split == "exclude":
            why = "excluded"
        elif not why and spread > p["offset_agree_ms"]:
            why = f"runs disagree ({spread:.0f} ms)"
        elif not why and fit is not None and fit < p["flag_ref_fit"]:
            wide = _wide(root, s, fit_keys.get((name, sha)), p)
            if wide and wide[0] >= p["flag_ref_fit"] and wide[1] == 0 and abs(wide[2]) * 1000.0 >= p["flag_offset_ms"]:
                off, spread = wide[2] * 1000.0, 0.0            # the pitch track's shift: beyond the chart search
                why, source = "", f"pitch track (fit {wide[0]:.2f})"
            else:
                what = (f"; best {wide[0]:.2f} at {wide[1]:+d} semitones, {wide[2]:+.1f} s" if wide and wide[0] == wide[0]
                        else "")
                why = f"low fit {fit:.2f}{what}: another version or the tracker loses the voice (us songs --audit)"
        elif not why and abs(off) >= float(p["offset_search_s"]) * 1000.0 - 20.0:
            why = "at the edge of the search: further off than offset_search_s"
        rows.append({"song": name, "split": split, "path": s.txt, "offset_ms": off, "spread_ms": spread,
                     "runs": len(vals), "ref_fit": fit, "source": source, "move": not why, "why": why})
    rows.sort(key=lambda r: (not r["move"], r["why"] == "small", -abs(r["offset_ms"])))
    return rows


def _from_refcheck(root: str, known: dict, doc: dict, p: dict) -> tuple[list[dict], set]:
    """The newest `us songs --refcheck` report decides every song it checked whose chart is unchanged since: it does
    not depend on our pipeline. Its shift is taken net of the tracker's own lag (the median shift of the songs it
    found ok: a pitch tracker hears a sung note a little after the chart's syllable starts). Returns (rows to show,
    the songs it decided)."""
    import glob

    import pandas as pd
    files = sorted(glob.glob(os.path.join(root, "refcheck", "*.csv")))
    if not files:
        return [], set()
    rc = pd.read_csv(files[-1])
    stamp = os.path.getmtime(files[-1])
    verdict = rc.verdict.astype(str).str.split(":").str[0]
    lag = float(rc.offset_s[verdict == "ok"].median()) if (verdict == "ok").any() else 0.0
    out, checked = [], set()
    for r, v in zip(rc.itertuples(), verdict):
        s = known.get(r.song)
        if s is None or os.path.getmtime(s.txt) > stamp:
            continue
        checked.add(r.song)
        if v != "offset":
            continue
        net = float(r.offset_s) - lag
        split = doc["songs"].get(r.song, {}).get("split", "?")
        why = ("excluded" if split == "exclude" else
               f"small after the tracker's lag ({lag * 1000:+.0f} ms)" if abs(net) < p["min_offset_s"] else "")
        out.append({"song": r.song, "split": split, "path": s.txt, "offset_ms": net * 1000.0,
                    "spread_ms": float(r.drift_s) * 1000.0 if r.drift_s == r.drift_s else 0.0, "runs": 0,
                    "ref_fit": None, "source": f"refcheck (fit {r.fit:.2f} vs {r.fit_here:.2f} here)",
                    "move": not why, "why": why})
    return out, checked


def _wide(root: str, s, key: str | None, p: dict):
    """audit.wide_fit of the chart against the stored pitch track of a measured run: (fit, semitones, seconds)."""
    from evaluation.audit import wide_fit
    from evaluation.store import read_views
    if not key:
        return None
    views = read_views(root, s.name, s.gt_sha(), key) or []
    curve = next((v["data"] for v in views if v.get("artifact") == "pitch" and v.get("data")), None)
    if not curve:
        return None
    return wide_fit(usdx.read(s.txt), curve["t"], [np.nan if x is None else x for x in curve["m"]], float(p["wide_s"]))


def _decode(raw: bytes) -> tuple[str, str]:
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("cannot decode the chart")


def shift_gap(text: str, offset_ms: float) -> tuple[str, float, float]:
    """The chart text with #GAP moved by offset_ms (later for > 0); (text, old GAP, new GAP). Keeps the line endings
    and the number's style (decimals, comma or point); a chart without #GAP gets one after #BPM."""
    lines = text.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        m = re.match(r"(#GAP\s*:\s*)([-+]?\d+(?:[.,]\d+)?)(\s*)$", ln, re.I)
        if m:
            raw = m.group(2)
            old = float(raw.replace(",", "."))
            new = old + offset_ms
            if "," in raw or "." in raw:
                sep, dec = ("," if "," in raw else "."), len(re.split(r"[.,]", raw)[1])
                val = f"{new:.{dec}f}".replace(".", sep)
            else:
                val = str(int(round(new)))
            lines[i] = f"{m.group(1)}{val}{m.group(3)}"
            return "".join(lines), old, float(val.replace(",", "."))
    nl = next((ln[len(ln.rstrip("\r\n")):] for ln in lines if ln.endswith(("\n", "\r"))), "\n")
    at = next((i + 1 for i, ln in enumerate(lines) if re.match(r"#BPM\s*:", ln, re.I)), 0)
    new = int(round(offset_ms))
    lines.insert(at, f"#GAP:{new}{nl}")
    return "".join(lines), 0.0, float(new)


def run(plan: dict, apply: bool = False) -> tuple[str, list[dict]]:
    """The report (and with apply the moved charts, originals kept); returns (report path, rows)."""
    import pandas as pd
    rows = estimate(plan)
    root = plan["evaluation"]["results"]
    stem = os.path.join(root, "offsets", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    if apply:
        os.makedirs(stem, exist_ok=True)
        for r in rows:
            if not r["move"]:
                continue
            with open(r["path"], "rb") as f:
                raw = f.read()
            text, enc = _decode(raw)
            new, r["gap_old"], r["gap_new"] = shift_gap(text, r["offset_ms"])
            keep = os.path.join(stem, f"{len([x for x in rows if x.get('kept')]):03d} {r['song'][:80]}.txt")
            shutil.copy2(r["path"], keep)
            r["kept"] = keep
            with open(r["path"], "wb") as f:
                f.write(new.encode(enc))
    pd.DataFrame(rows).to_csv(stem + ".csv", index=False)
    moved = [r for r in rows if r["move"]]
    out = [f"# Reference offsets{' (applied)' if apply else ''}", "",
           f"{len(rows)} songs with stored charts; {len(moved)} {'moved' if apply else 'to move'}: the median offset of our "
           "notes over their newest runs, where it is large, the runs agree and the chart fits the vocal.",
           ("The originals are under " + stem + "/; their stored runs no longer count (new content hash)."
            if apply else "Nothing changed. `us songs --offsets --apply` moves these #GAP lines (originals kept)."), "",
           "| song | split | offset ms | from | spread ms | runs | ref_fit | " + ("#GAP old → new | " if apply else "") + "moved? |",
           "|---|---|---|---|---|---|---|" + ("---|" if apply else "") + "---|"]
    for r in rows:
        if r["why"] == "small":
            continue
        fit = f"{r['ref_fit']:.2f}" if r["ref_fit"] is not None else "–"
        gap = (f"{r['gap_old']:g} → {r['gap_new']:g} | " if r.get("gap_new") is not None else "| ") if apply else ""
        out.append(f"| {r['song']} | {r['split']} | {r['offset_ms']:+.0f} | {r['source']} | {r['spread_ms']:.0f} | {r['runs']} | {fit} | "
                   f"{gap}{'yes' if r['move'] else 'no: ' + r['why']} |")
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return stem + ".md", rows
