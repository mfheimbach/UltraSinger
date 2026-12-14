"""How the syllables without a GAME note fare against the hand-made chart (segment.onto_notes, "Syllables onto
GAME's notes"): are they the glaring errors?

    python scripts/word_slots.py slots_look [--label current] [--worst 25]
    python scripts/word_slots.py slots_iter --detail [--label LABEL]   every syllable without a note, per song,
        with its gaps, the voice under it and what the chart has there; and the gaps between our final notes
        against the chart's (how big the holes end up being)
    (an experiment name takes its newest full report, or its newest smoke run when there is none)

Needs a run with --steps (the step views hold each syllable's placement after segment.onto_notes:
note = placed on a GAME note; room = had no note and got room of its own (min_slot, "word slots");
squeezed = no note, too short and no room; kept = no note, long enough as it was). Per syllable, inside the
chart's played window:
  in_chart   share of its time on chart notes (any pitched or freestyle chart note)
  start_err  distance of its start to the nearest chart note start (s)
  silent     no chart note overlaps it at all
  word_ok    the chart's text under it matches (letters only, similarity >= 0.5)
  glaring    silent, or start_err > 0.5 s, or the text does not match while the chart sings there
Markdown on stdout: a table per placement, then the worst syllables without a note (to look at in the
workbench).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

KINDS = ("note", "room", "squeezed", "kept")


def letters(text: str) -> str:
    return re.sub(r"[\W_~]+", "", str(text).lower())


def judge(syl: list, chart_notes: list) -> dict:
    """One syllable [start, end, word, word_end, placement] against the chart's notes."""
    a, b, word = float(syl[0]), float(syl[1]), syl[2]
    over = [n for n in chart_notes if n.end > a and n.start < b]
    dur = max(b - a, 1e-6)
    covered = sum(min(b, n.end) - max(a, n.start) for n in over)
    starts = [n.start for n in chart_notes]
    err = min((abs(x - a) for x in starts), default=float("inf"))
    under = letters("".join(n.text for n in over))
    mine = letters(word)
    ok = bool(over) and bool(mine) and (mine in under or difflib.SequenceMatcher(None, mine, under).ratio() >= 0.5)
    silent = not over
    return {"in_chart": min(1.0, covered / dur), "start_err": err, "silent": silent, "word_ok": ok,
            "glaring": silent or err > 0.5 or (not ok and bool(mine))}


def report_dir(arg: str, results: str) -> str:
    """A report folder as given, or an experiment's newest full report (not a reduced smoke run)."""
    if os.path.isfile(os.path.join(arg, "jobs.csv")):
        return arg
    base = os.path.join(results, "reports", arg)
    have = sorted(d for d in os.listdir(base) if os.path.isfile(os.path.join(base, d, "jobs.csv"))) if os.path.isdir(base) else []
    runs = [d for d in have if not d.endswith("songs")] or have   # small experiments only have "songs" runs
    if not runs:
        sys.exit(f"no full report of {arg} in {base}")
    print(f"report: {os.path.join(base, runs[-1])}\n")
    return os.path.join(base, runs[-1])


def gaps(notes) -> list[float]:
    """Gaps between consecutive notes (s), overlaps as 0."""
    n = sorted(notes, key=lambda x: x[0])
    return [max(0.0, b[0] - a[1]) for a, b in zip(n, n[1:])]


def gap_line(name: str, g: list[float]) -> str:
    import numpy as np
    if not g:
        return f"| {name} | 0 | | | | |"
    g = np.asarray(g)
    return (f"| {name} | {len(g) + 1} | {np.median(g):.3f} | {np.mean(g < 0.05):.0%} | {np.mean((g >= 0.05) & (g < 0.3)):.0%} "
            f"| {np.mean(g >= 0.3):.0%} |")


def detail(song, label: str, mine: list, views: list, ref) -> None:
    """One song: each syllable without a GAME note in context, then the gaps of our final notes vs the chart's."""
    import numpy as np
    pitch = next((v["data"] for v in views if v["artifact"] == "pitch"), None)
    t = np.asarray(pitch["t"], float) if pitch else np.array([])
    voiced = np.array([m is not None for m in pitch["m"]]) if pitch else np.array([], bool)
    print(f"\n## {song.name} ({label})\n")
    print("| # | at s | length s | word | placement | gap before s | gap after s | voiced under it | chart there |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i, x in enumerate(mine):
        if x[4] == "note":
            continue
        a, b = float(x[0]), float(x[1])
        before = a - float(mine[i - 1][1]) if i else float("nan")
        after = float(mine[i + 1][0]) - b if i + 1 < len(mine) else float("nan")
        k, l = np.searchsorted(t, a), np.searchsorted(t, b, side="right")
        v = f"{voiced[k:l].mean():.0%}" if l > k else "-"
        over = [n for n in ref.notes if n.end > a and n.start < b]
        there = " ".join(n.text.strip() for n in over) or "(silent)"
        print(f"| {i} | {a:.2f} | {b - a:.2f} | {x[2]} | {x[4]} | {before:.2f} | {after:.2f} | {v} | {there[:30]} |")
    final = next((v["data"] for v in reversed(views) if v["artifact"] == "notes"), None)
    print("\nGaps between consecutive notes (final notes vs the chart):\n")
    print("| | notes | median gap s | < 0.05 s | 0.05-0.3 s | >= 0.3 s |\n|---|---|---|---|---|---|")
    print(gap_line("ours", gaps([(float(n[0]), float(n[1])) for n in final or []])))
    print(gap_line("chart", gaps([(n.start, n.end) for n in ref.notes])))


def main() -> None:
    from evaluation import labels, usdx
    from evaluation import plan as plan_mod
    from evaluation.store import Store
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--label", default="current")
    ap.add_argument("--step", default="segment.onto_notes")
    ap.add_argument("--worst", type=int, default=25)
    ap.add_argument("--detail", action="store_true", help="per song: every syllable without a note, and the gaps")
    a = ap.parse_args()
    plan = plan_mod.load()
    a.report = report_dir(a.report, plan["evaluation"]["results"])
    cat, _ = labels.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    store = Store(plan["evaluation"]["results"])
    with open(os.path.join(a.report, "jobs.csv"), encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if (a.label == "all" or r["label"] == a.label) and r["key"]]
    rows, songs, missing = [], 0, []
    for j in jobs:
        s = known.get(j["song"])
        views = store.views(s.name, s.gt_sha(), j["key"]) if s else None
        mine = next((v["data"] for v in views or [] if v["step"] == a.step and v["artifact"] == "syllables"), None)
        if a.detail and mine and len(mine[0]) >= 5:
            detail(s, j["label"], mine, views, usdx.read(s.txt))
        if not mine or len(mine[0]) < 5:
            if not missing:                  # why, for the first one: what the store holds for this job
                print(f"{j['song']}: job {j['status']} key {j['key']}; views: "
                      + ("none stored" if not views else ", ".join(f"{v['step']}/{v['artifact']}"
                         + (f"({len(v['data'][0])} fields)" if v['artifact'] == 'syllables' and v['data'] else "")
                         for v in views)) + "\n")
            missing.append(j["song"])
            continue
        ref = usdx.read(s.txt)
        w = usdx.played_window(ref)
        if w is not None:
            ref = usdx.crop(ref, w)
            lo, hi = w
            mine = [x for x in mine if x[1] > lo and x[0] < hi]
        songs += 1
        for x in mine:
            rows.append({"song": s.name, "start": x[0], "word": x[2], "kind": x[4], **judge(x, ref.notes)})
    print(f"# Syllables without a GAME note ({songs} songs, label {a.label}, after {a.step})\n")
    if missing:
        print(f"No placement in the step views for {len(missing)} songs (run with --steps on this code): "
              f"{', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}\n")
    if not rows:
        return
    print("| placement | syllables | share | on chart notes, median | start error, median s | silent | word matches | glaring |")
    print("|---|---|---|---|---|---|---|---|")
    for k in KINDS:
        r = [x for x in rows if x["kind"] == k]
        if not r:
            continue
        n = len(r)
        print(f"| {k} | {n} | {n / len(rows):.1%} | {statistics.median(x['in_chart'] for x in r):.2f} | "
              f"{statistics.median(x['start_err'] for x in r):.2f} | {sum(x['silent'] for x in r) / n:.1%} | "
              f"{sum(x['word_ok'] for x in r) / n:.1%} | {sum(x['glaring'] for x in r) / n:.1%} |")
    bad = sorted((x for x in rows if x["kind"] != "note" and x["glaring"]),
                 key=lambda x: (-x["start_err"] if x["start_err"] != float("inf") else -1e9, x["in_chart"]))
    per_song = {}
    for x in rows:
        if x["kind"] != "note":
            per_song.setdefault(x["song"], [0, 0])
            per_song[x["song"]][0] += 1
            per_song[x["song"]][1] += x["glaring"]
    worst = [name for name, _ in sorted(per_song.items(), key=lambda kv: -kv[1][1])[:3]]
    out = os.path.join(plan["evaluation"]["results"], "intake", "slots_worst.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(worst) + "\n")
    print(f"the 3 songs with the most glaring ones: {out} (exp slots_iter runs on them)\n")
    print("\n## Songs with the most glaring syllables without a note\n")
    print("| song | without a note | glaring |\n|---|---|---|")
    for name, (n, g) in sorted(per_song.items(), key=lambda kv: -kv[1][1])[:10]:
        print(f"| {name} | {n} | {g} |")
    print(f"\n## The {min(a.worst, len(bad))} worst (largest start error)\n")
    print("| song | at s | word | placement | start error s | on chart notes | chart sings there |\n|---|---|---|---|---|---|---|")
    for x in bad[: a.worst]:
        print(f"| {x['song']} | {x['start']:.2f} | {x['word']} | {x['kind']} | {x['start_err']:.2f} | "
              f"{x['in_chart']:.2f} | {'no' if x['silent'] else 'yes'} |")


if __name__ == "__main__":
    main()
