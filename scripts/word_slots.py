"""How the syllables without a GAME note fare against the hand-made chart (segment.onto_notes, "Syllables onto
GAME's notes"): are they the glaring errors?

    python scripts/word_slots.py slots_look [--label current] [--worst 25]
    (an experiment name takes its newest full report; a report folder works too)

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
    runs = sorted(d for d in os.listdir(base) if not d.endswith("songs") and os.path.isfile(os.path.join(base, d, "jobs.csv"))) \
        if os.path.isdir(base) else []
    if not runs:
        sys.exit(f"no full report of {arg} in {base}")
    print(f"report: {os.path.join(base, runs[-1])}\n")
    return os.path.join(base, runs[-1])


def main() -> None:
    from evaluation import labels, usdx
    from evaluation import plan as plan_mod
    from evaluation.store import Store
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--label", default="current")
    ap.add_argument("--step", default="segment.onto_notes")
    ap.add_argument("--worst", type=int, default=25)
    a = ap.parse_args()
    plan = plan_mod.load()
    a.report = report_dir(a.report, plan["evaluation"]["results"])
    cat, _ = labels.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    store = Store(plan["evaluation"]["results"])
    with open(os.path.join(a.report, "jobs.csv"), encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if r["label"] == a.label and r["key"]]
    rows, songs, missing = [], 0, []
    for j in jobs:
        s = known.get(j["song"])
        views = store.views(s.name, s.gt_sha(), j["key"]) if s else None
        mine = next((v["data"] for v in views or [] if v["step"] == a.step and v["artifact"] == "syllables"), None)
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
