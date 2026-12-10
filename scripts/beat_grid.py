"""How closely note starts sit on the song's beat grid: the hand-made chart's against ours, per song of a report.
Says whether snapping our starts to the grid could gain (ours spread wider around it than the chart's).

    python scripts/beat_grid.py results/reports/<experiment>/<time> [--label current] [--start-bpm 120] [--tightness 100]

Beats: librosa's tracker on the song's mix (as stage `beats`). Per song and subdivision of the beat
(1, 2 = eighths, 3 = triplets, 4 = sixteenths): R, the concentration of start phases (0 = spread evenly,
1 = all on the grid), and the median distance of starts to the nearest grid point in ms, for the chart and
for ours. Prints a markdown table; stdout only.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

DIVS = (1, 2, 3, 4)


def grid_stats(starts: np.ndarray, beats: np.ndarray, div: int) -> tuple[float, float]:
    """(R, median ms to the nearest grid point) for starts against the beats subdivided div times."""
    if len(starts) == 0 or len(beats) < 2:
        return float("nan"), float("nan")
    i = np.clip(np.searchsorted(beats, starts) - 1, 0, len(beats) - 2)
    period = beats[i + 1] - beats[i]
    pos = (starts - beats[i]) / period * div                  # in grid steps from the beat before
    frac = pos - np.round(pos)
    r = float(abs(np.mean(np.exp(2j * np.pi * pos))))
    return r, float(np.median(np.abs(frac) * period / div * 1000))


def main() -> None:
    from evaluation import labels, usdx
    from evaluation import plan as plan_mod
    from evaluation.review import _parse
    from evaluation.store import Store
    from modules.Audio.bpm import get_beats_from_file
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--label", default="current")
    ap.add_argument("--start-bpm", type=float, default=120.0)
    ap.add_argument("--tightness", type=float, default=100.0)
    a = ap.parse_args()
    plan = plan_mod.load()
    cat, _ = labels.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    store = Store(plan["evaluation"]["results"])
    with open(os.path.join(a.report, "jobs.csv"), encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if r["label"] == a.label and r["key"]]
    head = " | ".join(f"R{d} chart / ours | ms{d} chart / ours" for d in DIVS)
    print(f"| song | BPM | {head} |\n|---|---|" + "---|---|" * len(DIVS))
    agg: dict = {}
    for j in jobs:
        s = known.get(j["song"])
        c = store.chart(s.name, s.gt_sha(), j["key"]) if s else None
        if c is None:
            continue
        ref, ours = usdx.read(s.txt), _parse(c)
        w = usdx.played_window(ref)
        if w is not None:
            ref, ours = usdx.crop(ref, w), usdx.crop(ours, w)
        b = get_beats_from_file(ref.audio_path(), a.start_bpm, a.tightness)
        beats = np.array(b["times"])
        cells = []
        for d in DIVS:
            rc, mc = grid_stats(np.array([n.start for n in ref.notes]), beats, d)
            ro, mo = grid_stats(np.array([n.start for n in ours.notes]), beats, d)
            agg.setdefault(d, []).append((rc, ro, mc, mo))
            cells.append(f"{rc:.2f} / {ro:.2f} | {mc:.0f} / {mo:.0f}")
        print(f"| {s.name[:40]} | {b['tempo']:.0f} | " + " | ".join(cells) + " |")
    if agg:
        med = [np.nanmedian(np.array(agg[d]), axis=0) for d in DIVS]
        print("| median | | " + " | ".join(f"{m[0]:.2f} / {m[1]:.2f} | {m[2]:.0f} / {m[3]:.0f}" for m in med) + " |")


if __name__ == "__main__":
    main()
