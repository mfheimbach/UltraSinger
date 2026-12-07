"""Words in one configuration's charts that another configuration's charts lack (diagnosis, not a metric).

    uv run python scripts/words_lost.py onto_notes            # vs current, newest chart per song
    uv run python scripts/words_lost.py onto_notes current 5  # at most 5 lost stretches per song

Reads results/charts/part-*.parquet (the engine's chart store)."""
import difflib
import glob
import re
import sys

import pandas as pd

NOTE = re.compile(r"^[:*FRG]\s+-?\d+\s+\d+\s+-?\d+\s?(.*)$")


def words(chart: str) -> list[str]:
    text = "".join(m.group(1) for m in map(NOTE.match, chart.splitlines()) if m)
    return [w.lower() if "--nocase" in sys.argv else w for w in text.replace("~", "").split() if any(c.isalnum() for c in w)]


def main(label: str, ref: str = "current", per_song: int = 3):
    df = pd.concat(pd.read_parquet(p, columns=["song", "label", "chart", "created"])
                   for p in glob.glob("results/charts/part-*.parquet"))
    df = df[df.label.isin([label, ref]) & df.chart.notna()].sort_values("created").groupby(["song", "label"]).tail(1)
    total_lost = total = 0
    for song, g in df.groupby("song"):
        c = dict(zip(g.label, g.chart))
        if label not in c or ref not in c:
            continue
        a, b = words(c[ref]), words(c[label])
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        lost = [(i1, i2, j1, j2) for op, i1, i2, j1, j2 in sm.get_opcodes() if op in ("delete", "replace")]
        n = sum(i2 - i1 for i1, i2, _, _ in lost)
        total_lost, total = total_lost + n, total + len(a)
        print(f"\n{song}: {len(a)} words in {ref}, {len(b)} in {label}, {n} lost or changed")
        for i1, i2, j1, j2 in lost[:per_song]:
            print(f"   {ref}: …{' '.join(a[max(0, i1 - 3):i2 + 3])}…")
            print(f"   {label}: …{' '.join(b[max(0, j1 - 3):j2 + 3])}…")
    print(f"\nall songs: {total_lost} of {total} words lost or changed ({total_lost / max(total, 1):.1%})")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--nocase"]
    main(args[0], *(args[1:2] or ["current"]), *(int(x) for x in args[2:3]))
