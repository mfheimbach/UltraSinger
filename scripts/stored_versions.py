"""Every chart the results store holds for one configuration key, compared: a configuration run twice should
give the same chart. Prints, per song, how many versions there are and a diff of the oldest against the newest.

    python scripts/stored_versions.py KEY [--song "Artist - Title"]

KEY: from a report's jobs.csv. Stdlib + pandas only; reads results/charts/*.parquet.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import os

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--song", default="")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.results, "charts", "*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["song", "key", "chart", "created", "label"]) for f in files])
    df = df[df.key == a.key]
    if a.song:
        df = df[df.song == a.song]
    for song, g in df.sort_values("created").groupby("song"):
        texts = list(dict.fromkeys(g.chart))
        print(f"# {song}: {len(g)} stored, {len(texts)} different")
        if len(texts) > 1:
            old, new = g.iloc[0], g.iloc[-1]
            diff = difflib.unified_diff(old.chart.splitlines(), new.chart.splitlines(),
                                        f"{old.created} {old.label}", f"{new.created} {new.label}", lineterm="", n=1)
            print("\n".join(list(diff)[:80]))
        print()


if __name__ == "__main__":
    main()
