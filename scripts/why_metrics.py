"""A song's chart metrics with the full traceback, for a MetricsError that names only the step.

    python scripts/why_metrics.py "Making Your Mind Up"          # the newest stored run of that song
    python scripts/why_metrics.py "Making Your Mind Up" KEY      # a given run (jobs.csv, the error's log line)
    python scripts/why_metrics.py "Making Your Mind Up" --all    # every stored run, newest first; stops at the first error
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ["ULTRASINGER_METRICS_TRACE"] = "1"


def main() -> None:
    from evaluation import labels, usdx
    from evaluation import plan as plan_mod
    from evaluation.engine import chart_metrics
    from evaluation.steps_report import _table
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    plan = plan_mod.load()
    cat, _ = labels.current(plan)
    hits = [s for s, _ in cat.songs + cat.hard + cat.excluded if sys.argv[1].lower() in s.name.lower()]
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} songs match {sys.argv[1]!r}: {[s.name for s in hits][:5]}")
    s = hits[0]
    charts = _table(plan["evaluation"]["results"], "charts", ["song", "gt_sha", "key", "chart", "created"])
    mine = charts[(charts.song == s.name) & (charts.gt_sha == s.gt_sha())].sort_values("created")
    every = len(sys.argv) > 2 and sys.argv[2] == "--all"
    if len(sys.argv) > 2 and not every:
        mine = mine[mine.key == sys.argv[2]]
    if not len(mine):
        raise SystemExit(f"no stored run of {s.name}")
    gt = usdx.read(s.txt)
    rows = list(mine.iloc[::-1].itertuples()) if every else [mine.iloc[-1]]
    for i, r in enumerate(rows):
        print(f"{s.name}, run {r.key} ({r.created})" + (f"  [{i + 1}/{len(rows)}]" if every else ""), flush=True)
        m = chart_metrics(gt, r.chart, params=plan.get("metrics"))
    print(f"no error: {len(m)} metrics" + (f" in each of {len(rows)} runs" if every else ""))


if __name__ == "__main__":
    main()
