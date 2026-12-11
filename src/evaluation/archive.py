"""Old results out of the way (us archive --before YYYYMMDD): report, tuning and run-log folders written before
that day move to results/archive/<same path>. Nothing is deleted; the store (every chart and value) stays,
so later runs still find their results. Gates and {candidate: GROUP} read the newest results that are left:
an archived experiment counts as not run."""
from __future__ import annotations

import glob
import os
import shutil


def _stamp(name: str) -> str:
    return name[:8] if len(name) >= 8 and name[:8].isdigit() else ""


def candidates(results: str, before: str) -> list[str]:
    out = []
    for path in glob.glob(os.path.join(results, "reports", "*", "*")) + glob.glob(os.path.join(results, "tuning", "*")) \
            + glob.glob(os.path.join(results, "runs", "*")) + glob.glob(os.path.join(results, "queue", "*-*")):
        s = _stamp(os.path.basename(path))
        if s and s < before:
            out.append(path)
    return sorted(out)


def run(results: str, before: str, move: bool) -> list[str]:
    if not (len(before) == 8 and before.isdigit()):
        raise SystemExit(f"--before {before}: a day as YYYYMMDD")
    paths = candidates(results, before)
    if move:
        for p in paths:
            dest = os.path.join(results, "archive", os.path.relpath(p, results))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(p, dest)
    return paths
