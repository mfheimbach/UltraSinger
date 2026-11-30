"""UltraSinger-ng command line.

    python src/cli.py exp <name> [--plan experiments.yaml] [--device auto|cpu|cuda] [--allow-protected]
    python src/cli.py exp --list
"""

from __future__ import annotations

import argparse
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)


def device(choice: str) -> str:
    if choice != "auto":
        return choice
    from pipeline.workers import _gpu_total_mb
    return "cuda" if _gpu_total_mb() else "cpu"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="us")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exp", help="run an experiment declared in experiments.yaml")
    e.add_argument("name", nargs="?")
    e.add_argument("--plan", default=os.path.join(ROOT, "experiments.yaml"))
    e.add_argument("--config", help="another configuration than the plan's (e.g. a candidate)")
    e.add_argument("--device", default="auto")
    e.add_argument("--allow-protected", action="store_true", help="allow protected splits (final test)")
    e.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    from evaluation import plan as plan_mod
    plan = plan_mod.load(a.plan, a.config)
    if a.cmd == "exp":
        if a.list or not a.name:
            for n, spec in plan["experiments"].items():
                print(f"{n:16s} songs {spec['songs']}, reports {spec['report']}")
            return 0
        from pipeline import log
        log.setup(verbose=False)
        from evaluation import experiments
        experiments.run(plan, a.name, device(a.device), a.allow_protected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
