"""UltraSinger-ng command line.

    python src/cli.py exp <name> [--plan experiments.yaml] [--device auto|cpu|cuda] [--allow-protected]
    python src/cli.py exp --list
    python src/cli.py tune --groups "note timing,beat grid" | --changed     (nothing by default)
    python src/cli.py adopt results/tuning/<time>/candidate.yaml [--note "..."]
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
    t = sub.add_parser("tune", help="tune named groups of experiments.yaml (nothing by default)")
    t.add_argument("--groups", default="", help="comma-separated group names")
    t.add_argument("--changed", action="store_true", help="groups whose stage code changed since the last tuning")
    t.add_argument("--list", action="store_true")
    t.add_argument("--plan", default=os.path.join(ROOT, "experiments.yaml"))
    t.add_argument("--config", help="another configuration than the plan's")
    t.add_argument("--device", default="auto")
    d = sub.add_parser("adopt", help="write a tuning candidate into config.yaml with a history entry")
    d.add_argument("candidate")
    d.add_argument("--note", default="")
    d.add_argument("--plan", default=os.path.join(ROOT, "experiments.yaml"))
    d.add_argument("--config", help=argparse.SUPPRESS)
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
    elif a.cmd == "tune":
        from evaluation import tuning
        if a.list:
            changed = set(tuning.changed_groups(plan))
            for g in plan["tuning"]["groups"]:
                print(f"{'*' if g['name'] in changed else ' '} {g['name']:28s} {g['params']}")
            print("(* code changed since the last tuning in config history)")
            return 0
        names = [n.strip() for n in a.groups.split(",") if n.strip()]
        if a.changed:
            names += [n for n in tuning.changed_groups(plan) if n not in names]
        from pipeline import log
        log.setup(verbose=False)
        tuning.Tuner(plan, device(a.device)).run(names)
    elif a.cmd == "adopt":
        from evaluation import tuning
        for ov in tuning.adopt(plan, a.candidate, a.note):
            print(f"adopted {ov}")
        print(f"history entry added to {plan['config_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
