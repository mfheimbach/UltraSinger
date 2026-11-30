"""UltraSinger-ng command line.

    python src/cli.py exp <name> [--config config.yaml] [--device auto|cpu|cuda] [--allow-protected]
    python src/cli.py exp --list
"""

from __future__ import annotations

import argparse
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path[:0] = [SRC, os.path.join(ROOT, "eval")]


def device(choice: str) -> str:
    if choice != "auto":
        return choice
    from pipeline.workers import _gpu_total_mb
    return "cuda" if _gpu_total_mb() else "cpu"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="us")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exp", help="run an experiment declared in the config")
    e.add_argument("name", nargs="?")
    e.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    e.add_argument("--device", default="auto")
    e.add_argument("--allow-protected", action="store_true", help="allow protected song sets (final test)")
    e.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    from pipeline import config
    cfg = config.load(a.config)
    if a.cmd == "exp":
        if a.list or not a.name:
            for n, spec in (cfg.get("experiments") or {}).items():
                print(f"{n:16s} songs {spec['songs']}, reports {spec['report']}")
            return 0
        from pipeline import log
        log.setup(verbose=False)
        from evaluation import experiments
        experiments.run(cfg, a.name, device(a.device), a.allow_protected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
