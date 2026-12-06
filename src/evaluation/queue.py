"""us queue FILE: several runs one after another, unattended (e.g. overnight).

FILE (YAML) is a list; each item is one `us` command line, or a list of them (a chain: a later step runs
only if the earlier ones succeeded, so a 15-song run follows its 3-song run only when that worked):

    - tune --groups "segmentation with edges (GAME)" --songs 15
    - - exp word_placement --steps --songs 3
      - exp word_placement --steps --songs 15

Items are independent: a failed chain does not stop the next item. Only long runs and their companions
are allowed (exp, tune, rescore, train, review). Every run writes its own log (results/runs/); the queue
writes a summary to results/queue/<time>.md. Ctrl-C stops the running command and the queue.
"""

from __future__ import annotations

import datetime
import os
import shlex
import subprocess
import sys
import time

import yaml

ALLOWED = ("exp", "tune", "rescore", "train", "review")


def load(path: str) -> list[list[list[str]]]:
    """FILE -> chains of argv lists (checked: allowed commands, parseable by the CLI)."""
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or []
    if not isinstance(doc, list):
        raise SystemExit(f"{path}: a list of commands (or of lists of commands)")
    from cli import parser
    chains = []
    for i, item in enumerate(doc, 1):
        steps = item if isinstance(item, list) else [item]
        chain = []
        for line in steps:
            if not isinstance(line, str) or not line.strip():
                raise SystemExit(f"{path}, item {i}: a command line, got {line!r}")
            try:
                argv = shlex.split(line)
            except ValueError as e:
                raise SystemExit(f"{path}, item {i}: {line!r}: {e} (a chain with quotes or commas: one step per line)") from None
            if argv and argv[0] == "us":
                argv = argv[1:]
            if not argv or argv[0] not in ALLOWED:
                raise SystemExit(f"{path}, item {i}: {line!r}: only {', '.join(ALLOWED)} run in a queue")
            try:
                parser().parse_args(argv)
            except SystemExit:
                raise SystemExit(f"{path}, item {i}: {line!r} does not parse") from None
            chain.append(argv)
        chains.append(chain)
    return chains


def us_command() -> list[str]:
    """The `us` of this environment (the queue's own interpreter)."""
    exe = os.path.join(os.path.dirname(sys.executable), "us")
    return [exe] if os.path.exists(exe) else [sys.executable, "-c", "from cli import main; raise SystemExit(main())"]


def check(chains: list, plan: dict) -> None:
    """Names the plan must know before a night is spent: experiments, tuning groups and their --with."""
    from cli import parser
    groups = {g["name"]: g for g in plan["tuning"]["groups"]}
    for chain in chains:
        for argv in chain:
            a = parser().parse_args(argv)
            line = "us " + shlex.join(argv)
            if a.cmd in ("exp", "rescore") and a.name and a.name not in plan["experiments"]:
                raise SystemExit(f"{line}: no experiment {a.name!r}")
            if a.cmd == "tune":
                names = [n.strip() for n in (a.groups or "").split(",") if n.strip()]
                for n in names:
                    if n not in groups:
                        raise SystemExit(f"{line}: no tuning group {n!r}")
                    need = [o for o in groups[n].get("with") or [] if o not in (a.with_ or [])]
                    if need:
                        raise SystemExit(f"{line}: group {n!r} needs --with {' '.join(need)}")


def run(path: str, results: str, dry: bool = False, runner=None, plan: dict | None = None) -> int:
    """Runs the chains; returns 0 if every step ran and succeeded, else 1 (130 when stopped)."""
    chains = load(path)
    if plan is not None:
        check(chains, plan)
    runner = runner or (lambda argv: subprocess.call(us_command() + argv))
    rows, stopped = [], False
    t0 = datetime.datetime.now()
    for k, chain in enumerate(chains, 1):
        for j, argv in enumerate(chain):
            line = "us " + shlex.join(argv)
            if dry:
                rows.append((k, line, "planned", 0.0))
                continue
            print(f"\n=== queue {k}/{len(chains)}" + (f", step {j + 1}/{len(chain)}" if len(chain) > 1 else "")
                  + f": {line}", flush=True)
            s = time.time()
            try:
                rc = runner(argv)
            except KeyboardInterrupt:
                rc = 130
            rows.append((k, line, "ok" if rc == 0 else "stopped" if rc == 130 else f"failed (exit {rc})", time.time() - s))
            if rc == 130:
                stopped = True
                break
            if rc != 0:
                for rest in chain[j + 1:]:
                    rows.append((k, "us " + shlex.join(rest), "skipped (an earlier step failed)", 0.0))
                break
        if stopped:
            break
    text = "\n".join([f"# Queue {os.path.basename(path)} ({t0:%Y-%m-%d %H:%M})", "",
                      "| item | command | result | time |", "|---|---|---|---|"]
                     + [f"| {k} | `{line}` | {res} | {sec / 60:.0f} min |" for k, line, res, sec in rows])
    if not dry:
        out = os.path.join(results, "queue")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"{t0:%Y%m%d-%H%M%S}.md"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print("\n" + text, flush=True)
    if stopped:
        return 130
    return 0 if all(r[2] in ("ok", "planned") for r in rows) else 1
