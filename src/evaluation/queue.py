"""us queue FILE: several runs one after another, unattended (e.g. overnight).

FILE (YAML) is a list; each item is one `us` command line, or a list of them (a chain: a later step runs
only if the earlier ones succeeded, so a 15-song run follows its 3-song run only when that worked):

    - tune --groups "segmentation with edges (GAME)" --songs 15
    - - exp word_placement --steps --songs 3
      - exp word_placement --steps --songs 15

Items are independent: a failed chain does not stop the next item. Only long runs and their companions
are allowed (exp, tune, rescore, train, review). Every run writes its own log (results/runs/); the queue
writes a summary to results/queue/<time>.md (also after a stop or a failure).

Ctrl-C (or SIGTERM to the queue, or "stop" in the workbench) stops the running step the gentle way (it
finishes its songs and saves; rerunning resumes from the store) and ends the queue; a second Ctrl-C
kills the step. A run that holds the lock (workbench, terminal) is waited for. The machine is kept awake
with systemd-inhibit where available. --detach: in the background, safe from a closed terminal; its
output goes to results/queue/<time>.out (us follow shows the step that is running).
"""

from __future__ import annotations

import contextlib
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
    """`us` in this environment, as the background runs start it (python -m cli with src on the path)."""
    return [sys.executable, "-m", "cli"]


def child_env() -> dict:
    """The queue's environment without what belongs to one run (its log): each step makes its own."""
    from evaluation import jobs
    scoped = (jobs.RUN_LOG_ENV, "ULTRASINGER_SEEN_WARNINGS")
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return {**{k: v for k, v in os.environ.items() if k not in scoped},
            "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}


def call(argv: list[str], inhibit: bool = False) -> int:
    """Run `us <argv>` and wait for it. Ctrl-C reaches the step too (same terminal): it finishes the songs
    it is computing, saves and exits, and the queue waits for that; a second Ctrl-C kills it. SIGTERM to the
    queue (e.g. `kill`) is passed on to the step the same way."""
    import signal
    cmd = us_command() + argv
    if inhibit:
        cmd = ["systemd-inhibit", "--what=sleep:idle", f"--why=us queue: us {shlex.join(argv)}", *cmd]
    proc = None
    stops = 0

    def forward(*_):
        nonlocal stops
        stops = max(stops, 1)
        if proc is not None:
            with contextlib.suppress(OSError):
                proc.send_signal(signal.SIGTERM)

    def interrupt(*_):
        # counted in the handler (no exception): a second Ctrl-C right after the first cannot slip out
        # between two waits and leave the step running without its queue
        nonlocal stops
        stops += 1
        if stops == 1:
            print("\nqueue: stopping; the running step finishes its songs and saves (Ctrl-C again: kill it)", flush=True)
        elif proc is not None:
            with contextlib.suppress(OSError):
                proc.kill()
    old = signal.signal(signal.SIGTERM, forward)       # before the step starts: no window without them
    old_int = signal.signal(signal.SIGINT, interrupt)
    try:
        if stops:                   # stopped before the step started: it does not start
            return 130
        proc = subprocess.Popen(cmd, env=child_env())
        rc = proc.wait()            # a signal handler that returns does not end the wait (PEP 475)
        return 130 if stops or rc in (130, -signal.SIGINT, -signal.SIGTERM) else rc
    finally:
        signal.signal(signal.SIGTERM, old)
        signal.signal(signal.SIGINT, old_int)


def wait_for_lock(results: str, poll: float = 30.0) -> None:
    """Another run holds the lock (the workbench, a terminal): wait for it instead of failing every item."""
    from evaluation import jobs
    said = False
    while (held := jobs.active(results)):
        if not said:
            print(f"queue: waiting for the active run to end (pid {held['pid']}: us {' '.join(held['command'])})", flush=True)
            said = True
        time.sleep(poll)


def _holder(path: str) -> int:
    """The pid of the live queue holding the lock, else 0."""
    from evaluation import jobs
    with contextlib.suppress(OSError, ValueError):
        with open(path, encoding="utf-8") as f:
            pid = int(f.read().strip() or 0)
        if pid and pid != os.getpid() and jobs._alive(pid):
            return pid
    return 0


@contextlib.contextmanager
def queue_lock(results: str, poll: float = 30.0):
    """One queue at a time (results/queue/queue.lock): a second one waits until the first has ended, then runs
    (2026-12-17: refusing made a queue started behind another one silently not run)."""
    path = os.path.join(results, "queue", "queue.lock")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    said = False
    while True:
        while (pid := _holder(path)):
            if not said:
                print(f"queue: waiting for the queue that runs now (pid {pid}) to end; stop it with kill {pid}",
                      flush=True)
                said = True
            time.sleep(poll)
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        time.sleep(min(poll, 0.2))              # two waiting queues: the last one to write holds it, the other waits on
        if not _holder(path):
            break
    try:
        yield
    finally:
        with contextlib.suppress(OSError, ValueError):
            with open(path, encoding="utf-8") as f:
                mine = int(f.read().strip() or 0) == os.getpid()
            if mine:
                os.remove(path)


def detach(path: str, results: str) -> int:
    """`us queue FILE` in the background (own session: a closed terminal does not stop it)."""
    out_dir = os.path.join(results, "queue")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{datetime.datetime.now():%Y%m%d-%H%M%S}.out")
    with open(out, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(us_command() + ["queue", path], stdin=subprocess.DEVNULL, stdout=f,
                                stderr=subprocess.STDOUT, start_new_session=True, env=child_env())
    print(f"queue started in the background (pid {proc.pid})\noutput: {out}\n"
          f"watch the running step: us follow    stop the queue: kill {proc.pid}  (the step finishes its songs)")
    return 0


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
            if a.cmd == "exp" and a.name and getattr(a, "configs", None):
                from evaluation.experiments import configs
                known = configs(plan, plan["experiments"][a.name], resolve=False)
                wrong = [c for c in a.configs.split(",") if c.strip() and c.strip() not in known]
                if wrong:
                    raise SystemExit(f"{line}: experiment {a.name!r} has no configuration {wrong} (has {sorted(known)})")
            if a.cmd == "tune":
                names = [n.strip() for n in (a.groups or "").split(",") if n.strip()]
                for n in names:
                    if n not in groups:
                        raise SystemExit(f"{line}: no tuning group {n!r}")
                    need = [o for o in groups[n].get("with") or [] if o not in (a.with_ or [])]
                    if need:
                        raise SystemExit(f"{line}: group {n!r} needs --with {' '.join(need)}")


def run(path: str, results: str, dry: bool = False, runner=None, plan: dict | None = None, poll: float = 30.0) -> int:
    """Runs the chains; returns 0 if every step ran and succeeded, else 1 (130 when stopped)."""
    chains = load(path)
    if plan is not None:
        check(chains, plan)
    if dry:
        return _run(path, results, chains, True, runner, poll)
    with queue_lock(results, poll):
        return _run(path, results, chains, False, runner, poll)


def _run(path, results, chains, dry, runner, poll) -> int:
    if runner is None:
        from evaluation import jobs
        inhibit = jobs._can_inhibit()
        if not inhibit and not dry:
            print("queue: systemd-inhibit is not available: keep the machine from sleeping yourself", flush=True)
        runner = lambda argv: call(argv, inhibit)       # noqa: E731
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
            try:
                wait_for_lock(results, poll)
            except KeyboardInterrupt:
                rows.append((k, line, "stopped", 0.0))
                stopped = True
                break
            s = time.time()
            try:
                rc = runner(argv)
            except KeyboardInterrupt:
                rc = 130
            except Exception as e:  # noqa: BLE001  (the step could not even start: say so, go on)
                print(f"queue: could not run {line}: {e}", flush=True)
                rc = -1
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
