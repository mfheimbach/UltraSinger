"""Long runs: one at a time, optionally detached from the terminal.

    us exp noise --detach        runs in the background (own session, no terminal input), logs to
                                 results/runs/<time>-exp-noise.log, survives closing the terminal
    us exp noise                 the same in the foreground (progress bars at the bottom, log as above)
    us follow                    the bars of the run in the background, its warnings, errors and
                                 reports above them; returns when it ends

Only one experiment, tuning or soak runs at a time (results/run.lock; a lock left by a dead process
is taken over). Resuming is running the same command again: the results store keeps every finished
chart under a key of configuration, code and device, so nothing finished is computed twice and
nothing computed with other code or values is reused.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

RUN_LOG_ENV = "ULTRASINGER_RUN_LOG"     # the run's log file (set for a background run's process)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                   # a finished process not yet reaped counts as finished
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def active(results: str) -> dict | None:
    """The running job holding the lock, if any."""
    path = os.path.join(results, "run.lock")
    try:
        with open(path, encoding="utf-8") as f:
            held = json.load(f)
    except (OSError, ValueError):
        return None
    return held if _alive(int(held.get("pid", 0))) and held.get("pid") != os.getpid() else None


@contextlib.contextmanager
def lock(results: str, command: list[str]):
    held = active(results)
    if held:
        raise SystemExit(f"another run is active (pid {held['pid']}, since {held['started']}): "
                         f"us {' '.join(held['command'])}; log: {held.get('log') or 'its terminal'}")
    os.makedirs(results, exist_ok=True)
    path = os.path.join(results, "run.lock")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "command": command, "log": os.environ.get(RUN_LOG_ENV),
                   "started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, f)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def new_log(results: str, args: list[str]) -> str:
    """results/runs/<time>-<command>.log for a run of `us <args>`."""
    runs = os.path.join(results, "runs")
    os.makedirs(runs, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = "-".join(a for a in args[:2] if not a.startswith("-"))
    return os.path.join(runs, f"{stamp}-{name}.log")


def _can_inhibit() -> bool:
    if not shutil.which("systemd-inhibit"):
        return False
    try:
        return subprocess.run(["systemd-inhibit", "--what=idle", "--why=check", "true"], capture_output=True,
                              timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


TRAIN_LOG_ENV = "ULTRASINGER_TRAIN_LOG"     # set while a train command tees its output to its log


@contextlib.contextmanager
def tee_log(results: str, argv: list[str]):
    """Output (stdout, stderr, log records) of a short command also into results/runs/<time>-<command>.log,
    so a queue's train steps leave a log like exp and tune do. Yields the log's path."""
    import logging
    import traceback

    from pipeline import log as plog
    path = new_log(results, argv)
    f = open(path, "a", encoding="utf-8", buffering=1)

    class _Tee:
        def __init__(self, stream):
            self.stream = stream

        def write(self, s):
            f.write(s)
            return self.stream.write(s)

        def flush(self):
            f.flush()
            self.stream.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    h = logging.StreamHandler(f)
    h.setLevel(logging.INFO)
    h.setFormatter(plog.PlainFormatter())
    root = logging.getLogger()
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(out), _Tee(err)
    root.addHandler(h)
    os.environ[TRAIN_LOG_ENV] = path
    try:
        yield path
    except SystemExit as e:                    # a reported stop: its message, no traceback
        if e.code not in (None, 0):
            f.write(f"{e.code}\n")
        raise
    except BaseException:
        f.write(traceback.format_exc())
        raise
    finally:
        root.removeHandler(h)
        sys.stdout, sys.stderr = out, err
        os.environ.pop(TRAIN_LOG_ENV, None)
        f.close()


def start(results: str, argv: list[str], exclusive: bool = True) -> dict:
    """Start `us <argv>` in the background (its own session, logging to results/runs/); returns its pid
    and log. exclusive: refuse while another run holds the lock (runs that take it: exp, tune, check)."""
    held = active(results)
    if held and exclusive:
        raise SystemExit(f"another run is active (pid {held['pid']}): us {' '.join(held['command'])}")
    args = [a for a in argv if a != "--detach"]
    log = new_log(results, args)
    cmd = [sys.executable, "-m", "cli", *args]
    if _can_inhibit():                         # keep the machine awake while it runs (where available)
        cmd = ["systemd-inhibit", "--what=sleep:idle", f"--why=us {' '.join(args)}", *cmd]
    run_scoped = ("ULTRASINGER_SEEN_WARNINGS", "ULTRASINGER_LOG")   # this process's; the run makes its own
    env = {**{k: v for k, v in os.environ.items() if k not in run_scoped}, RUN_LOG_ENV: log,
           "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.pathsep
           + os.environ.get("PYTHONPATH", "")}
    with open(log, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env, cwd=os.getcwd())
    return {"pid": proc.pid, "log": log, "command": args}


def detach(results: str, argv: list[str]) -> int:
    """Start `us <argv>` (without --detach) in the background; print where it logs."""
    run = start(results, argv)
    print(f"started in the background (pid {run['pid']}): us {' '.join(run['command'])}\n"
          f"log: {run['log']}\nwatch it: us follow (returns when the run ends)\nto resume after a stop, run the same command again")
    return 0


def stop(results: str, now: bool = False) -> dict | None:
    """Stop the active run. Default: it finishes the songs it is computing, starts no new ones, saves
    what it has and ends (SIGTERM to the run). now: kill it and its workers at once (SIGKILL to its
    process group); a rerun resumes from the store either way."""
    import signal
    held = active(results)
    if not held:
        return None
    pid = int(held["pid"])
    with contextlib.suppress(OSError, ProcessLookupError):
        if now:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGTERM)
    return held


def latest_log(results: str) -> str | None:
    runs = os.path.join(results, "runs")
    try:
        logs = sorted(f for f in os.listdir(runs) if f.endswith(".log"))
    except OSError:
        return None
    return os.path.join(runs, logs[-1]) if logs else None


_HEAD = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+[+-]\d\d:\d\d (DEBUG|INFO|WARNING|ERROR|CRITICAL) +(\S+): (.*)$")


class Records:
    """A run log read as it grows -> what the screen shows above the bars: reports (summaries) in full,
    warnings and errors as one line; output that isn't a log record (a crash) as it is."""

    def __init__(self):
        self.partial, self.cur = "", None

    def feed(self, chunk: str) -> list[str]:
        lines = (self.partial + chunk).split("\n")
        self.partial = lines.pop()
        out: list[str] = []
        for ln in lines:
            m = _HEAD.match(ln)
            if m:
                out += self._emit()
                self.cur = (m.group(1), m.group(2), [m.group(3)])
            elif self.cur:
                self.cur[2].append(ln)
            elif ln.strip():
                out.append(ln)
        return out

    def flush(self) -> list[str]:
        rest = self.feed(self.partial + "\n") if self.partial else []
        return rest + self._emit()

    def _emit(self) -> list[str]:
        cur, self.cur = self.cur, None
        if cur is None:
            return []
        level, name, lines = cur
        if name == "ultrasinger.report":
            return ["\n".join(lines).rstrip()]
        if level in ("WARNING", "ERROR", "CRITICAL"):
            more = " (details in the log)" if any(ln.strip() for ln in lines[1:]) else ""
            return [f"{level.lower()}: {lines[0]}{more}"]
        return []


def _follow_bars(held: dict, log: str, poll: float, out) -> int:
    import time

    from rich.console import Console
    from rich.live import Live

    from pipeline import bars
    status = bars.status_path(log)
    rec = Records()
    console = Console(file=out)
    with open(log, encoding="utf-8", errors="replace") as f, \
            Live(get_renderable=lambda: bars.table(bars.read_status(status) or bars.snapshot()), console=console,
                 refresh_per_second=4, transient=False, redirect_stdout=False, redirect_stderr=False) as live:
        while True:
            chunk = f.read()
            for text in rec.feed(chunk):
                live.console.print(text, markup=False, highlight=False, soft_wrap=True)
            if not chunk:
                if not _alive(int(held["pid"])):
                    break
                time.sleep(poll)
        for text in rec.feed(f.read()) + rec.flush():
            live.console.print(text, markup=False, highlight=False, soft_wrap=True)
    console.print(f"run finished: {log}", markup=False, highlight=False)
    return 0


def queue_running(results: str) -> int:
    """The pid of the running queue (results/queue/queue.lock), else 0."""
    with contextlib.suppress(OSError, ValueError):
        with open(os.path.join(results, "queue", "queue.lock"), encoding="utf-8") as f:
            pid = int(f.read().strip() or 0)
        if pid and _alive(pid):
            return pid
    return 0


def _queue_out(results: str, pid: int) -> str | None:
    """The queue's output file: where its stdout goes (Linux), else the newest .out."""
    with contextlib.suppress(OSError):
        target = os.readlink(f"/proc/{pid}/fd/1")
        if target.endswith(".out") and os.path.isfile(target):
            return target
    import glob
    outs = sorted(glob.glob(os.path.join(results, "queue", "*.out")), key=os.path.getmtime)
    return outs[-1] if outs else None


def _follow_queue(results: str, pid: int, poll: float, out) -> int:
    """Follow a running queue's output (every step: experiments, tunings, training) until the queue ends; while
    one of its steps holds a run with a terminal attached, that step's bars."""
    import time
    path = _queue_out(results, pid)
    print(f"following the queue (pid {pid}): {path or 'no output file found'}", file=out)
    if not path:
        return 1
    with open(path, encoding="utf-8", errors="replace") as f:
        out.write("".join(f.readlines()[-20:]))
        out.flush()
        while True:
            held = active(results)
            if held and out.isatty():
                _follow_bars(held, held.get("log") or latest_log(results), poll, out)
                f.seek(0, os.SEEK_END)
                continue
            chunk = f.read()
            if chunk:
                out.write(chunk)
                out.flush()
            elif not _alive(pid):
                out.write(f.read())
                print(f"\nqueue finished: {path}", file=out)
                return 0
            else:
                time.sleep(poll)


def follow(results: str, poll: float = 1.0, out=sys.stdout) -> int:
    """Watch the running run (bars in a terminal, else its log as it grows) until it ends; with no
    run active, show the end of the last log."""
    import time
    held = active(results)
    if not held and (q := queue_running(results)):    # a queue between runs or in a step without a run lock (training)
        return _follow_queue(results, q, poll, out)
    log = (held or {}).get("log") or latest_log(results)
    if not log or not os.path.exists(log):
        print("no background run (start one with --detach)", file=out)
        return 1
    if held:
        print(f"following pid {held['pid']}: us {' '.join(held['command'])} (since {held['started']})", file=out)
    else:
        print(f"no run active; the last one: {log}", file=out)
    if held and out.isatty():
        return _follow_bars(held, log, poll, out)
    with open(log, encoding="utf-8", errors="replace") as f:
        if not held:
            out.write("".join(f.readlines()[-40:]))
            return 0
        while True:
            chunk = f.read()
            if chunk:
                out.write(chunk)
                out.flush()
            elif not _alive(int(held["pid"])):
                out.write(f.read())
                print(f"\nrun finished: {log}", file=out)
                return 0
            else:
                time.sleep(poll)
