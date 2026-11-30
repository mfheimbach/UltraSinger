"""Long runs: one at a time, optionally detached from the terminal.

    us exp noise --detach        runs in the background (own session, no terminal input), logs to
                                 results/runs/<time>-exp-noise.log, survives closing the terminal
    us exp noise                 the same in the foreground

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
import shutil
import subprocess
import sys


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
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
        json.dump({"pid": os.getpid(), "command": command, "log": os.environ.get("ULTRASINGER_RUN_LOG"),
                   "started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, f)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def _can_inhibit() -> bool:
    if not shutil.which("systemd-inhibit"):
        return False
    try:
        return subprocess.run(["systemd-inhibit", "--what=idle", "--why=check", "true"], capture_output=True,
                              timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detach(results: str, argv: list[str]) -> int:
    """Start `us <argv>` (without --detach) in the background; print where it logs."""
    held = active(results)
    if held:
        raise SystemExit(f"another run is active (pid {held['pid']}): us {' '.join(held['command'])}")
    args = [a for a in argv if a != "--detach"]
    runs = os.path.join(results, "runs")
    os.makedirs(runs, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = "-".join(a for a in args[:2] if not a.startswith("-"))
    log = os.path.join(runs, f"{stamp}-{name}.log")
    cmd = [sys.executable, "-m", "cli", *args]
    if _can_inhibit():                         # keep the machine awake while it runs (where available)
        cmd = ["systemd-inhibit", "--what=sleep:idle", f"--why=us {' '.join(args)}", *cmd]
    env = {**os.environ, "ULTRASINGER_RUN_LOG": log,
           "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.pathsep
           + os.environ.get("PYTHONPATH", "")}
    with open(log, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env, cwd=os.getcwd())
    print(f"started in the background (pid {proc.pid}): us {' '.join(args)}\n"
          f"log: {log}\nfollow: tail -f '{log}'\nto resume after a stop, run the same command again")
    return 0
