"""Live progress of a long run: three bars, drawn in the terminal and kept in a status file.

    ━━━━━━━━━━━━━━━──────────────  2/6 · 1h10m left   tune · ROSVOT settings · trial 3/6
    ━━━━━━━━━━━━━━━━━━━━━━━──────  41/50 · 6m left     songs · rosvot 0.75 | Agnes - Release Me (+5)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━──  52s / ~58s          Agnes - Release Me | segment.rosvot · step 12/21

Line 1: what the command is doing (tuning group and trial, experiment, check), with the whole run's
estimate when the command says how many jobs it expects (expect()): jobs done of expected, time left
from the recent throughput, and the clock time it ends. Line 2: the jobs of the current batch, with the
song started last. Line 3: the longest-running stage right now.

A run (us exp | tune | check --values/--soak) opens a session(): the state is written to the run's
status file every second; in a terminal the bars are drawn live at the bottom and print() puts text
above them. `us follow` draws the same bars from the status file of a run in the background. Lines
with timestamps go to the run's log (pipeline.log), not to the screen.

Calls are no-ops outside a session, so the pipeline and the engine call them unconditionally.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time

WIDTH = 30          # bar characters
_lock = threading.Lock()
_S: dict | None = None
_live = None        # rich Live while drawing in this terminal


def active() -> bool:
    return _S is not None


def _state() -> dict:
    now = time.time()
    return {"pid": os.getpid(), "t0": now, "finished": False,
            "run": {"title": "", "detail": "", "total": None, "done": 0, "jobs": None, "jobs_done": 0, "upper": False},
            "finished_at": [],
            "songs": {"total": 0, "done": 0, "failed": 0, "running": 0, "current": "", "t0": now},
            "stages": {}}


# ----------------------------------------------------------------------------- state

def run(title: str | None = None, total: int | None = None, done: int | None = None,
        detail: str | None = None) -> None:
    """Line 1: the run's own steps (done of total; the estimate is over the whole run)."""
    if _S is None:
        return
    with _lock:
        r = _S["run"]
        if title is not None:
            r["title"] = title
        if total is not None:
            r["total"] = total
        if done is not None:
            r["done"] = done
        if detail is not None:
            r["detail"] = detail


def expect(jobs: int, upper_bound: bool = False) -> None:
    """The whole run's expected number of jobs (song x configuration), revised as the command learns
    more (a tuning group that stops early); upper_bound: it may finish with fewer."""
    if _S is None:
        return
    with _lock:
        _S["run"]["jobs"] = int(jobs)
        _S["run"]["upper"] = bool(upper_bound)


def songs(total: int) -> None:
    """Line 2: a new batch of `total` jobs."""
    if _S is None:
        return
    with _lock:
        _S["songs"] = {"total": total, "done": 0, "failed": 0, "running": 0, "current": "", "t0": time.time()}


def skipped(n: int) -> None:
    """n jobs of the batch will not run (early stop): out of the batch and the run's expected jobs."""
    if _S is None or n <= 0:
        return
    with _lock:
        _S["songs"]["total"] = max(_S["songs"]["done"], _S["songs"]["total"] - n)
        _S["run"]["jobs"] = max(_S["run"]["jobs_done"], _S["run"]["jobs"] - n)


def song_started(text: str) -> None:
    if _S is None:
        return
    with _lock:
        _S["songs"]["running"] += 1
        _S["songs"]["current"] = text


def song_done(failed: bool = False) -> None:
    if _S is None:
        return
    with _lock:
        s = _S["songs"]
        s["done"] += 1
        s["running"] = max(0, s["running"] - 1)
        s["failed"] += int(failed)
        _S["run"]["jobs_done"] += 1
        _S["finished_at"].append(time.time())
        del _S["finished_at"][:-500]            # the recent throughput is all the estimate needs


def stage_started(key: str, text: str, expected: float | None = None) -> None:
    """Line 3: a stage started computing (cached stages don't show)."""
    if _S is None:
        return
    with _lock:
        _S["stages"][key] = {"text": text, "t0": time.time(), "expected": expected}


def stage_finished(key: str) -> None:
    if _S is None:
        return
    with _lock:
        _S["stages"].pop(key, None)


def snapshot() -> dict:
    with _lock:
        return json.loads(json.dumps({**(_S or _state()), "now": time.time()}))


# ----------------------------------------------------------------------------- drawing

def _fmt(seconds: float | None) -> str:
    from pipeline.progress import fmt
    return fmt(seconds)


def _eta(done: int, total: int | None, elapsed: float) -> str:
    if not total or not done or done >= total:
        return _fmt(elapsed) if not done or not total else "done"
    return f"{_fmt(elapsed / done * (total - done))} left"


WINDOW = 1200                   # s of recent finished jobs the throughput is measured on


def run_estimate(snap: dict) -> tuple[float | None, str]:
    """The whole run: fraction of expected jobs done, and 'N/M jobs · ~T left (ends HH:MM)' from the
    throughput of the last WINDOW seconds (all of the run while it is shorter)."""
    import datetime
    r, now = snap["run"], snap["now"]
    total, done = r.get("jobs"), r.get("jobs_done", 0)
    if not total:
        return None, ""
    total = max(total, done)
    times = [t for t in snap.get("finished_at", []) if t >= now - WINDOW]
    if len(times) >= 5 and now - times[0] > 60:
        rate = len(times) / (now - times[0])
    elif done:
        rate = done / max(1.0, now - snap["t0"])
    else:
        return 0.0, f"0/{total} jobs"
    left = (total - done) / rate if rate > 0 else None
    upto = "≤" if r.get("upper") else ""
    if left is None or done >= total:
        return 1.0, f"{done}/{total} jobs"
    end = datetime.datetime.fromtimestamp(now + left).strftime("%H:%M")
    return done / total, f"{done}/{upto}{total} jobs · ~{_fmt(left)} left (ends ~{end})"


def lines(snap: dict) -> list[tuple[float | None, str, str]]:
    """The three bars as (fraction or None when unknown, numbers, text)."""
    now = snap["now"]
    r, s = snap["run"], snap["songs"]
    out = []
    frac, nums = run_estimate(snap)
    if not nums:
        frac = r["done"] / r["total"] if r["total"] else None
        nums = f"{r['done']}/{r['total']} · {_eta(r['done'], r['total'], now - snap['t0'])}" if r["total"] \
            else _fmt(now - snap["t0"])
    steps = f"step {min(r['done'] + 1, r['total'])} of {r['total']}" if r["total"] and r.get("jobs") else ""
    out.append((frac, nums, " · ".join(x for x in (r["title"], steps, r["detail"]) if x) or "starting"))
    if s["total"]:
        more = f" (+{s['running'] - 1})" if s["running"] > 1 else ""
        failed = f", {s['failed']} failed" if s["failed"] else ""
        out.append((s["done"] / s["total"], f"{s['done']}/{s['total']}{failed} · {_eta(s['done'], s['total'], now - s['t0'])}",
                    f"songs · {s['current']}{more}" if s["current"] else "songs"))
    else:
        out.append((0.0, "", "songs"))
    stages = sorted(snap["stages"].values(), key=lambda st: st["t0"])
    if stages:
        st = stages[0]                                   # the longest-running one
        el, exp = now - st["t0"], st["expected"]
        more = f" (+{len(stages) - 1} running)" if len(stages) > 1 else ""
        out.append((min(1.0, el / exp) if exp else None, f"{_fmt(el)} / ~{_fmt(exp)}" if exp else _fmt(el),
                    st["text"] + more))
    else:
        out.append((0.0, "", "step"))
    return out


def bar(frac: float | None, now: float, width: int = WIDTH):
    """A bar as rich Text; unknown length: a segment moving back and forth."""
    from rich.text import Text
    if frac is None:
        seg = max(3, width // 6)
        pos = int(now * 8) % (2 * (width - seg))
        pos = pos if pos < width - seg else 2 * (width - seg) - pos
        return Text.assemble(("─" * pos, "grey35"), ("━" * seg, "cyan"), ("─" * (width - seg - pos), "grey35"))
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return Text.assemble(("━" * n, "green" if n == width else "magenta"), ("─" * (width - n), "grey35"))


def table(snap: dict):
    from rich.table import Table
    t = Table.grid(padding=(0, 1), expand=True)
    t.add_column(no_wrap=True, width=WIDTH)
    t.add_column(no_wrap=True, width=44)
    t.add_column(no_wrap=True, overflow="ellipsis", ratio=1)
    for frac, nums, text in lines(snap):
        t.add_row(bar(frac, snap["now"]), nums, text)
    return t


def print(text: str) -> bool:  # noqa: A001  (the bars' own print: text above the bars)
    """Show text above the live bars; False when not drawing (the caller prints itself)."""
    live = _live
    if live is None:
        return False
    live.console.print(text, markup=False, highlight=False, soft_wrap=True)
    return True


# ----------------------------------------------------------------------------- session

def status_path(log_path: str) -> str:
    return os.path.splitext(log_path)[0] + ".status.json"


def read_status(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            snap = json.load(f)
    except (OSError, ValueError):
        return None
    snap["now"] = time.time()
    return snap


def _write(path: str, finished: bool = False) -> None:
    snap = snapshot()
    snap["finished"] = finished
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False)
    os.replace(tmp, path)


@contextlib.contextmanager
def session(status_file: str, stream=None):
    """Track a run's progress; `stream` (a terminal): draw the bars there while it runs."""
    global _S, _live
    _S = _state()
    stop = threading.Event()

    def writer():
        while not stop.wait(1.0):
            with contextlib.suppress(OSError):
                _write(status_file)
    th = threading.Thread(target=writer, daemon=True, name="bars status")
    th.start()
    if stream is not None:
        from rich.console import Console
        from rich.live import Live
        _live = Live(get_renderable=lambda: table(snapshot()), console=Console(file=stream),
                     refresh_per_second=4, transient=False, redirect_stdout=False, redirect_stderr=False)
        _live.start()
    try:
        yield
    finally:
        stop.set()
        th.join(2)
        with contextlib.suppress(OSError):
            _write(status_file, finished=True)
        if _live is not None:
            _live.stop()
        _live, _S = None, None
