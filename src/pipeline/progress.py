"""Progress records for long work: log lines with elapsed time and estimates.

Off for a single song (`us run`, unless --progress), on for experiments, tuning and checks (they set
it before any worker starts; workers inherit it). In a long run these lines go to the run's log; the
screen shows the bars (pipeline.bars).

  heartbeat(label, expected)  around a call that cannot report steps (a model call, a subprocess):
                              a line every `every` seconds once it has run `first` seconds
  fmt(seconds)                1h02m / 5m03s / 42s
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time

ENV = "ULTRASINGER_PROGRESS"
log = logging.getLogger("ultrasinger.progress")


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def enable(on: bool = True) -> None:
    os.environ[ENV] = "1" if on else "0"


def fmt(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(max(0.0, seconds)))
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s}s"


def expected_text(elapsed: float, expected: float | None) -> str:
    if not expected:
        return f"{fmt(elapsed)} elapsed"
    if elapsed <= expected:
        return f"{fmt(elapsed)} of ~{fmt(expected)} expected, ~{fmt(expected - elapsed)} left"
    return f"{fmt(elapsed)}, longer than the ~{fmt(expected)} expected"


@contextlib.contextmanager
def heartbeat(label: str, expected: float | None = None, context: str = "", first: float = 60.0,
              every: float = 60.0, force: bool = False):
    """Report `label` as still running every `every` seconds after `first` seconds (when enabled)."""
    if not (force or enabled()):
        yield
        return
    stop = threading.Event()
    t0 = time.time()

    def beat():
        if stop.wait(first):
            return
        while True:
            extra = f"; {context() if callable(context) else context}" if context else ""
            log.info(f"{label}: running, {expected_text(time.time() - t0, expected)}{extra}")
            if stop.wait(every):
                return
    th = threading.Thread(target=beat, daemon=True, name=f"heartbeat {label}")
    th.start()
    try:
        yield
    finally:
        stop.set()
