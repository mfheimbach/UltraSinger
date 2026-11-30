"""One logging setup for the whole program, third-party output included.

Sources and where they go:
- our modules: ``logging.getLogger("ultrasinger.<area>")``
- Python warnings (``warnings.warn`` in libraries): captured as ``py.warnings`` records
- other libraries' loggers (lightning, whisperx, pyannote, ...): the root logger
- anything printed while a stage runs, by Python or C code or subprocesses (progress bars,
  ffmpeg, onnxruntime): captured at the file-descriptor level and logged per line (DEBUG)

Console (stdout): our INFO messages (WARNING with --quiet), each distinct third-party warning
once per run in one line, and errors. ``debug`` mode shows everything live instead.
Per run: ``run_log.jsonl`` with every record (third-party included), plus structured stage
events (``stage``, ``event`` = start|cached|done|failed|contract, ``seconds``, ``peak_rss_mb``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import tempfile
import time

ROOT = "ultrasinger"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_state = {"configured": False, "verbose": True, "debug": False, "console": None}


def get(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith(ROOT) else f"{ROOT}.{name}")


def _ours(record) -> bool:
    return record.name == ROOT or record.name.startswith(ROOT + ".")


_WARN = re.compile(r"^(?P<path>.+?):\d+: (?P<cat>\w+): ?(?P<msg>.*)", re.S)


def _short(msg: str) -> str:
    """One line for the console: 'UserWarning (torchaudio): first line of the message' for Python
    warnings, the first meaningful line for anything else."""
    msg = _ANSI.sub("", msg)
    m = _WARN.match(msg)
    origin = ""
    if m:
        path = m.group("path").replace("\\", "/")
        pkg = path.split("site-packages/", 1)[1].split("/", 1)[0] if "site-packages/" in path \
            else os.path.splitext(os.path.basename(path))[0]
        origin, msg = f"{m.group('cat')} ({pkg}): ", m.group("msg")
    lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
    first = next((ln for ln in lines if not ln.startswith(("warnings.warn", "File ", "s = ", "Traceback"))),
                 lines[0] if lines else "")
    return (origin + first)[:180]


_NUM = re.compile(r"\[\d+\]|-?\d+(\.\d+)?")


def _kind(record) -> str:
    """A repeated warning's identity: logger + text with numbers and indices blanked."""
    return record.name + ":" + _NUM.sub("#", record.getMessage().split(";")[0])


_repeats: dict[str, int] = {}


def repeats_summary(clear: bool = True) -> list[str]:
    """Lines describing warnings that were shown once and then only counted."""
    out = [f"{n}x more: {k.split(':', 1)[1]}" for k, n in sorted(_repeats.items(), key=lambda kv: -kv[1]) if n]
    if clear:
        _repeats.clear()
    return out


SEEN_ENV = "ULTRASINGER_SEEN_WARNINGS"     # folder shared by the main process and its workers


def _first_time(key: str, seen: set) -> bool:
    """True the first time a warning kind shows in this run, across the main process and every worker
    (workers are replaced, so a per-process memory would repeat warnings for every song)."""
    if key in seen:
        return False
    seen.add(key)
    folder = os.environ.get(SEEN_ENV)
    if not folder:
        return True
    import hashlib
    try:
        os.close(os.open(os.path.join(folder, hashlib.sha1(key.encode()).hexdigest()), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False
    except OSError:
        return True


class _ConsoleFilter(logging.Filter):
    """Our records by level, but contract warnings and fallbacks once per kind (then counted, see
    repeats_summary); third-party records: errors always, warnings once per distinct text.
    Captured stage output (ultrasinger.stage.*.output, DEBUG) only shows in debug mode."""

    def __init__(self):
        super().__init__()
        self.seen = set()

    def filter(self, record):
        if _state["debug"]:
            return True
        if _ours(record):
            if record.levelno == logging.WARNING and (getattr(record, "event", None) in ("contract", "stale_code")
                                                      or record.getMessage().startswith("FALLBACK")):
                key = _kind(record)
                if not _first_time(key, self.seen):
                    _repeats[key] = _repeats.get(key, 0) + 1
                    return False
                _repeats.setdefault(key, 0)
            return record.levelno >= (logging.INFO if _state["verbose"] else logging.WARNING)
        if record.levelno >= logging.ERROR:
            return True
        if record.levelno >= logging.WARNING:
            return _first_time(_short(record.getMessage()), self.seen)
        return False


class _ConsoleFormatter(logging.Formatter):
    def format(self, record):
        from modules.console_colors import ULTRASINGER_HEAD
        msg = record.getMessage() if (_ours(record) or _state["debug"]) else _short(record.getMessage())
        if not _ours(record) and record.name != "py.warnings":
            msg = f"[{record.name}] {msg}"
        elif record.levelno >= logging.WARNING:
            msg = f"{record.levelname.lower()}: {msg}"
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        head = ULTRASINGER_HEAD if sys.stderr.isatty() else "[UltraSinger]"     # no colour codes in log files
        return f"{stamp} {head} {msg}"


class _JsonFormatter(logging.Formatter):
    FIELDS = ("stage", "event", "seconds", "compute_seconds", "peak_rss_mb", "cache_key")

    def format(self, record):
        out = {"t": round(record.created, 3), "level": record.levelname, "logger": record.name,
               "msg": _ANSI.sub("", record.getMessage())}
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        for k in self.FIELDS:
            if hasattr(record, k):
                out[k] = getattr(record, k)
        return json.dumps(out, ensure_ascii=False)


def setup(verbose: bool = True, debug: bool = False) -> None:
    """Console handler on the root logger (idempotent). It writes to a duplicate of the original
    stdout, so it stays visible while stages capture file descriptors 1 and 2."""
    _state["verbose"], _state["debug"] = verbose, debug
    if _state["configured"]:
        return
    if not os.environ.get(SEEN_ENV):        # the main process: one folder for this run, inherited by workers
        import atexit
        import shutil
        import tempfile
        folder = tempfile.mkdtemp(prefix="us_warnings_")
        os.environ[SEEN_ENV] = folder
        pid = os.getpid()
        atexit.register(lambda: os.getpid() == pid and shutil.rmtree(folder, ignore_errors=True))
    root = logging.getLogger()
    stream = os.fdopen(os.dup(sys.__stdout__.fileno()), "w", buffering=1, encoding="utf-8", errors="replace")
    h = logging.StreamHandler(stream)
    h.set_name("ultrasinger-console")
    h.addFilter(_ConsoleFilter())
    h.setFormatter(_ConsoleFormatter())
    root.addHandler(h)
    root.setLevel(logging.INFO)
    logging.getLogger(ROOT).setLevel(logging.DEBUG)
    logging.getLogger(ROOT).propagate = True
    logging.captureWarnings(True)  # Python's default filters stay (ResourceWarning etc. ignored)
    _state["configured"], _state["console"] = True, stream


def console(msg: str) -> None:
    """A line straight to the console (progress); visible while stages capture stdout."""
    stream = _state.get("console") or sys.__stdout__
    stream.write(msg + "\n")
    stream.flush()


@contextlib.contextmanager
def run_logging(path: str, verbose: bool = True, debug: bool = False):
    """Write every record of this run (ours and third-party) to a JSONL file."""
    setup(verbose, debug)
    for h in logging.getLogger().handlers:
        for f in h.filters:
            if isinstance(f, _ConsoleFilter):
                f.seen.clear()
    open(path, "w").close()
    # mode "a": some libraries call logging.config.dictConfig, which closes every handler;
    # an append-mode FileHandler reopens itself on the next record, a "w" one stays silent
    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.addHandler(fh)
    try:
        yield
    finally:
        root.removeHandler(fh)
        fh.close()


def peak_rss_mb() -> float | None:
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 1024 if sys.platform != "darwin" else kb / 1024 / 1024, 1)
    except Exception:
        return None


@contextlib.contextmanager
def _capture_fds(logger: logging.Logger):
    """Redirect fd 1 and 2 (Python, C libraries, subprocesses) into a temp file; log its lines."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    tmp = tempfile.TemporaryFile(mode="w+b")
    os.dup2(tmp.fileno(), 1)
    os.dup2(tmp.fileno(), 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        tmp.seek(0)
        text = tmp.read().decode("utf-8", errors="replace")
        tmp.close()
        for line in text.split("\n"):
            line = _ANSI.sub("", line.split("\r")[-1]).strip()  # progress bars: last state only
            if line:
                logger.debug(line)


@contextlib.contextmanager
def stage_scope(stage_id: str, cache_key: str | None, verbose: bool, capture: bool = True):
    """Log start/done/failed with duration and memory; route everything printed into the log.
    capture False: the stage runs in a worker process, which captures its own output (file descriptors
    are process-wide, so threads of this process must not redirect them)."""
    logger = get(f"stage.{stage_id}")
    t0 = time.time()
    logger.info(f"{stage_id} ...", extra={"stage": stage_id, "event": "start", "cache_key": cache_key})
    capture = contextlib.nullcontext() if _state["debug"] or not capture else _capture_fds(get(f"stage.{stage_id}.output"))
    info: dict = {}               # the caller may set info["compute"]: the stage's own seconds
    try:
        with capture:
            yield info
    except Exception:
        logger.exception(f"{stage_id} failed", extra={"stage": stage_id, "event": "failed",
                                                      "seconds": round(time.time() - t0, 2)})
        raise
    wall = time.time() - t0
    compute = info.get("compute")
    shown = f"{compute:.1f}s ({wall:.1f}s with dispatch and queueing)" if compute is not None and wall - compute > 0.5 \
        else f"{wall:.1f}s"
    logger.info(f"{stage_id}: {shown}",
                extra={"stage": stage_id, "event": "done", "seconds": round(wall, 2), "compute_seconds": compute,
                       "peak_rss_mb": peak_rss_mb(), "cache_key": cache_key})
