"""Runtime records and estimates.

Every computed stage appends one line to a runtime log (default ~/.cache/ultrasinger/runtimes.jsonl,
override with ULTRASINGER_RUNTIME_LOG): stage, parameters, device, CPU count, audio length, seconds,
peak memory, code version. ``estimate()`` fits seconds = a + b * audio_seconds per stage (same
stage, device and parameters; falls back to same stage and device) and sums a preset.
(`us estimate`).
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid

DEFAULT_LOG = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "runtimes.jsonl")


def log_path() -> str:
    return os.environ.get("ULTRASINGER_RUNTIME_LOG", DEFAULT_LOG)


def record(entry: dict) -> None:
    path = log_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}, default=str) + "\n")
    except OSError:
        pass  # runtime records are a convenience, never a reason to fail a run


KEEP = 50                       # records per (stage, device, parameters) used by the fit; older ones go
COMPACT_BYTES = 32 * 2**20      # the log is compacted to the last KEEP per key above this size
_MEM: dict = {"path": None, "offset": 0, "by": {}}   # (stage, device) -> [(params json, audio s, seconds)]
_LOCK = threading.Lock()        # songs run in threads: one reader / compactor at a time


def _key_params(r: dict) -> str:
    return json.dumps(r.get("params"), sort_keys=True, default=str)


def _refresh() -> dict:
    """The records by (stage, device), read once per process and then only the lines appended since
    (every stage call asks for an estimate; re-reading the whole log each time cost seconds). Never
    raises: runtime records are a convenience."""
    with _LOCK:
        try:
            return _refresh_locked()
        except (OSError, ValueError):
            return _MEM["by"]


def _refresh_locked() -> dict:
    path = log_path()
    try:
        size = os.path.getsize(path)
    except OSError:
        return {}
    if _MEM["path"] != path or size < _MEM["offset"]:          # other log, or compacted meanwhile
        _MEM.update(path=path, offset=0, by={})
    if size > COMPACT_BYTES and _MEM["offset"] == 0:
        compact()
        size = os.path.getsize(path)
    if size > _MEM["offset"]:
        with open(path, encoding="utf-8") as f:
            f.seek(_MEM["offset"])
            chunk = f.read()
        end = chunk.rfind("\n") + 1                           # a line being written stays for later
        for line in chunk[:end].splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("audio_seconds") and r.get("seconds") is not None:
                _MEM["by"].setdefault((r.get("stage"), r.get("device")), []).append(
                    (_key_params(r), float(r["audio_seconds"]), float(r["seconds"])))
        _MEM["offset"] += len(chunk[:end].encode("utf-8"))
    return _MEM["by"]


def compact() -> None:
    """Keep the last KEEP records per (stage, device, parameters): all the fit ever uses. Called under
    _LOCK; other processes may compact at the same time (each writes its own temporary file)."""
    path = log_path()
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return
    keep, seen = [], {}
    for line in reversed(lines):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        k = (r.get("stage"), r.get("device"), _key_params(r))
        if seen.get(k, 0) < KEEP:
            seen[k] = seen.get(k, 0) + 1
            keep.append(line if line.endswith("\n") else line + "\n")
    tmp = f"{path}.tmp{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(reversed(keep))
        os.replace(tmp, path)
    except OSError:
        if os.path.exists(tmp):
            os.unlink(tmp)
        return
    _MEM.update(path=path, offset=0, by={})


def audio_seconds(path) -> float | None:
    try:
        import soundfile
        return float(soundfile.info(path).duration)
    except Exception:
        try:
            import librosa
            return float(librosa.get_duration(path=path))
        except Exception:
            return None


def _fit(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least squares seconds = a + b * audio_seconds; with one length only: proportional."""
    xs = [x for x, _ in points]
    if len(points) == 1 or max(xs) - min(xs) < 1.0:
        ratio = sorted(y / max(x, 1e-6) for x, y in points)[len(points) // 2]
        return 0.0, ratio
    n = len(points)
    mx, my = sum(xs) / n, sum(y for _, y in points) / n
    b = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    if a < 0:  # no negative fixed cost: refit through the origin
        a, b = 0.0, sum(x * y for x, y in points) / sum(x * x for x in xs)
    return a, max(b, 0.0)


def estimate(stages, seconds: float, device: str = "cpu"):
    """Per stage (id, estimated seconds or None, number of records used) and the total."""
    by = _refresh()
    rows, total = [], 0.0
    for st in stages:
        recs = by.get((st.name, device), [])
        params = json.dumps(_params(st), sort_keys=True, default=str)
        pool = [r for r in recs if r[0] == params] or recs
        if not pool:
            rows.append((st.id, None, 0))
            continue
        a, b = _fit([(x, y) for _, x, y in pool[-KEEP:]])
        est = a + b * seconds
        rows.append((st.id, est, len(pool)))
        total += est
    return rows, total


def _params(st) -> dict:
    import dataclasses
    return dataclasses.asdict(st.params)
