"""Results store: every chart the engine produced and every metric of it, as Parquet (R: arrow).

    results/charts/part-*.parquet   song, gt_sha, key, label, config (json), device, chart, seconds, created
    results/metrics/part-*.parquet  song, gt_sha, key, metrics_version, metric, value
    results/steps/part-*.parquet    song, gt_sha, key, metrics_version, position, step, artifact, metric, value
                                    (intermediate artifacts after each step against the chart: checkpoints)
    results/steps/views/<song>/<gt_sha>-<key>.json.gz   what each checkpoint artifact was (evaluation.lines.view),
                                    so the lines of every step can be drawn without a run

`key` identifies what produced a chart: the resolved pipeline (every step's stage, version, values and
code fingerprint) plus the device; the same key never needs computing twice. Metrics are keyed by the
metrics code version too, so changed metrics are recomputed from the stored chart, not by rerunning the
pipeline; a new objective is only a query. Writers append new part files (no rewrite, safe to interrupt).
"""

from __future__ import annotations

import os
import threading
import time
import uuid

import pandas as pd

CHART_COLS = ["song", "gt_sha", "key", "label", "config", "device", "chart", "seconds", "created"]
METRIC_COLS = ["song", "gt_sha", "key", "metrics_version", "metric", "value"]
STEP_COLS = ["song", "gt_sha", "key", "metrics_version", "position", "step", "artifact", "metric", "value"]


def views_path(root: str, song: str, gt_sha: str, key: str) -> str:
    import re
    name = re.sub(r"[^\w.-]+", "_", song).strip("_")[:120] or "song"
    return os.path.join(os.path.abspath(root), "steps", "views", name, f"{gt_sha[:16]}-{key}.json.gz")


def read_views(root: str, song: str, gt_sha: str, key: str) -> list[dict] | None:
    """[{position, step, artifact, data}] of a measured run (evaluation.lines.view), or None."""
    import gzip
    import json
    path = views_path(root, song, gt_sha, key)
    if not os.path.isfile(path):
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)["steps"]


class Store:
    def __init__(self, root: str, flush_every: int = 50):
        self.root = os.path.abspath(root)
        self.flush_every = flush_every
        self._lock = threading.Lock()
        self._new_charts: list[dict] = []
        self._new_metrics: list[dict] = []
        self._new_steps: list[dict] = []
        self.charts = self._read("charts", CHART_COLS)
        self.metrics = self._read("metrics", METRIC_COLS)
        steps = self._read("steps", STEP_COLS)
        self._step_index: dict = {}
        for r in steps.itertuples():
            self._step_index.setdefault((r.song, r.gt_sha, r.key, r.metrics_version), []).append(
                (int(r.position), r.step, r.artifact, r.metric, float(r.value)))
        self._chart_index = {(r.song, r.gt_sha, r.key): r.chart for r in self.charts.itertuples()}
        self._metric_index: dict = {}
        for r in self.metrics.itertuples():
            self._metric_index.setdefault((r.song, r.gt_sha, r.key, r.metrics_version), {})[r.metric] = r.value

    def _read(self, table: str, cols: list[str]) -> pd.DataFrame:
        d = os.path.join(self.root, table)
        files = sorted(f for f in os.listdir(d) if f.endswith(".parquet")) if os.path.isdir(d) else []
        if not files:
            return pd.DataFrame(columns=cols)
        return pd.concat([pd.read_parquet(os.path.join(d, f)) for f in files], ignore_index=True)

    def chart(self, song: str, gt_sha: str, key: str) -> str | None:
        return self._chart_index.get((song, gt_sha, key))

    def metric_values(self, song: str, gt_sha: str, key: str, version: str) -> dict | None:
        return self._metric_index.get((song, gt_sha, key, version))

    def step_values(self, song: str, gt_sha: str, key: str, version: str) -> list[tuple] | None:
        """[(position, step, artifact, metric, value)] or None when the steps were not measured."""
        return self._step_index.get((song, gt_sha, key, version))

    def views(self, song: str, gt_sha: str, key: str) -> list[dict] | None:
        return read_views(self.root, song, gt_sha, key)

    def has_views(self, song: str, gt_sha: str, key: str) -> bool:
        return os.path.isfile(views_path(self.root, song, gt_sha, key))

    def put_views(self, song: str, gt_sha: str, key: str, steps: list[dict]) -> None:
        import gzip
        import json
        path = views_path(self.root, song, gt_sha, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"song": song, "gt_sha": gt_sha, "key": key, "steps": steps}, f, separators=(",", ":"))
        os.replace(tmp, path)

    def put_steps(self, song: str, gt_sha: str, key: str, version: str, rows: list[tuple]) -> None:
        with self._lock:
            mk = (song, gt_sha, key, version)
            if mk in self._step_index:
                return
            self._step_index[mk] = list(rows)
            self._new_steps += [{"song": song, "gt_sha": gt_sha, "key": key, "metrics_version": version, "position": pos,
                                 "step": step, "artifact": art, "metric": m, "value": _num(v)} for pos, step, art, m, v in rows]

    def put(self, song: str, gt_sha: str, key: str, label: str, config: str, device: str, chart: str | None,
            seconds: float | None, version: str, values: dict, replace: bool = False) -> None:
        """replace: a fresh run of a stored configuration; its chart and values take the stored ones' place
        (later rows win when the store is read)."""
        with self._lock:
            if replace:
                self._chart_index.pop((song, gt_sha, key), None)
                self._metric_index.pop((song, gt_sha, key, version), None)
            if chart is not None and (song, gt_sha, key) not in self._chart_index:
                self._chart_index[(song, gt_sha, key)] = chart
                self._new_charts.append({"song": song, "gt_sha": gt_sha, "key": key, "label": label,
                                         "config": config, "device": device, "chart": chart,
                                         "seconds": seconds, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
            mk = (song, gt_sha, key, version)
            if mk not in self._metric_index:
                self._metric_index[mk] = dict(values)
                self._new_metrics += [{"song": song, "gt_sha": gt_sha, "key": key, "metrics_version": version,
                                       "metric": m, "value": _num(v)} for m, v in values.items()]
            if len(self._new_charts) >= self.flush_every or len(self._new_metrics) >= 40 * self.flush_every:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        for table, rows, cols in (("charts", self._new_charts, CHART_COLS), ("metrics", self._new_metrics, METRIC_COLS),
                                  ("steps", self._new_steps, STEP_COLS)):
            if not rows:
                continue
            d = os.path.join(self.root, table)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"part-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.parquet")
            tmp = path + ".tmp"
            pd.DataFrame(rows, columns=cols).to_parquet(tmp, index=False)
            os.replace(tmp, path)
            rows.clear()


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")
