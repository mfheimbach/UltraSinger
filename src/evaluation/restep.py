"""Step values from the stored views: when the metrics change, every measured step is scored again from
what it wrote (results/steps/views), without running the pipeline.

    rows = restep.rows(views, gt, chart_text, params)   # [(position, step, artifact, metric, value)]
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np

from evaluation import usdx


def from_view(artifact: str, data):
    """A stored view (evaluation.lines.view) back as what the step wrote, as far as the metrics read it."""
    kind = artifact.split(".", 1)[0]
    if kind == "words":
        return [NS(word=w, start=s, end=e) for s, e, w in data]
    if kind == "lyrics":
        return [{"plain": data.get("plain") or ""}]
    if kind == "syllables":
        return [NS(start=s, end=e, word=w, is_word_end=end) for s, e, w, end, *_ in data]   # 5th: placement
    if kind == "pitch":
        m = np.array([np.nan if x is None else x for x in data["m"]], float)
        voiced = ~np.isnan(m)
        f = np.where(voiced, 440.0 * 2 ** ((np.nan_to_num(m) - 69) / 12), 0.0)
        return NS(times=np.asarray(data["t"], float), frequencies=f, confidence=voiced.astype(float))
    if kind == "notes":
        import librosa
        from evaluation.metrics.steps import ULTRASTAR_C4_MIDI
        return [NS(note=librosa.midi_to_note(p + ULTRASTAR_C4_MIDI), start=a, end=b, word=w, line_start=ls, kind=k)
                for a, b, p, w, ls, k in data]
    raise ValueError(f"no view for {artifact}")


def rows(views: list[dict], gt: usdx.Song, chart: str | None, params: dict | None) -> list[tuple]:
    """Every stored checkpoint scored with the current metrics; a view that fails is left out (logged)."""
    import logging

    from evaluation import metrics
    from evaluation.metrics.steps import chart_subset, measure
    from evaluation.review import _parse
    out = []
    for v in views:
        art = v["artifact"]
        try:
            if art == "file.txt":
                if chart is None:
                    continue
                vals = chart_subset(metrics.evaluate(gt, _parse(chart), params))
            elif v.get("data") is None:
                continue
            else:
                vals = measure(art, from_view(art, v["data"]), gt, params)
        except Exception as e:  # noqa: BLE001  (one view never stops the others)
            logging.getLogger("ultrasinger.restep").warning(f"scoring {art} after {v['step']} again failed: {e!r}")
            continue
        out += [(v["position"], v["step"], art, m, x) for m, x in vals.items()]
    return out


def pending(plan: dict, overrides: list[str]) -> list[tuple]:
    """The measured runs of this configuration with no step values under the current metrics, newest run
    per song: [(song, gt_sha, key, chart text)]."""
    import os

    from evaluation import metrics
    from evaluation.songs import songs as select
    from evaluation.steps_report import _same, _table
    from evaluation.store import views_path
    root = plan["evaluation"]["results"]
    version = metrics.version(plan.get("metrics"))
    charts = _table(root, "charts", ["song", "gt_sha", "key", "config", "created", "chart"])
    if not len(charts):
        return []
    steps = _table(root, "steps", ["song", "gt_sha", "key", "metrics_version"])
    have = set(zip(*[steps[steps.metrics_version == version][c] for c in ("song", "gt_sha", "key")])) if len(steps) else set()
    mine = charts[[_same(c, overrides) for c in charts.config]]
    mine = mine[[(s, g, k) not in have and os.path.isfile(views_path(root, s, g, k))
                 for s, g, k in zip(mine.song, mine.gt_sha, mine.key)]]
    if not len(mine):
        return []
    latest = mine.sort_values("created").groupby("song").tail(1)
    train = {s.name: s for s in select(plan, {"split": "train"})}
    return [(song, sha, key, chart) for song, sha, key, chart in zip(latest.song, latest.gt_sha, latest.key, latest.chart)
            if song in train and train[song].gt_sha() == sha]


def score(plan: dict, item: tuple) -> None:
    """One pending run scored again and stored (visible to readers at once)."""
    from evaluation import metrics
    from evaluation.songs import songs as select
    from evaluation.store import Store
    song, sha, key, chart = item
    s = next(x for x in select(plan, {"split": "train"}) if x.name == song)
    store = Store(plan["evaluation"]["results"])
    store.put_steps(song, sha, key, metrics.version(plan.get("metrics")),
                    rows(store.views(song, sha, key), usdx.read(s.txt), chart, plan.get("metrics")))
    store.flush()


def refresh(plan: dict, overrides: list[str]) -> int:
    """Score again (from the stored views) every measured run of this configuration that has no step
    values under the current metrics, newest run per song; how many runs were scored."""
    todo = pending(plan, overrides)
    for item in todo:
        score(plan, item)
    return len(todo)
