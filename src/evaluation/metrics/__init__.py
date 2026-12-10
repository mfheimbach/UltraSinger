"""Metrics: a generated chart against the reference chart.

Pure functions (two charts in, numbers out; nothing here knows the pipeline), grouped in families,
each registered with its parameters (registry.py). experiments.yaml can override parameters
(`metrics:`); the objective (`objective:`) names metrics. Results are stored per metric version:
the code of this package plus the resolved parameters, so a changed metric or parameter is
recomputed from the stored charts, never from a pipeline run.

  frames          voicing, pitch class, USDX-like scores, overall offset (10 ms grid)  frames.py
  onsets, con     onset matching; COn / COnP / COnPOff note F1s                       notes.py
  timing, lines   start and end scores; line starts                                     notes.py
  lyrics          word and character error rate                                         lyrics.py
  note_score      the objective: soft note F1 over a one-to-one note pairing            note_score.py
  time_pitch_iou  time both sing the same pitch class over time either sings            frames.py
  style           octave agreement, words under the right notes, repeated lines, notes per word, line
                  lengths and starts (adapted from MrDix's chart benchmark)                style.py
  text            metrics/text (your workspace) on the whole chart: words_sound, ...  evaluation/textmetrics.py
"""

from __future__ import annotations

import hashlib
import json
import os

from evaluation.metrics import frames, lyrics, note_score as _ns, notes, style  # noqa: F401  (register the families)
from evaluation.metrics.notes import boundary_score, con_metrics  # noqa: F401
from evaluation.metrics.note_score import note_pairing, note_score  # noqa: F401
from evaluation.metrics.registry import FAMILIES, resolve
from evaluation.usdx import Song

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(gt: Song, pred: Song, params: dict | None = None) -> dict:
    """Every family's metrics; params: {family: {param: value}} over the defaults."""
    p = resolve(params)
    from evaluation.usdx import crop, played_window
    w = played_window(gt)
    if w is not None:                                 # only the part the game plays (#START/#END) is judged
        gt, pred = crop(gt, w), crop(pred, w)
    out: dict = {}
    for fam in sorted(FAMILIES.values(), key=lambda f: f.order):
        out.update(fam.fn(gt, pred, **p[fam.name]))
    if p.get("text"):                                 # metrics/text on the whole chart (words_sound, ...)
        from evaluation import textmetrics
        out.update(textmetrics.chart_values(p["text"], gt, pred))
    return out


def version(params: dict | None = None) -> str:
    """The metric version: this package's code, the chart reader's, and the resolved parameters."""
    h = hashlib.sha1()
    for name in sorted(os.listdir(HERE)):
        if name.endswith(".py"):
            with open(os.path.join(HERE, name), "rb") as f:
                h.update(name.encode() + f.read())
    with open(os.path.join(os.path.dirname(HERE), "usdx.py"), "rb") as f:
        h.update(f.read())
    h.update(json.dumps(resolve(params), sort_keys=True, default=str).encode())
    if (params or {}).get("text"):                   # text metrics: the runner's code (the workspace's hash is in params)
        from evaluation import textmetrics
        with open(textmetrics.__file__, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]
