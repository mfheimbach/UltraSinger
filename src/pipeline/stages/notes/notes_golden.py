"""Shim for stage `notes.golden` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class Golden(Stage):
    """notes -> held notes on a steady pitch marked golden ("*"; the games give them extra points): longest
    first, at most `share` of the notes, spread by min_spacing. Charts use them for held, showy notes;
    golden_f1 (style metrics) measures where ours and the chart's agree."""
    name = "notes.golden"
    inputs = {"notes": "notes", "pitch": "pitch"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        share: float
        min_seconds: float
        max_wobble: float
        min_spacing: float

    def run(self, ctx, notes, pitch):
        from modules.Midi.note_ops import mark_golden
        p = self.params
        n = mark_golden(notes, pitch.times, pitch.frequencies, p.share, p.min_seconds, p.max_wobble, p.min_spacing)
        logging.getLogger("ultrasinger.stages").info(f"notes.golden: {n} of {len(notes)} notes golden")
        return {"notes": notes}
