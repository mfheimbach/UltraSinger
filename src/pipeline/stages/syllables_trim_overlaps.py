"""Shim for stage `syllables.trim_overlaps` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class TrimOverlaps(Stage):
    """Syllables whose end runs past the next start are cut back to it: onsets are the reliable edge
    (bench: median onset error 46 ms, ends 115 ms and biased late). Does nothing without overlaps."""
    name = "syllables.trim_overlaps"
    inputs = {"syllables": "syllables|words"}
    outputs = {"syllables": "@syllables"}

    def run(self, ctx, syllables):
        from modules.Midi.note_ops import trim_overlaps
        out = trim_overlaps(syllables)
        cut = sum(1 for a, b in zip(syllables, out) if a.end != b.end)
        if cut:
            logging.getLogger("ultrasinger.stages").info(f"trimmed {cut} overlapping syllable end(s)")
        return {"syllables": out}
