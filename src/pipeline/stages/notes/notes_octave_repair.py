"""Shim for stage `notes.octave_repair` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class OctaveRepair(Stage):
    """notes -> notes far from their neighbours' pitch (more than threshold semitones from the median of
    `window` notes on each side, on both sides: a lone jump) move by whole octaves towards it: octave errors
    of the pitch track. The
    score folds octaves; octave_agree (style metrics) and the games see them."""
    name = "notes.octave_repair"
    inputs = {"notes": "notes"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        window: int
        threshold: float

    def run(self, ctx, notes):
        from modules.Midi.note_ops import repair_octaves
        moved = repair_octaves(notes, self.params.window, self.params.threshold)
        logging.getLogger("ultrasinger.stages").info(f"notes.octave_repair: {moved} of {len(notes)} notes moved by octaves")
        return {"notes": notes}
