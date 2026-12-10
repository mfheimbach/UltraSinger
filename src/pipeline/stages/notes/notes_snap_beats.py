"""Shim for stage `notes.snap_beats` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class NotesSnapBeats(Stage):
    """notes -> their starts on the song's beat grid (modules.Midi.beat_snap; stage beats first)."""
    name = "notes.snap_beats"
    inputs = {"notes": "notes", "beats": "beats"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        divs: str
        max_shift: float
        min_r: float
        min_len: float

    def run(self, ctx, notes, beats):
        from modules.Midi.beat_snap import snap
        p = self.params
        divs = [int(d) for d in p.divs.split(",")]
        moved, div, r = snap(notes, beats["times"], divs, p.max_shift, p.min_r, p.min_len)
        logging.getLogger("ultrasinger.stages").info(
            f"beat grid: {div} per beat (concentration {r:.2f}), {moved} of {len(notes)} notes starts moved")
        return {"notes": notes}
