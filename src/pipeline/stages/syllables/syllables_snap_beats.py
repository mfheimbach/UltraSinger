"""Shim for stage `syllables.snap_beats` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SyllablesSnapBeats(Stage):
    """syllables -> their starts on the song's beat grid (modules.Midi.beat_snap; stage beats first). Early: before the
    syllables are placed onto notes, so the later steps start from the grid."""
    name = "syllables.snap_beats"
    inputs = {"syllables": "syllables", "beats": "beats"}
    outputs = {"syllables": "syllables"}

    @dataclass
    class Params:
        divs: str
        max_shift: float
        min_r: float
        min_len: float

    def run(self, ctx, syllables, beats):
        from modules.Midi.beat_snap import snap
        p = self.params
        divs = [int(d) for d in p.divs.split(",")]
        moved, div, r = snap(syllables, beats["times"], divs, p.max_shift, p.min_r, p.min_len)
        logging.getLogger("ultrasinger.stages").info(
            f"beat grid: {div} per beat (concentration {r:.2f}), {moved} of {len(syllables)} syllables starts moved")
        return {"syllables": syllables}
