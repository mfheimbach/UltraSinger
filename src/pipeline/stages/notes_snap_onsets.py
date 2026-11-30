"""Shim for stage `notes.snap_onsets` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SnapOnsets(Stage):
    """notes -> note starts moved to the nearest sung onset (SuperFlux on the vocal stem)."""
    name = "notes.snap_onsets"
    inputs = {"notes": "notes", "audio": "audio.lead|audio.vocals"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        max_shift: float
        min_len: float
        lag: int
        max_size: int
        delta: float

    def run(self, ctx, notes, audio):
        from modules.Midi.onsets import onset_times, snap_starts
        p = self.params
        moved = snap_starts(notes, onset_times(audio, p.lag, p.max_size, p.delta), p.max_shift, p.min_len)
        logging.getLogger("ultrasinger.stages").info(f"{moved} of {len(notes)} note starts moved to an onset")
        return {"notes": notes}
