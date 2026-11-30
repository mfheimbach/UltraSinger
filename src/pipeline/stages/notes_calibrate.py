"""Shim for stage `notes.calibrate` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class Calibrate(Stage):
    """Shift notes earlier and extend their ends (charts sit ahead of the audible onset)."""
    name = "notes.calibrate"
    inputs = {"notes": "notes"}
    outputs = {"notes": "notes"}
    cache = False

    @dataclass
    class Params:
        offset: float
        end_extension: float
        min_len: float     # shortest note (s); the next onset still wins

    def run(self, ctx, notes):
        from modules.Midi.note_ops import apply_timing_calibration
        p = self.params
        apply_timing_calibration(notes, p.offset, p.end_extension, p.min_len)
        return {"notes": notes}
