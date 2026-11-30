"""Shim for stage `notes.pause_breaks` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PauseBreaks(Stage):
    """notes -> notes with line starts from the original pause rule (no model; alternative to
    notes.line_breaks)."""
    name = "notes.pause_breaks"
    inputs = {"notes": "notes"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        min_gaps: int     # with fewer gaps between notes every gap breaks

    def run(self, ctx, notes):
        from modules.Ultrastar.line_breaks import plan_pause_breaks
        plan_pause_breaks(notes, self.params.min_gaps)
        return {"notes": notes}
