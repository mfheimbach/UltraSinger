"""Shim for stage `notes.snap_edges` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SnapEdges(Stage):
    """notes next to a pause snap to the pitch track's voicing on/offset."""
    name = "notes.snap_edges"
    inputs = {"notes": "notes", "pitch": "pitch"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        max_shift: float
        conf: float
        min_gap: float
        min_len: float

    def run(self, ctx, notes, pitch):
        from modules.Midi.note_ops import snap_note_edges
        p = self.params
        snap_note_edges(notes, pitch, p.max_shift, p.conf, p.min_gap, p.min_len)
        return {"notes": notes}
