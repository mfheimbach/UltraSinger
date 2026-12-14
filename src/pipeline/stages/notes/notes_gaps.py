"""Shim for stage `notes.gaps` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class NoteGaps(Stage):
    """notes -> each note ends at least `gap` seconds before the next one starts (never below min_len);
    hand-made charts leave such a gap between nearly every pair of notes. Off until measured."""
    name = "notes.gaps"
    inputs = {"notes": "notes"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        gap: float
        min_len: float

    def run(self, ctx, notes):
        import logging

        from modules.Midi.note_gaps import open_gaps
        p = self.params
        out, moved = open_gaps(notes, p.gap, p.min_len)
        logging.getLogger("ultrasinger.stages").info(f"notes.gaps: {moved} of {len(notes)} note ends moved")
        return {"notes": out}
