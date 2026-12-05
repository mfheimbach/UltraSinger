"""Shim for stage `notes.fill_pitch` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class FillPitch(Stage):
    """notes -> notes without a sure pitch (no voiced frame: C4; with replace=unsure also no confident frame)
    take the pitch of their sure neighbours (GAME or confident frames), interpolated in time. A fallback:
    it changes nothing when every note has a sure pitch, and says loudly how many it filled."""
    name = "notes.fill_pitch"
    inputs = {"notes": "notes"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        replace: str
        max_gap: float

    def run(self, ctx, notes):
        from modules.Midi.note_ops import fill_pitch
        p = self.params
        which = {"unvoiced": ("none",), "unsure": ("none", "voiced")}[p.replace]
        todo = sum(getattr(n, "pitch_from", "") in which for n in notes)
        changed = fill_pitch(notes, which, p.max_gap)
        if todo:
            logging.getLogger("ultrasinger.stages").warning(
                f"FALLBACK notes.fill_pitch: {changed} of {len(notes)} notes took their neighbours' pitch "
                f"({todo - changed} without a sure neighbour within {p.max_gap:g} s kept theirs)")
        return {"notes": notes}
