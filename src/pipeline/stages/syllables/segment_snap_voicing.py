"""Shim for stage `segment.snap_voicing` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SnapVoicing(Stage):
    """syllables -> syllables moved by `offset` seconds (a lag of the word timing) and with every edge
    that borders a pause snapped to the pitch track's voicing on/offset (within max_shift), before GAME
    cuts notes inside them. Edges between touching syllables stay."""
    name = "segment.snap_voicing"
    inputs = {"syllables": "syllables|words", "pitch": "pitch"}
    outputs = {"syllables": "@syllables"}

    @dataclass
    class Params:
        offset: float
        max_shift: float
        conf: float
        min_gap: float
        min_len: float

    def run(self, ctx, syllables, pitch):
        import copy

        from modules.Midi.note_ops import snap_note_edges
        p = self.params
        out = copy.deepcopy(list(syllables))
        for s in out:
            s.start, s.end = max(0.0, float(s.start) + p.offset), max(0.0, float(s.end) + p.offset)
        before = [(s.start, s.end) for s in out]
        snap_note_edges(out, pitch, p.max_shift, p.conf, p.min_gap, p.min_len)
        moved = sum((s.start, s.end) != b for s, b in zip(out, before))
        logging.getLogger("ultrasinger.stages").info(f"{moved} of {len(out)} syllables snapped to the voicing")
        return {"syllables": out}
