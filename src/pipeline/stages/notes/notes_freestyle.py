"""Shim for stage `notes.freestyle` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class Freestyle(Stage):
    """notes -> notes sung without a pitch (shouts, screams, spoken words) marked freestyle ("F"):
    the pitch track is voiced on less than max_voiced_share of the note."""
    name = "notes.freestyle"
    inputs = {"notes": "notes", "pitch": "pitch"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        max_voiced_share: float
        min_seconds: float

    def run(self, ctx, notes, pitch):
        import numpy as np
        p = self.params
        t, f0 = np.asarray(pitch.times), np.asarray(pitch.frequencies)
        marked = 0
        for n in notes:
            if n.end - n.start < p.min_seconds:
                continue
            a, b = np.searchsorted(t, [n.start, n.end])
            if b > a and float((f0[a:b] > 0).mean()) < p.max_voiced_share:
                n.kind = "F"
                marked += 1
        logging.getLogger("ultrasinger.stages").info(f"{marked} of {len(notes)} notes marked freestyle")
        return {"notes": notes}
