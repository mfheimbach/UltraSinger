"""Shim for stage `words.place_untimed` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PlaceUntimedWords(Stage):
    """Fallback: words the aligner left without timestamps (numbers, symbols) are placed right after
    the previous word. Does nothing when every word has timestamps; warns when it acts."""
    name = "words.place_untimed"
    inputs = {"words": "words"}
    outputs = {"words": "words"}

    @dataclass
    class Params:
        gap: float      # seconds after the previous word (or from 0 for the first word)
        length: float   # seconds

    def run(self, ctx, words):
        out, placed = [], []
        for w in words:
            if w.start is None or w.end is None:
                w = copy.copy(w)
                prev_end = out[-1].end if out else None
                w.start = 0.0 if prev_end is None else prev_end + self.params.gap
                w.end = self.params.length if prev_end is None else prev_end + (self.params.gap + self.params.length)
                placed.append(w.word.strip())
            out.append(w)
        if placed:
            logging.getLogger("ultrasinger.stages").warning(
                f"FALLBACK: placed {len(placed)} untimed word(s) after their predecessor: {placed[:5]}")
        return {"words": out}
