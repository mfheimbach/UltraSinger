"""Shim for stage `syllables.drop_unsung` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class DropUnsung(Stage):
    """syllables (after segment.onto_notes) + pitch track -> without the syllables that found no GAME note
    and sit where the voice is silent (dropped, or their text on the nearest syllable). Off until measured."""
    name = "syllables.drop_unsung"
    inputs = {"syllables": "syllables", "pitch": "pitch"}
    outputs = {"syllables": "syllables"}

    @dataclass
    class Params:
        min_voiced: float
        pad: float
        action: str

    def run(self, ctx, syllables, pitch):
        import logging

        import numpy as np

        from evaluation.metrics.steps import VOICED_CONF
        from modules.Midi.unsung import remove_unsung
        p = self.params
        t = np.asarray(pitch.times, float)
        voiced = (np.asarray(pitch.frequencies, float) > 0) & (np.asarray(pitch.confidence, float) >= VOICED_CONF)
        out, n = remove_unsung(syllables, t, voiced, p.min_voiced, p.pad, p.action)
        logging.getLogger("ultrasinger.stages").info(
            f"syllables.drop_unsung: {n} of {len(syllables)} syllables without a note and without voice "
            f"({'dropped' if p.action == 'drop' else 'text moved to the nearest syllable'})")
        return {"syllables": out}
