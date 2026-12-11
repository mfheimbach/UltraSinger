"""Shim for stage `notes.pitch_context` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PitchContext(Stage):
    """notes -> notes moved by up to two semitones to the pitch their musical context says a chart would
    write (modules.Pitcher.pitch_context, ported from MrDix's fork; model: `us train pitch-context`).
    Without a model file it changes nothing and says so."""
    name = "notes.pitch_context"
    model_params = ("model",)           # trained files: part of the evaluation key (engine._files)
    inputs = {"notes": "notes", "pitch": "pitch"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        model: str
        strength: str
        weight: float | None            # replaces the strength's weight on exact pitch
        margin: float | None            # replaces the strength's margin a shift must beat staying by

    def run(self, ctx, notes, pitch):
        import librosa

        from modules.Pitcher import pitch_context as pc
        p = self.params
        log = logging.getLogger("ultrasinger.stages")
        path = os.path.expanduser(p.model)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"notes.pitch_context: no model at {path}: us train pitch-context")
        if p.strength not in pc.STRENGTHS:
            raise ValueError(f"notes.pitch_context.strength {p.strength!r}: {', '.join(pc.STRENGTHS)}")
        model = pc.load_model(path)
        pitched = sorted((n for n in notes if getattr(n, "kind", ":") in pc.PITCHED_TYPES), key=lambda n: n.start)
        pitches = [int(librosa.note_to_midi(n.note)) for n in pitched]
        shifts = pc.predict_shifts(model, [n.start * 1000 for n in pitched], [n.end * 1000 for n in pitched], pitches,
                                   pc.PitchTrack.from_pitched_data(pitch), p.strength,
                                   weight=p.weight, margin=p.margin)
        moved = 0
        for n, base, d in zip(pitched, pitches, shifts):
            if d:
                n.note = librosa.midi_to_note(base + int(d), unicode=False)
                n.pitch = float(base + int(d))
                moved += 1
        log.info(f"pitch context ({p.strength}, weight {p.weight}, margin {p.margin}): {moved} of {len(pitched)} note pitches moved")
        return {"notes": notes}
