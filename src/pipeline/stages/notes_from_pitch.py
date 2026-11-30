"""Shim for stage `notes.from_pitch` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class NotesFromPitch(Stage):
    """syllables + pitch track (+ key) -> notes, one per syllable piece."""
    name = "notes.from_pitch"
    inputs = {"syllables": "syllables|words", "pitch": "pitch"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        method: str
        conf_threshold: float
        edge_trim: float
        tuning_correction: bool
        tuning_min_frames: int     # confident frames needed to estimate the tuning offset
        fmin: float                # frames outside fmin..fmax (Hz) are ignored
        fmax: float

    def run(self, ctx, syllables, pitch):
        from modules.Midi.note_pitch import NotePitchOptions, notes_from_pitch
        p = self.params
        options = NotePitchOptions(method=p.method, conf_threshold=p.conf_threshold, edge_trim=p.edge_trim,
                                   tuning_correction=p.tuning_correction, tuning_min_frames=p.tuning_min_frames,
                                   fmin=p.fmin, fmax=p.fmax)
        return {"notes": notes_from_pitch(syllables, pitch, options)}
