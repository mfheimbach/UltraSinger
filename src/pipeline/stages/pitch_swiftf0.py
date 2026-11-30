"""Shim for stage `pitch.swiftf0` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PitchSwiftF0(Stage):
    name = "pitch.swiftf0"
    hash_modules = False  # expensive: keep the cache across unrelated edits, bump version instead
    inputs = {"audio": "audio.processed"}
    outputs = {"pitch": "pitch"}

    @dataclass
    class Params:
        fmin: float
        fmax: float
        confidence_threshold: float

    def run(self, ctx, audio):
        from modules.Pitcher.pitcher import get_pitch_with_file
        p = self.params
        return {"pitch": get_pitch_with_file(audio, p.fmin, p.fmax, p.confidence_threshold)}
