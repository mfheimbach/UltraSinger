"""Shim for stage `pitch.crepe` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PitchCrepe(Stage):
    """Vocal pitch with CREPE (alternative to pitch.rmvpe; extra `pitch`)."""
    name = "pitch.crepe"
    inputs = {"audio": "audio.lead|audio.vocals"}
    outputs = {"pitch": "pitch"}

    @dataclass
    class Params:
        model: str
        threshold: float
        fmin: float
        fmax: float
        batch_size: int

    def run(self, ctx, audio):
        from modules.Pitcher.engines import crepe
        p = self.params
        return {"pitch": crepe(audio, ctx.device, p.model, p.threshold, p.fmin, p.fmax, p.batch_size)}
