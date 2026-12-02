"""Shim for stage `pitch.fcpe` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PitchFCPE(Stage):
    """Vocal pitch with FCPE (alternative to pitch.rmvpe; extra `pitch`)."""
    name = "pitch.fcpe"
    inputs = {"audio": "audio.lead|audio.vocals"}
    outputs = {"pitch": "pitch"}

    @dataclass
    class Params:
        threshold: float
        fmin: float
        fmax: float

    def run(self, ctx, audio):
        from modules.Pitcher.engines import fcpe
        p = self.params
        return {"pitch": fcpe(audio, ctx.device, p.threshold, p.fmin, p.fmax)}
