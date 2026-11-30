"""Shim for stage `pitch.rmvpe` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PitchRMVPE(Stage):
    name = "pitch.rmvpe"
    inputs = {"audio": "audio.lead|audio.vocals"}
    outputs = {"pitch": "pitch"}

    @dataclass
    class Params:
        decode_threshold: float

    def run(self, ctx, audio):
        from modules.Pitcher.rmvpe import get_pitch_with_rmvpe
        return {"pitch": get_pitch_with_rmvpe(audio, ctx.device, self.params.decode_threshold)}
