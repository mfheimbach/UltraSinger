"""Shim for stage `pitch.rmvpe` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PitchRMVPE(Stage):
    name = "pitch.rmvpe"
    hash_modules = False  # expensive: keep the cache across unrelated edits, bump version instead
    inputs = {"audio": "audio.vocals"}
    outputs = {"pitch": "pitch"}

    @dataclass
    class Params:
        decode_threshold: float    # frames with peak salience at or below this are unvoiced

    def run(self, ctx, audio):
        from modules.Pitcher.alt_pitchers import get_pitch_with_rmvpe
        return {"pitch": get_pitch_with_rmvpe(audio, ctx.device, self.params.decode_threshold)}
