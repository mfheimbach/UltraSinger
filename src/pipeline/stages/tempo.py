"""Shim for stage `tempo` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class Tempo(Stage):
    name = "tempo"
    inputs = {"audio": "audio.processed"}
    outputs = {"tempo": "tempo"}

    @dataclass
    class Params:
        scale: float          # multiply (BPM jitter for evaluation)

    def run(self, ctx, audio):
        from modules.Audio.bpm import get_bpm_from_file
        return {"tempo": get_bpm_from_file(audio) * self.params.scale}
