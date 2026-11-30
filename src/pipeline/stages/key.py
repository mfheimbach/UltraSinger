"""Shim for stage `key` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class Key(Stage):
    name = "key"
    inputs = {"audio": "audio.processed"}
    outputs = {"key": "key"}

    @dataclass
    class Params:
        analysis_seconds: float    # audio from the start used for the key

    def run(self, ctx, audio):
        from modules.Audio.key_detector import detect_key_from_audio
        return {"key": tuple(detect_key_from_audio(audio, self.params.analysis_seconds))}
