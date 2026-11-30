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
        analysis_seconds: float
        method: str
        silence_db: float | None

    def run(self, ctx, audio):
        from modules.Audio.key_detector import detect_key_from_audio
        p = self.params
        return {"key": tuple(detect_key_from_audio(audio, p.analysis_seconds, p.method, p.silence_db))}
