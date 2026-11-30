"""Shim for stage `syllables.silence_split` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SilenceSplit(Stage):
    """syllables -> syllables split where the processed audio is muted."""
    name = "syllables.silence_split"
    inputs = {"syllables": "syllables|words", "audio": "audio.processed"}
    outputs = {"syllables": "@syllables"}

    @dataclass
    class Params:
        silence_threshold_db: float
        min_silence_ms: int
        min_piece: float

    def run(self, ctx, syllables, audio):
        from modules.Audio.silence_processing import remove_silence_from_transcription_data
        p = self.params
        return {"syllables": remove_silence_from_transcription_data(audio, syllables, p.min_silence_ms,
                                                                    p.silence_threshold_db, p.min_piece)}
