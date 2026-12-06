"""Shim for stage `transcribe.whisper` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class TranscribeWhisper(Stage):
    """audio -> words (+ detected language). Whisper via whisperX, wav2vec2 word timing."""
    name = "transcribe.whisper"
    version = "1"
    inputs = {"audio": "audio.processed"}
    outputs = {"words": "words", "language": "language"}

    @dataclass
    class Params:
        model: str
        batch_size: int
        compute_type: str | None
        align_model: str | None
        language: str | None
        keep_numbers: bool
        vad_method: str
        vad_onset: float
        vad_offset: float

    def run(self, ctx, audio):
        from modules.Speech_Recognition.Whisper import transcribe_with_whisper
        p = self.params
        result = transcribe_with_whisper(audio, p.model, ctx.device, p.align_model, p.batch_size,
                                         p.compute_type, p.language, p.keep_numbers,
                                         vad={"method": p.vad_method, "vad_onset": p.vad_onset, "vad_offset": p.vad_offset})
        result.rounded()  # 1 ms: fresh (float32) and cached (float64) timings must be identical
        return {"words": result.transcribed_data, "language": p.language or result.detected_language}
