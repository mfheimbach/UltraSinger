"""Shim for stage `transcribe.qwen3` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class TranscribeQwen3(Stage):
    """audio -> words with Qwen3-ASR + Qwen3-ForcedAligner (needs `pip install qwen-asr`; GPU list)."""
    name = "transcribe.qwen3"
    inputs = {"audio": "audio.processed"}
    outputs = {"words": "words", "language": "language"}
    hash_modules = False

    @dataclass
    class Params:
        model: str
        aligner: str
        language: str | None
        batch_size: int
        max_align_seconds: float   # audio per alignment call (the aligner takes at most 180 s)

    def run(self, ctx, audio):
        from modules.Speech_Recognition.Qwen3ASR import transcribe_with_qwen3
        p = self.params
        result = transcribe_with_qwen3(audio, p.model, p.aligner, ctx.device, p.language, p.batch_size,
                                       p.max_align_seconds)
        result.rounded()
        return {"words": result.transcribed_data, "language": p.language or result.detected_language}
