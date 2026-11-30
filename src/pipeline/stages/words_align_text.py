"""Shim for stage `words.align_text` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class AlignText(Stage):
    """Known lyrics text (no timing) -> words aligned to the audio with wav2vec2.
    Oracle runs (chart lyrics) or user-supplied lyrics instead of transcription."""
    name = "words.align_text"
    inputs = {"audio": "audio.processed", "text": "lyrics.text"}
    outputs = {"words": "words", "language": "language"}
    hash_modules = False

    @dataclass
    class Params:
        language: str | None
        align_model: str | None

    def run(self, ctx, audio, text):
        from modules.Speech_Recognition.Whisper import align_lyrics_with_whisperx
        p = self.params
        result = align_lyrics_with_whisperx(audio, text, p.language, ctx.device, p.align_model)
        result.rounded()
        return {"words": result.transcribed_data, "language": self.params.language}
