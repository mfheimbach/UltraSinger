"""Shim for stage `words.align_text` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class AlignText(Stage):
    """Known lyrics (no timing) -> words aligned to the audio with wav2vec2, in place of transcription.
    The lyrics are the closest candidate of lyrics.lrclib (closest duration first)."""
    name = "words.align_text"
    inputs = {"audio": "audio.processed", "lyrics": "lyrics"}
    outputs = {"words": "words", "language": "language"}

    @dataclass
    class Params:
        language: str | None
        align_model: str | None

    def run(self, ctx, audio, lyrics):
        from modules.Speech_Recognition.Whisper import align_lyrics_with_whisperx
        p = self.params
        text = next((c["plain"] for c in lyrics or [] if (c.get("plain") or "").strip()), None)
        if text is None:
            raise ValueError("words.align_text: no lyrics found for this song (lyrics.lrclib had no candidate)")
        result = align_lyrics_with_whisperx(audio, text, p.language, ctx.device, p.align_model)
        result.rounded()
        return {"words": result.transcribed_data, "language": self.params.language}
