"""Shim for stage `lyrics.lrclib` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class LyricsLookupLRCLIB(Stage):
    """media + audio duration -> candidate lyrics from lrclib.net."""
    name = "lyrics.lrclib"
    hash_modules = False  # expensive: keep the cache across unrelated edits, bump version instead
    inputs = {"media": "media", "audio": "audio.processed"}
    outputs = {"lyrics": "lyrics"}

    @dataclass
    class Params:
        max_duration_diff: float   # seconds; LRCLIB entries of other versions are skipped
        max_candidates: int        # lyrics versions kept for the correction step

    def run(self, ctx, media, audio):
        import librosa
        from modules.Speech_Recognition import lyrics_lookup as ll
        p = self.params
        return {"lyrics": ll.fetch_lyrics(media.artist or "", media.title or "", librosa.get_duration(path=audio),
                                          p.max_duration_diff, p.max_candidates)}
