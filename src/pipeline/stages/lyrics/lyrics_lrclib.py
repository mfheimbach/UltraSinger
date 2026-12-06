"""Shim for stage `lyrics.lrclib` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class LyricsLookupLRCLIB(Stage):
    """media + audio duration -> candidate lyrics from lrclib.net (plain and synced). Cached: only the first
    run needs the network; a failed lookup fails the step (it must not be kept as "no lyrics")."""
    name = "lyrics.lrclib"
    inputs = {"media": "media", "audio": "audio.processed"}
    outputs = {"lyrics": "lyrics"}

    @dataclass
    class Params:
        max_duration_diff: float
        max_candidates: int
        beyond_duration: str

    def run(self, ctx, media, audio):
        import librosa
        from modules.Speech_Recognition import lyrics_lookup as ll
        p = self.params
        return {"lyrics": ll.fetch_lyrics(media.artist or "", media.title or "", librosa.get_duration(path=audio),
                                          p.max_duration_diff, p.max_candidates, on_error="raise",
                                          beyond_duration=p.beyond_duration)}
