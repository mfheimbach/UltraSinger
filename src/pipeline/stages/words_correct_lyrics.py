"""Shim for stage `words.correct_lyrics` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage
from pipeline.log import get

log = get("stages")


@stage
class CorrectWithLyrics(Stage):
    """words + lyrics -> words with mis-heard words replaced (timing kept). Text in, text out."""
    name = "words.correct_lyrics"
    inputs = {"words": "words", "lyrics": "lyrics"}
    outputs = {"words": "words"}

    @dataclass
    class Params:
        min_match: float          # lyrics with a smaller share of matching words are ignored
        max_length_ratio: float   # replacements longer/shorter than ratio x + 1 words keep the transcript

    def run(self, ctx, words, lyrics):
        from modules.Speech_Recognition import lyrics_lookup as ll
        best, best_share = None, 0.0
        for cand in lyrics or []:
            corrected, share = ll.correct_words(words, cand["plain"], self.params.min_match,
                                                self.params.max_length_ratio)
            if corrected is not None and share > best_share:
                best, best_share = corrected, share
        log.info("lyrics correction: " + (f"{best_share:.0%} of words matched" if best else "no matching lyrics"))
        return {"words": best if best is not None else words}
