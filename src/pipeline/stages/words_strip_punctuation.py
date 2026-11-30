"""Shim for stage `words.strip_punctuation` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class StripPunctuation(Stage):
    """words -> words without '.' and ','. Text in, text out."""
    name = "words.strip_punctuation"
    inputs = {"words": "words|syllables"}   # works on whichever text level is current
    outputs = {"words": "@words"}
    cache = False

    def run(self, ctx, words):
        from modules.Speech_Recognition.text_ops import strip_punctuation
        strip_punctuation(words)
        return {"words": words}
