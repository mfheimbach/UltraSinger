"""Shim for stage `segment.grid` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SegmentGrid(Stage):
    """The original 16th-note grid split."""
    name = "segment.grid"
    inputs = {"syllables": "syllables|words", "tempo": "tempo"}
    outputs = {"syllables": "@syllables"}

    def run(self, ctx, syllables, tempo):
        from modules.Midi.segmentation import split_syllables_into_segments
        return {"syllables": split_syllables_into_segments(syllables, tempo)}
