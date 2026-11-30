"""Shim for stage `segment.contour` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SegmentContour(Stage):
    name = "segment.contour"
    inputs = {"syllables": "syllables|words", "pitch": "pitch"}
    outputs = {"syllables": "@syllables"}

    @dataclass
    class Params:
        min_duration: float
        smooth_frames: int
        conf_threshold: float
        tuning_correction: bool
        tuning_min_frames: int     # confident frames needed to estimate the tuning offset
        min_voiced_frames: int     # syllables with fewer voiced frames are not split

    def run(self, ctx, syllables, pitch):
        from modules.Midi.segmentation import split_syllables_by_contour
        p = self.params
        return {"syllables": split_syllables_by_contour(syllables, pitch, p.min_duration, p.smooth_frames,
                                                        p.conf_threshold, p.tuning_correction, p.tuning_min_frames,
                                                        p.min_voiced_frames)}
