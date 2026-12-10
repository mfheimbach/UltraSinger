"""Shim for stage `beats` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class Beats(Stage):
    """mix -> beat times and the tempo they imply. The chart is then written on the song's own beat grid
    (BPM and GAP from the beats: an editor's beat lines fall on the music), and later steps can use them."""
    name = "beats"
    inputs = {"audio": "audio.mix"}           # the whole band: drums carry the beat (audio.processed is the vocals)
    outputs = {"beats": "beats"}

    @dataclass
    class Params:
        start_bpm: float
        tightness: float

    def run(self, ctx, audio):
        from modules.Audio.bpm import get_beats_from_file
        return {"beats": get_beats_from_file(audio, self.params.start_bpm, self.params.tightness)}
