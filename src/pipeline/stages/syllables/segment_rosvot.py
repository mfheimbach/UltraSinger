"""Shim for stage `segment.rosvot` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SegmentROSVOT(Stage):
    """syllables -> syllables split at ROSVOT note boundaries (+ ROSVOT's note pitches in aux.game;
    alternative to segment.game; needs a local ROSVOT clone, see modules/Midi/rosvot.py)."""
    name = "segment.rosvot"
    inputs = {"syllables": "syllables|words", "audio": "audio.lead|audio.vocals"}
    outputs = {"syllables": "@syllables", "game": "aux.game"}

    @dataclass
    class Params:
        repo_dir: str
        python: str
        threshold: float
        word_bounds: bool
        max_seconds: float

    def run(self, ctx, syllables, audio):
        from modules.Midi import rosvot
        from modules.Midi.game_segmenter import split_syllables_by_game
        p = self.params
        notes = rosvot.run(audio, [(t.start, t.end) for t in syllables], p.repo_dir, p.python, p.threshold,
                           p.word_bounds, ctx.device, p.max_seconds)
        new_syllables, pitches = split_syllables_by_game(syllables, {id(t): n for t, n in zip(syllables, notes)})
        return {"syllables": new_syllables, "game": pitches}
