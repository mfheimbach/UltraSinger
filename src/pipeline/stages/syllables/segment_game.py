"""Shim for stage `segment.game` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SegmentGAME(Stage):
    """syllables -> syllables split at GAME note boundaries (+ GAME's note pitches in aux.game)."""
    name = "segment.game"
    version = "1"
    inputs = {"syllables": "syllables|words", "audio": "audio.lead|audio.vocals", "language": "language"}
    outputs = {"syllables": "@syllables", "game": "aux.game"}

    @dataclass
    class Params:
        model_dir: str
        boundary_threshold: float
        steps: int
        chunk_seconds: float
        radius: int
        presence_threshold: float
        seed: int
        gpu_max_chunk_seconds: float
        claim_gap: float

    def run(self, ctx, syllables, audio, language):
        from modules.Midi.game_segmenter import game_notes_per_syllable, split_syllables_by_game
        p = self.params
        notes = game_notes_per_syllable(audio, syllables, language, os.path.expanduser(p.model_dir), ctx.device,
                                        p.boundary_threshold, p.steps, p.chunk_seconds, p.seed, p.radius,
                                        p.presence_threshold, p.gpu_max_chunk_seconds, p.claim_gap)
        notes_by_id = {id(t): [tuple(n) for n in notes.get(id(t), [])] for t in syllables}
        new_syllables, pitches = split_syllables_by_game(syllables, notes_by_id)
        return {"syllables": new_syllables, "game": pitches}
