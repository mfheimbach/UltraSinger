"""Shim for stage `segment.onto_notes` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class OntoNotes(Stage):
    """syllables -> syllables placed onto the notes GAME hears without their windows (known boundaries only
    in pauses of at least `pause` s), in order, by dynamic programming (modules.Midi.place_on_notes).
    segment.game then cuts notes inside the moved syllables as usual."""
    name = "segment.onto_notes"
    inputs = {"syllables": "syllables|words", "audio": "audio.lead|audio.vocals", "language": "language"}
    outputs = {"syllables": "@syllables"}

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
        pause: float
        max_shift: float
        skip_note: float
        no_note: float
        split: float
        max_notes: int
        min_slot: float

    def run(self, ctx, syllables, audio, language):
        from modules.Midi.note_ops import trim_overlaps
        from modules.Midi.place_on_notes import free_notes_remembered, place
        p = self.params
        # GAME's free notes depend only on the audio, the syllable times and GAME's own settings: remembered, so
        # trials that change only the placement below skip GAME (the stage's own cache keys on every setting)
        notes, remembered = free_notes_remembered(
            os.path.join(ctx.cache_dir, "game_free_notes"), audio, syllables, language,
            os.path.expanduser(p.model_dir), ctx.device, p.boundary_threshold, p.steps, p.chunk_seconds, p.seed,
            p.radius, p.presence_threshold, p.gpu_max_chunk_seconds, p.pause)
        out, c = place(syllables, notes, p.max_shift, p.skip_note, p.no_note, p.split, p.max_notes,
                       min_slot=p.min_slot)
        for syl, st in zip(out, c["status"]):  # how each syllable got its place (diagnostics: step views)
            syl.placement = st
        placed = len(out)
        out = trim_overlaps(out)       # a syllable without a note and without room merges into its neighbour
        logging.getLogger("ultrasinger.stages").info(
            f"onto GAME's notes: {c['placed']} of {placed} syllables placed (median move {c['moved_s']:.2f} s), "
            f"{c['kept']} kept their times ({c['own_slots']} given room of their own, "
            f"{placed - len(out)} without room merged into a neighbour), "
            f"{c['skipped_notes']} of {len(notes)} notes left without a syllable"
            f"{' (GAME notes remembered)' if remembered else ''}")
        return {"syllables": out}
