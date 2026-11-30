"""Shim for stage `notes.merge` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class MergeNotes(Stage):
    """notes + syllables -> notes with slides / same-pitch syllables merged (original logic)."""
    name = "notes.merge"
    inputs = {"notes": "notes", "syllables": "syllables|words", "tempo": "tempo"}
    outputs = {"notes": "notes", "syllables": "@syllables"}

    @dataclass
    class Params:
        slides: bool
        slide_max_semitones: int   # only with slides: neighbours this close merge into a slide
        slide_max_sixteenths: float    # only with slides: pieces up to this long count as slides
        breath_pause_sixteenths: float  # a gap longer than this keeps same-pitch syllables apart
        same_pitch_syllables: bool

    def run(self, ctx, notes, syllables, tempo):
        from modules.Midi.note_ops import merge_syllable_segments
        p = self.params
        notes, syllables = merge_syllable_segments(notes, syllables, tempo, p.slides, p.same_pitch_syllables,
                                                   p.slide_max_semitones, p.slide_max_sixteenths,
                                                   p.breath_pause_sixteenths)
        return {"notes": notes, "syllables": syllables}
