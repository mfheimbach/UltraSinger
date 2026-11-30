"""Shim for stage `notes.quantize_key` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class QuantizeKey(Stage):
    """notes + key -> out-of-key notes moved into the key. One step after the last step that sets
    pitches, so the setting acts on the final pitch (it used to live, twice, in from_pitch and
    game_pitch, where game_pitch masked from_pitch's copy)."""
    name = "notes.quantize_key"
    inputs = {"notes": "notes", "key": "key"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        min_offset: float   # move a note only if its unrounded pitch is at least this far from the
                            # note's centre (0 = always): a clean chromatic note stays

    def run(self, ctx, notes, key):
        from modules.Midi.key_quantize import get_allowed_notes_for_key
        from modules.Midi.note_ops import quantize_notes
        n = quantize_notes(notes, get_allowed_notes_for_key(*key), self.params.min_offset)
        logging.getLogger("ultrasinger.stages").info(f"key quantization moved {n} of {len(notes)} notes")
        return {"notes": notes}
