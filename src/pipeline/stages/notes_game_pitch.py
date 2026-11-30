"""Shim for stage `notes.game_pitch` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class NotesGamePitch(Stage):
    """notes + GAME pitches -> notes with GAME's pitch (key-quantized like the others)."""
    name = "notes.game_pitch"
    inputs = {"notes": "notes", "game": "aux.game"}
    outputs = {"notes": "notes"}

    def run(self, ctx, notes, game):
        from modules.Midi.note_ops import apply_game_pitches
        apply_game_pitches(notes, game)
        return {"notes": notes}
