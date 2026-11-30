"""Shim for stage `write.midi` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class WriteMidi(Stage):
    """notes + tempo -> MIDI file next to the chart."""
    name = "write.midi"
    inputs = {"notes": "notes", "tempo": "tempo"}
    outputs = {"midi": "file.midi"}
    cache = False

    @dataclass
    class Params:
        velocity: int

    def run(self, ctx, notes, tempo):
        from modules.Midi.midi_writer import write_midi_file
        os.makedirs(ctx.output_dir, exist_ok=True)
        return {"midi": write_midi_file(tempo, ctx.output_dir, notes, ctx.basename, self.params.velocity)}
