"""Shim for stage `notes.trim_ends` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class TrimEnds(Stage):
    """notes + vocal stem -> note ends (and starts) trimmed to where the voice is loud (RMS envelope vs the
    note's own peak); only before gaps of min_gap and more. Off until measured."""
    name = "notes.trim_ends"
    inputs = {"notes": "notes", "audio": "audio.processed"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        share: float
        release: float
        max_trim: float
        min_gap: float
        min_len: float
        starts: bool
        attack: float

    def run(self, ctx, notes, audio):
        from modules.Midi.trim_ends import envelope, trim
        import logging
        p = self.params
        t, rms = envelope(audio)
        e, s = trim(notes, t, rms, p.share, p.release, p.max_trim, p.min_gap, p.min_len, p.starts, p.attack)
        logging.getLogger("ultrasinger.stages").info(f"notes.trim_ends: {e} ends, {s} starts trimmed of {len(notes)}")
        return {"notes": notes}
