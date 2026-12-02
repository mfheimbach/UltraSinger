"""Shim for stage `notes.line_breaks` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class LineBreaks(Stage):
    """notes -> notes with planned line starts (pauses + punctuation model + length prior)."""
    name = "notes.line_breaks"
    inputs = {"notes": "notes"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        model: str
        intercept: float
        w_pause: float
        w_punct: float
        chars_mean: float
        chars_sd: float
        chars_max: int
        dur_median: float
        dur_log_sd: float
        prior_weight: float
        max_words: int
        pause_floor: float
        prob_floor: float
        dur_floor: float
        punct_chunk: int
        punct_context: int

    def run(self, ctx, notes):
        from modules.Ultrastar.line_breaks import LineBreakModel, plan_line_breaks
        p = self.params
        model = LineBreakModel(**{k: v for k, v in vars(p).items() if k != "model"})
        # the punctuation model always runs on CPU: it is small (~1.6 s/song), tuning workers run it on CPU
        # anyway (same numbers everywhere), and in the main process it held ~1 GB of GPU memory that GAME's
        # subprocess needed (out of memory on 38 s chunks in the holdout)
        plan_line_breaks(notes, p.model, "cpu", model)
        return {"notes": notes}
