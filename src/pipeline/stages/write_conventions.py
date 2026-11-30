"""Shim for stage `write.conventions` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class WriteConventions(Stage):
    """file.txt -> the same chart with the community conventions players get from USDB Syncer:
    YASS line-break timing, typographic apostrophes, capitalised line starts, and optionally one
    free beat between touching notes (modules/Ultrastar/conventions.py).

    touching_notes is off by default: our note boundaries don't sit exactly on the charts', so
    cutting a beat off every touching note loses sung frames (SingStar bench usdx_medium
    0.609 -> 0.559, voicing recall 0.87 -> 0.79). The other rules don't change any score."""
    name = "write.conventions"
    inputs = {"txt": "file.txt"}
    outputs = {"txt": "file.txt"}
    cache = False

    @dataclass
    class Params:
        touching_notes: bool
        line_breaks: bool
        apostrophes: bool
        capitalise: bool
        break_long_gap_s: float      # line-break position rules (see conventions.fix_line_break_timing)
        break_long_offset_s: float
        break_mid_gap_s: float
        break_mid_offset_s: float
        break_touch_beats: int
        break_beat_rules: list       # [[max_gap_beats, beats_before_next_line], ...]
        break_far_offset_beats: int

    def run(self, ctx, txt):
        from modules.Ultrastar.conventions import apply_conventions
        p = self.params
        rules = {"long_gap_s": p.break_long_gap_s, "long_offset_s": p.break_long_offset_s,
                 "mid_gap_s": p.break_mid_gap_s, "mid_offset_s": p.break_mid_offset_s,
                 "touch_beats": p.break_touch_beats, "beat_rules": p.break_beat_rules,
                 "far_offset_beats": p.break_far_offset_beats}
        apply_conventions(txt, p.touching_notes, p.line_breaks, p.apostrophes, p.capitalise, rules)
        return {"txt": txt}
