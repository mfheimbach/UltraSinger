"""Shim for stage `separate.lead` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SeparateLead(Stage):
    """vocals -> the lead voice alone (karaoke model: lead / backing vocals; extra `separator`).
    Pitch and note stages read audio.lead when this step runs; transcription keeps the full vocals."""
    name = "separate.lead"
    inputs = {"audio": "audio.vocals"}
    outputs = {"lead": "audio.lead"}

    @dataclass
    class Params:
        model: str
        lead_stem: str
        segment_size: int
        overlap: int

    def run(self, ctx, audio):
        from modules.Audio.separation import audio_separator_stems
        from pipeline.core import fingerprint
        p = self.params
        work = os.path.join(ctx.cache_dir, f"lead_{fingerprint(audio)[:8]}_{os.path.splitext(p.model)[0]}")
        os.makedirs(work, exist_ok=True)
        stems = audio_separator_stems(audio, work, p.model, p.segment_size, p.overlap)
        lead = next((path for name, path in stems.items() if p.lead_stem.lower() in name), None)
        if lead is None:
            raise RuntimeError(f"separate.lead: no stem matching {p.lead_stem!r} among {sorted(stems)} "
                               f"(set stages.separate.lead.params.lead_stem)")
        return {"lead": lead}
