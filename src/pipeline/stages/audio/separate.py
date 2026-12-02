"""Shim for stage `separate` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SeparateVocals(Stage):
    """mix -> vocals + instrumental (Demucs, or a python-audio-separator model)."""
    name = "separate"
    version = "1"
    inputs = {"audio": "audio.mix"}
    outputs = {"vocals": "audio.vocals", "instrumental": "audio.instrumental"}

    @dataclass
    class Params:
        model: str
        separator_model: str | None
        seed: int
        separator_segment_size: int
        separator_overlap: int

    def run(self, ctx, audio):
        from modules.Audio.separation import separate_audio_separator, separate_demucs
        from pipeline.core import fingerprint
        p = self.params
        engine = os.path.splitext(p.separator_model)[0] if p.separator_model else p.model
        work = os.path.join(ctx.cache_dir, f"separation_{fingerprint(audio)[:8]}_{engine}_seed{p.seed}")
        os.makedirs(work, exist_ok=True)
        if p.separator_model:
            vocals, instrumental = separate_audio_separator(audio, work, p.separator_model,
                                                            p.separator_segment_size, p.separator_overlap)
        else:
            vocals, instrumental = separate_demucs(audio, work, p.model, ctx.device, p.seed)
        return {"vocals": vocals, "instrumental": instrumental}
