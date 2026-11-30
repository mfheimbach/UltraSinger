"""Shim for stage `separate` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SeparateVocals(Stage):
    """mix -> vocals + instrumental (Demucs, or python-audio-separator models; optional 2nd pass)."""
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
        from modules.Audio.separation import DemucsModel, separate_vocal_from_audio
        from pipeline.core import fingerprint
        p = self.params
        # the separation module caches by file name; a folder per input content (and seed) keeps it honest
        work = os.path.join(ctx.cache_dir, f"separation_{fingerprint(audio)[:8]}" + (f"_seed{p.seed}" if p.seed else ""))
        folder = separate_vocal_from_audio(work, audio, True, True, ctx.device, DemucsModel(p.model), False,
                                           p.separator_model, None, p.seed, p.separator_segment_size,
                                           p.separator_overlap)
        return {"vocals": os.path.join(folder, "vocals.wav"),
                "instrumental": os.path.join(folder, "no_vocals.wav")}
