"""Shim for stage `separate` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SeparateVocals(Stage):
    """mix -> vocals + instrumental (Demucs, or python-audio-separator models; optional 2nd pass)."""
    name = "separate"
    version = "2"  # 2: demucs' random shift seeded (separations were not reproducible)
    hash_modules = False  # expensive: keep the cache across unrelated edits, bump version instead
    inputs = {"audio": "audio.mix"}
    outputs = {"vocals": "audio.vocals", "instrumental": "audio.instrumental"}

    @dataclass
    class Params:
        model: str            # demucs model
        separator_model: str | None    # audio-separator model file instead of demucs (e.g. new models)
        seed: int                         # demucs' random time shift; other seeds = alternative candidates
        separator_segment_size: int       # audio-separator (MDXC) segment size
        separator_overlap: int            # audio-separator (MDXC) overlap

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
