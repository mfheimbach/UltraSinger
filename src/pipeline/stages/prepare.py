"""Shim for stage `prepare` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PrepareVocals(Stage):
    """vocals -> denoised, mono, silent parts muted (the original 'processing audio')."""
    name = "prepare"
    inputs = {"audio": "audio.vocals"}
    outputs = {"audio": "audio.processed"}

    @dataclass
    class Params:
        denoise: bool
        denoise_reduction_db: float   # ffmpeg afftdn noise reduction
        denoise_floor_db: float       # ffmpeg afftdn noise floor
        mute_silence: bool
        silence_threshold_db: float   # quieter than this counts as silence (muted)
        min_silence_ms: int           # shortest silence that is muted

    def run(self, ctx, audio):
        from modules.Audio.convert_audio import convert_audio_to_mono_wav
        from modules.Audio.denoise import denoise_vocal_audio
        from modules.Audio.silence_processing import mute_no_singing_parts
        from pipeline.core import fingerprint
        # file names carry the hash of input and settings: runs with different separations or
        # settings share a cache folder, and the denoise module reuses files by name
        base = os.path.join(ctx.cache_dir, f"{ctx.basename}_{fingerprint([fingerprint(audio), dataclasses.asdict(self.params)])[:8]}")
        src = audio
        if self.params.denoise:
            denoise_vocal_audio(src, base + "_denoised.wav", self.params.denoise_reduction_db,
                                self.params.denoise_floor_db)
            src = base + "_denoised.wav"
        convert_audio_to_mono_wav(src, base + "_mono.wav")
        src = base + "_mono.wav"
        if self.params.mute_silence:
            mute_no_singing_parts(src, base + "_mute.wav", self.params.min_silence_ms,
                                  self.params.silence_threshold_db)
            src = base + "_mute.wav"
        return {"audio": src}
