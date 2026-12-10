"""Shim for stage `write.ultrastar` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class WriteUltraStar(Stage):
    """notes + tempo + media -> UltraStar txt (and stems next to it)."""
    name = "write.ultrastar"
    inputs = {"notes": "notes", "tempo": "tempo", "media": "media", "language": "language", "key": "key",
              "vocals": "audio.vocals", "instrumental": "audio.instrumental", "beats": "beats"}
    outputs = {"txt": "file.txt"}
    optional_inputs = ("vocals", "instrumental", "beats")      # beats: the chart on the song's beat grid

    @dataclass
    class Params:
        format_version: str
        stems: bool
        max_bpm: float

    def run(self, ctx, notes, tempo, media, language, key, vocals=None, instrumental=None, beats=None):
        from modules.Audio.convert_audio import convert_audio_format
        from modules.Ultrastar.writer import write_chart
        from modules.Ultrastar.ultrastar_txt import FormatVersion
        from version import APP_VERSION
        media = copy.copy(media)
        media.bpm, media.language, media.music_key = tempo, language, f"{key[0]} {key[1]}"
        if beats and len(beats["times"]) >= 2:                 # BPM and grid from the beats themselves
            media.bpm = beats["tempo"]
        os.makedirs(ctx.output_dir, exist_ok=True)
        if self.params.stems and vocals and instrumental:
            ext = media.audio_extension
            convert_audio_format(instrumental, os.path.join(ctx.output_dir, f"{ctx.basename} [Instrumental].{ext}"))
            convert_audio_format(vocals, os.path.join(ctx.output_dir, f"{ctx.basename} [Vocals].{ext}"))
        txt = write_chart(ctx.basename, ctx.output_dir, notes, media, FormatVersion(self.params.format_version),
                          APP_VERSION, self.params.max_bpm,
                          beats["times"] if beats and len(beats["times"]) >= 2 else None)
        return {"txt": txt}
