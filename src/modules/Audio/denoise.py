"""Noise reduction with ffmpeg's FFT denoiser (afftdn, noise floor tracking on)."""

import logging

import ffmpeg

from modules.console_colors import blue_highlighted

log = logging.getLogger("ultrasinger.denoise")


def denoise_vocal_audio(input_path: str, output_path: str, reduction_db: float, floor_db: float) -> None:
    """reduction_db: 0.01..97; floor_db: -80..-20."""
    log.info(f"Reducing noise with {blue_highlighted('ffmpeg')}")
    try:
        (ffmpeg.input(input_path)
         .output(output_path, af=f"afftdn=nr={reduction_db:g}:nf={floor_db:g}:tn=1")
         .overwrite_output()
         .run(capture_stdout=True, capture_stderr=True))
    except ffmpeg.Error as e:
        raise RuntimeError(f"ffmpeg denoise failed: {e.stderr.decode('utf8', 'replace')[-2000:]}") from e
