"""Vocal separation: Demucs (two stems, seeded), or a python-audio-separator model file."""

import logging
import os
import random
import shutil
import tempfile

from modules.console_colors import blue_highlighted

log = logging.getLogger("ultrasinger.separation")


def separate_demucs(audio: str, out_dir: str, model: str, device: str, seed: int) -> tuple[str, str]:
    """(vocals.wav, no_vocals.wav) in out_dir. Demucs shifts the input by a random offset: seeded,
    so a run is reproducible."""
    import demucs.separate
    log.info(f"Separating vocals with {blue_highlighted('demucs')} {model} on {device}")
    random.seed(seed)
    tmp = tempfile.mkdtemp(prefix="demucs_", dir=out_dir)
    demucs.separate.main(["--two-stems", "vocals", "-d", device, "--float32", "-n", model, "--out", tmp, audio])
    stem_dir = os.path.join(tmp, model, os.path.splitext(os.path.basename(audio))[0])
    vocals, instrumental = os.path.join(out_dir, "vocals.wav"), os.path.join(out_dir, "no_vocals.wav")
    shutil.move(os.path.join(stem_dir, "vocals.wav"), vocals)
    shutil.move(os.path.join(stem_dir, "no_vocals.wav"), instrumental)
    shutil.rmtree(tmp, ignore_errors=True)
    return vocals, instrumental


def separate_audio_separator(audio: str, out_dir: str, model_filename: str, segment_size: int,
                             overlap: int) -> tuple[str, str]:
    """(vocals.wav, no_vocals.wav) in out_dir with a python-audio-separator model (RoFormer/MDX/UVR)."""
    from audio_separator.separator import Separator
    log.info(f"Separating vocals with {blue_highlighted('audio-separator')} {model_filename}")
    tmp = tempfile.mkdtemp(prefix="sep_", dir=out_dir)
    sep = Separator(output_dir=tmp, model_file_dir=os.path.join(os.path.expanduser("~"), ".cache", "audio-separator"),
                    output_format="WAV", mdxc_params={"segment_size": segment_size, "override_model_segment_size": False,
                                                      "batch_size": 1, "overlap": overlap, "pitch_shift": 0})
    sep.load_model(model_filename=model_filename)
    files = [f if os.path.isabs(f) else os.path.join(tmp, f) for f in sep.separate(audio)]
    vocal = next(f for f in files if "(vocals)" in f.lower() or "(noreverb)" in f.lower())
    vocals, instrumental = os.path.join(out_dir, "vocals.wav"), os.path.join(out_dir, "no_vocals.wav")
    shutil.move(vocal, vocals)
    shutil.move(next(f for f in files if f != vocal), instrumental)
    shutil.rmtree(tmp, ignore_errors=True)
    return vocals, instrumental
