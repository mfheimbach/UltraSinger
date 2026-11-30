"""Key detection from audio: mean chroma correlated with rotated major/minor profiles."""


import logging
import librosa
import numpy as np

from modules.console_colors import blue_highlighted

log = logging.getLogger("ultrasinger.key_detector")

# scales (in semitones relative to root note)
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


# Krumhansl-Kessler key profiles (probe-tone ratings), index 0 = tonic
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TEMPLATE_MAJOR = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], float)
TEMPLATE_MINOR = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], float)


def detect_key_from_audio(audio_path: str, analysis_seconds: float, method: str = "templates",
                          silence_db: float | None = None) -> tuple[str, str]:
    """(key note, mode), e.g. ('A', 'minor'): mean chroma of the first analysis_seconds correlated with
    the 24 rotated profiles. method: templates (binary scale patterns) | krumhansl (Krumhansl-Kessler
    profiles, which separate relative major/minor keys). silence_db: frames this far below the
    loudest are left out of the mean (None: every frame)."""
    profiles = {"templates": (TEMPLATE_MAJOR, TEMPLATE_MINOR), "krumhansl": (KK_MAJOR, KK_MINOR)}
    if method not in profiles:
        raise ValueError(f"key method {method!r} ({sorted(profiles)})")
    y, sr = librosa.load(audio_path, sr=None, duration=analysis_seconds)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    if silence_db is not None:
        rms = librosa.feature.rms(y=y, hop_length=512)[0]
        n = min(len(rms), chroma.shape[1])
        loud = librosa.amplitude_to_db(rms[:n], ref=np.max) > -abs(silence_db)
        if loud.any():
            chroma = chroma[:, :n][:, loud]
    profile = chroma.mean(axis=1)
    major, minor = profiles[method]
    best = max(((np.corrcoef(profile, np.roll(tmpl, shift))[0, 1], NOTE_NAMES[shift], mode)
                for shift in range(12) for tmpl, mode in ((major, "major"), (minor, "minor"))),
               key=lambda x: x[0])
    log.info(f"Detected key ({method}): {blue_highlighted(best[1])} {blue_highlighted(best[2])}")
    return best[1], best[2]
