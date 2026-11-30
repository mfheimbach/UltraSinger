"""Note starts snapped to sung onsets: SuperFlux onset strength (Böck & Widmer 2013, as in librosa:
log-mel spectral flux with a maximum filter across frequency and a lag) on the vocal stem, peaks
picked, and each note start moved to the nearest peak within max_shift if the note keeps min_len
and the previous note's start stays before it."""

from __future__ import annotations

import numpy as np

SR = 22050
HOP = 256               # ~11.6 ms frames


def onset_times(audio_path: str, lag: int, max_size: int, delta: float) -> np.ndarray:
    import librosa
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP, fmin=27.5, fmax=SR / 2, n_mels=96)
    env = librosa.onset.onset_strength(S=librosa.power_to_db(mel, ref=np.max), sr=SR, hop_length=HOP,
                                       lag=lag, max_size=max_size)
    peaks = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="time", delta=delta,
                                       backtrack=False)
    return np.asarray(peaks, float)


def snap_starts(notes: list, onsets: np.ndarray, max_shift: float, min_len: float) -> int:
    """Move note starts (in place) to the nearest onset within max_shift; the previous note's end
    follows a start moved earlier when they touched. Returns how many starts moved."""
    if not len(onsets):
        return 0
    moved = 0
    for i, n in enumerate(notes):
        j = int(np.searchsorted(onsets, n.start))
        near = [onsets[k] for k in (j - 1, j) if 0 <= k < len(onsets) and abs(onsets[k] - n.start) <= max_shift]
        if not near:
            continue
        t = min(near, key=lambda x: abs(x - n.start))
        lo = notes[i - 1].start + min_len if i else 0.0
        if not (lo <= t <= n.end - min_len) or t == n.start:
            continue
        if i and t < n.start and notes[i - 1].end > t - 1e-6:
            notes[i - 1].end = t
        n.start = t
        moved += 1
    return moved
