"""Frame features of a separated vocal for the segmentation model (after MrDix's fork, MIT).

Training (evaluation.segmentation_train) and inference (segment.learned) share these functions. One frame
is 256 samples at 16 kHz (16 ms). The pitch comes from our pitch step (RMVPE), put onto that grid; a frame
counts as voiced from VOICED_CONFIDENCE (as the stored pitch views).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
HOP = 256
N_FFT = 1024
N_MELS = 80
FRAME_S = HOP / SAMPLE_RATE
VOICED_CONFIDENCE = 0.5
N_EXTRA = 6


@dataclass
class VocalAnalysis:
    """Per-frame analysis of a vocal (what training keeps per song)."""
    f0_t: np.ndarray       # seconds (frame times)
    f0_hz: np.ndarray
    f0_conf: np.ndarray
    logmel: np.ndarray     # (frames, N_MELS) float16
    rms: np.ndarray        # (frames,)
    duration: float


def analyse(vocals_path: str, pitch_times, pitch_hz, pitch_conf) -> VocalAnalysis:
    """Log-mel spectrogram and RMS of the vocal, and the pitch track resampled onto the 16 ms frames."""
    import librosa
    y, _ = librosa.load(vocals_path, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmin=50, fmax=8000)
    logmel = librosa.power_to_db(mel, ref=1.0, top_db=None).T.astype(np.float16)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0].astype(np.float32)
    n = logmel.shape[0]
    t = np.arange(n) * FRAME_S
    pt = np.asarray(pitch_times, float)
    idx = np.clip(np.searchsorted(pt, t), 0, max(len(pt) - 1, 0))
    if len(pt) > 1:                                   # nearest pitch frame
        left = np.clip(idx - 1, 0, len(pt) - 1)
        idx = np.where(np.abs(pt[left] - t) < np.abs(pt[idx] - t), left, idx)
    hz = np.asarray(pitch_hz, float)[idx] if len(pt) else np.zeros(n)
    conf = np.asarray(pitch_conf, float)[idx] if len(pt) else np.zeros(n)
    return VocalAnalysis(t.astype(np.float32), hz.astype(np.float32), conf.astype(np.float32), logmel, rms, len(y) / SAMPLE_RATE)


def frame_pitch(a: VocalAnalysis, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame MIDI pitch (NaN when unvoiced) and voiced mask, length n_frames."""
    f = np.zeros(n_frames, np.float32)
    c = np.zeros(n_frames, np.float32)
    m = min(n_frames, len(a.f0_hz))
    f[:m] = a.f0_hz[:m]
    c[:m] = a.f0_conf[:m]
    voiced = (c >= VOICED_CONFIDENCE) & (f > 40)
    midi = np.full(n_frames, np.nan, np.float32)
    midi[f > 40] = 69 + 12 * np.log2(f[f > 40] / 440.0)
    return midi, voiced


def model_input(a: VocalAnalysis) -> np.ndarray:
    """Network input (frames, N_MELS + N_EXTRA), float32."""
    mel = a.logmel.astype(np.float32)
    n = mel.shape[0]
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    midi, voiced = frame_pitch(a, n)
    c = np.zeros(n, np.float32)
    m = min(n, len(a.f0_conf))
    c[:m] = a.f0_conf[:m]
    center = float(np.median(midi[voiced])) if voiced.any() else 60.0
    rel = np.where(np.isfinite(midi), (midi - center) / 12.0, 0).astype(np.float32)
    raw = np.where(np.isfinite(midi), midi, 0).astype(np.float32)
    d1 = np.zeros(n, np.float32)
    d1[1:] = np.clip(np.diff(raw), -12, 12) / 12.0
    d1[~voiced] = 0
    rms = np.zeros(n, np.float32)
    rms[:min(n, len(a.rms))] = a.rms[:n]
    rmsdb = (20 * np.log10(rms + 1e-5) + 40) / 40.0
    extra = np.stack([rel, d1, c, voiced.astype(np.float32), rmsdb, np.ones(n, np.float32)], 1)
    return np.concatenate([mel, extra], 1).astype(np.float32)
