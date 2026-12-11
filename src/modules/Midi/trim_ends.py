"""Note ends (and starts) trimmed to where the voice is loud: the vocal stem's RMS envelope, per note against
its own peak. Our ends run late (median +52 ms before short chart gaps, +156 ms before pauses) because the pitch
tracker hears tails and reverb; the envelope falls earlier. Only trims, never lengthens; never moves an edge
past max_trim, never makes a note shorter than min_len. Thresholds come from config (notes.trim_ends)."""
from __future__ import annotations

import numpy as np

HOP_S = 0.01      # envelope resolution (s); frame twice that


def envelope(audio_path: str, sr: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """(frame times s, RMS) of the vocal stem."""
    import librosa
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    hop = int(round(sr * HOP_S))
    rms = librosa.feature.rms(y=y, frame_length=2 * hop, hop_length=hop, center=True)[0]
    return librosa.frames_to_time(np.arange(rms.size), sr=sr, hop_length=hop), rms


def trim(notes, times: np.ndarray, rms: np.ndarray, share: float, release: float, max_trim: float,
         min_gap: float, min_len: float, starts: bool, attack: float) -> tuple[int, int]:
    """Each note's end before a gap of at least min_gap (the last note always): back to the last frame at or
    above share x the note's peak RMS, plus release. With starts: a note's start after such a gap forward to the
    first frame at or above it, minus attack. Returns (ends moved, starts moved)."""
    if times.size < 2 or not notes:
        return 0, 0
    moved_end = moved_start = 0
    for k, n in enumerate(notes):
        if getattr(n, "kind", None) == "freestyle":
            continue
        a, b = int(np.searchsorted(times, n.start)), int(np.searchsorted(times, n.end))
        if b - a < 2:
            continue
        seg = rms[a:b]
        peak = float(seg.max())
        if peak <= 0:
            continue
        loud = np.flatnonzero(seg >= share * peak)
        nxt = notes[k + 1].start if k + 1 < len(notes) else float("inf")
        prv = notes[k - 1].end if k > 0 else float("-inf")
        if nxt - n.end >= min_gap:
            end = min(n.end, times[a + loud[-1]] + HOP_S + release)
            end = max(end, n.end - max_trim, n.start + min_len)
            if end < n.end - 1e-9:
                n.end = float(end)
                moved_end += 1
        if starts and n.start - prv >= min_gap:
            start = max(n.start, times[a + loud[0]] - attack)
            start = min(start, n.start + max_trim, n.end - min_len)
            if start > n.start + 1e-9:
                n.start = float(start)
                moved_start += 1
    return moved_end, moved_start
