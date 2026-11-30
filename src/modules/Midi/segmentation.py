"""Syllable segmentation into note pieces along the pitch contour."""

import copy

import librosa

from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscribedData import TranscribedData


def split_syllables_by_contour(
        transcribed_data: list[TranscribedData],
        pitched_data: PitchedData,
        min_duration: float,
        smooth_frames: int,
        conf_threshold: float,
        tuning_correction: bool,
        tuning_min_frames: int,
        min_voiced_frames: int) -> list[TranscribedData]:
    """Split syllables where the sung pitch actually changes (alternative to the fixed 16th grid).

    Per syllable: smoothed semitone contour of the confident frames, run-length encoded;
    runs shorter than min_duration are merged into the neighbour with the closer pitch.
    Each remaining run becomes a sub-segment ("~" continuation like the grid split)."""
    import numpy as np
    from scipy.signal import medfilt
    from modules.Pitcher.tuning import estimate_tuning_offset

    times = np.asarray(pitched_data.times, dtype=float)
    freqs = np.asarray(pitched_data.frequencies, dtype=float)
    confs = np.asarray(pitched_data.confidence, dtype=float)
    tuning = estimate_tuning_offset(pitched_data, conf_threshold, tuning_min_frames) if tuning_correction else 0.0
    kernel = smooth_frames if smooth_frames % 2 == 1 else smooth_frames + 1

    new_data = []
    for data in transcribed_data:
        a, b = np.searchsorted(times, [data.start, data.end])
        f, c = freqs[a:b], confs[a:b]
        voiced = (c > conf_threshold) & (f > 0)
        if data.end - data.start < 2 * min_duration or voiced.sum() < min_voiced_frames:
            new_data.append(data)
            continue
        m = np.full(f.shape, np.nan)
        m[voiced] = librosa.hz_to_midi(f[voiced]) - tuning
        idx = np.arange(len(m))
        m = np.interp(idx, idx[voiced], m[voiced])  # fill unvoiced gaps from neighbours
        if len(m) >= kernel:
            m = medfilt(m, kernel)
        q = np.round(m).astype(int)

        # run-length encode: [pitch, start_idx, end_idx)
        runs = []
        for i, v in enumerate(q):
            if runs and runs[-1][0] == v:
                runs[-1][2] = i + 1
            else:
                runs.append([v, i, i + 1])
        frame_dt = (data.end - data.start) / max(len(q), 1)
        while len(runs) > 1:
            durs = [(r[2] - r[1]) * frame_dt for r in runs]
            k = int(np.argmin(durs))
            if durs[k] >= min_duration:
                break
            if k == 0:
                j = 1
            elif k == len(runs) - 1:
                j = k - 1
            else:
                j = k - 1 if abs(runs[k - 1][0] - runs[k][0]) <= abs(runs[k + 1][0] - runs[k][0]) else k + 1
            lo, hi = min(k, j), max(k, j)
            runs[lo] = [runs[j][0], runs[lo][1], runs[hi][2]]
            del runs[hi]

        if len(runs) == 1:
            new_data.append(data)
            continue
        has_space = str(data.word).endswith(" ")
        for n, (_v, i0, i1) in enumerate(runs):
            seg = copy.deepcopy(data) if n == 0 else TranscribedData()
            seg.start = data.start + i0 * frame_dt
            seg.end = data.start + i1 * frame_dt if n < len(runs) - 1 else data.end
            seg.word = (data.word[:-1] if has_space else data.word) if n == 0 else "~"
            seg.is_hyphen = True
            seg.is_word_end = False
            new_data.append(seg)
        if has_space:
            new_data[-1].word += " "
            new_data[-1].is_word_end = True
    return new_data

