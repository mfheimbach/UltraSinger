import logging
import librosa
import soundfile as sf

from modules.console_colors import blue_highlighted

log = logging.getLogger("ultrasinger.bpm")


def get_bpm_from_data(data, sampling_rate):
    """Get real bpm from audio data"""
    onset_env = librosa.onset.onset_strength(y=data, sr=sampling_rate)
    wav_tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sampling_rate)

    log.info(f"BPM is {blue_highlighted(str(round(wav_tempo[0], 2)))}")
    return wav_tempo[0]


def get_bpm_from_file(wav_file: str) -> float:
    """Get real bpm from audio file"""
    data, sampling_rate = sf.read(wav_file, dtype='float32')
    # Transpose if stereo to match librosa's expected format
    if len(data.shape) > 1:
        data = data.T
    # Convert to mono if stereo
    if data.ndim > 1:
        data = librosa.to_mono(data)
    return get_bpm_from_data(data, sampling_rate)



def get_beats_from_file(wav_file: str, start_bpm: float, tightness: float) -> dict:
    """Beat times of the song (librosa's dynamic-programming beat tracker on the onset strength) and the
    tempo they imply (the median beat interval): {"tempo": BPM, "times": [s, ...]}."""
    import numpy as np
    data, sampling_rate = sf.read(wav_file, dtype='float32')
    if data.ndim > 1:
        data = librosa.to_mono(data.T)
    onset_env = librosa.onset.onset_strength(y=data, sr=sampling_rate)
    _, frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sampling_rate, start_bpm=start_bpm,
                                        tightness=tightness)
    times = librosa.frames_to_time(frames, sr=sampling_rate).tolist()
    if len(times) < 2:
        return {"tempo": get_bpm_from_data(data, sampling_rate), "times": times}
    tempo = 60.0 / float(np.median(np.diff(times)))
    log.info(f"Beats: {len(times)}, {blue_highlighted(str(round(tempo, 2)))} BPM")
    return {"tempo": tempo, "times": times}
