"""Learned segmentation: labels, F1, a tiny training run, save/load, and the stage on a synthetic vocal."""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluation import segmentation_train as st  # noqa: E402
from modules.Segmentation import features as sf  # noqa: E402
from modules.Segmentation.decode import PredictedNote  # noqa: E402


def _vocal(tmp_path, notes):
    """A sine 'vocal' singing the notes [(start, end, midi)] and its pitch track (10 ms)."""
    import soundfile as sfile
    dur = max(e for _, e, _ in notes) + 1.0
    sr = 16000
    y = np.zeros(int(dur * sr), np.float32)
    t = np.arange(0, dur, 0.01)
    hz, conf = np.zeros(t.size), np.zeros(t.size)
    for s, e, m in notes:
        f = 440 * 2 ** ((m - 69) / 12)
        a, b = int(s * sr), int(e * sr)
        y[a:b] = 0.3 * np.sin(2 * np.pi * f * np.arange(b - a) / sr)
        sel = (t >= s) & (t < e)
        hz[sel], conf[sel] = f, 0.9
    path = str(tmp_path / "v.wav")
    sfile.write(path, y, sr)
    return path, t, hz, conf


def test_labels_and_f1():
    notes = np.array([[0, 160, 60, 0], [160, 480, 62, 0], [800, 960, 0, 2]], float)
    cls, onset = st.frame_labels(notes, 70)
    assert cls[0] == 1 and cls[55] == 2 and cls[65] == 0 and onset[0] == 1.0 and onset[10] == 1.0
    exact = [PredictedNote(0.0, 0.16, 60), PredictedNote(0.16, 0.48, 62)]
    assert st.notes_f1(exact, notes) == 1.0
    assert st.notes_f1([PredictedNote(0.0, 0.48, 66)], notes) == 0.0


def test_train_save_load_and_stage(tmp_path):
    import torch

    from modules.Segmentation.model import SegNet, load_model, predict, save_model
    song = [(0.5 + 0.6 * k, 0.9 + 0.6 * k, 60 + (k % 5)) for k in range(12)]
    path, t, hz, conf = _vocal(tmp_path, song)
    a = sf.analyse(path, t, hz, conf)
    x = sf.model_input(a)
    assert x.shape[1] == sf.N_MELS + sf.N_EXTRA and abs(len(x) * sf.FRAME_S - a.duration) < 0.05
    data = tmp_path / "data"
    data.mkdir()
    for i in range(4):
        np.savez_compressed(data / f"s{i}.npz", f0_t=a.f0_t, f0_hz=a.f0_hz, f0_conf=a.f0_conf, logmel=a.logmel, rms=a.rms,
                            duration=a.duration, notes=np.array([[s * 1000, e * 1000, m, 0] for s, e, m in song]),
                            ref_fit=1.0, song=f"s{i}")
    torch.set_num_threads(2)
    r = st.train(str(data), str(tmp_path / "seg.pt"), epochs=1, steps=2, batch=2, min_songs=4, val_fraction=0.25)
    assert os.path.isfile(r["model"]) and 0.0 <= r["val_f1"] <= 1.0
    model, decode = load_model(r["model"])
    probs, on = predict(model, x)
    assert probs.shape == (len(x), 3) and on.shape == (len(x),)
    save_model(tmp_path / "again.pt", SegNet(), decode)
    # the stage: syllables placed onto what the (barely trained) network hears, pitches beside them
    import pipeline.stages  # noqa: F401
    from modules.Speech_Recognition.TranscribedData import TranscribedData
    from pipeline.core import REGISTRY
    stage = REGISTRY["segment.learned"]({"model": r["model"], "max_shift": 1.5, "skip_note": 0.3, "no_note": 0.8,
                                         "split": 0.1, "max_notes": 4}, {}, {})
    syl = [TranscribedData(word=f"la{k} ", start=s, end=e) for k, (s, e, _m) in enumerate(song)]
    out = stage.run(NS(device="cpu"), syl, path, NS(times=t, frequencies=hz, confidence=conf))
    assert len(out["syllables"]) == len(out["game"]) >= len(syl)
