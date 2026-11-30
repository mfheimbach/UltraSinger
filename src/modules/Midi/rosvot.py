"""ROSVOT (Li et al. 2024; MIT; https://github.com/RickyL-2000/ROSVOT) as a note segmenter: notes
inside our syllables, like GAME (segment.game), so the same downstream steps apply.

ROSVOT runs in its own environment (its README: Python 3.9, torch 2.1, pyworld, ...) from a local
clone with its checkpoints; `us setup rosvot` installs all of it (evaluation/setup.py).
We call its inference script as a subprocess, pass our syllable timings as word boundaries
(word_durs: gaps and syllables in seconds, from 0 to the end of the audio), and read back the
note pitches and durations it writes (npy/[note]<item>.npy: pitches, note_durs, contiguous from 0).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile

import numpy as np

log = logging.getLogger("ultrasinger.rosvot")

MIN_PIECE = 0.02     # s: note pieces inside a syllable shorter than this are dropped (ROSVOT merges < 20 ms)


def word_durations(timings: list[tuple[float, float]], total: float) -> list[float]:
    """Gap / syllable / gap / ... durations from 0 to total (ROSVOT's word_durs)."""
    out, cursor = [], 0.0
    for a, b in timings:
        a, b = max(a, cursor), max(b, cursor)
        if a > cursor:
            out.append(a - cursor)
        if b > a:
            out.append(b - a)
        cursor = b
    if total > cursor:
        out.append(total - cursor)
    return out


def notes_in_syllables(timings: list[tuple[float, float]], pitches, durations) -> list[list[tuple]]:
    """ROSVOT's contiguous notes (pitch 0 = rest) cut to each syllable: [(start, end, midi)] per timing."""
    starts = np.concatenate([[0.0], np.cumsum(durations)[:-1]])
    notes = [(s, s + d, float(p)) for s, d, p in zip(starts, durations, pitches) if p and p > 0]
    out = []
    for a, b in timings:
        pieces = [(max(a, s), min(b, e), p) for s, e, p in notes if min(b, e) - max(a, s) >= MIN_PIECE]
        out.append(pieces)
    return out


def run(audio_path: str, timings: list[tuple[float, float]], repo_dir: str, python: str, threshold: float,
        word_bounds: bool, device: str) -> list[list[tuple]]:
    import librosa
    from evaluation.setup import venv_python
    repo = os.path.expanduser(repo_dir or "")
    script = os.path.join(repo, "inference", "rosvot.py")
    python = os.path.expanduser(python) if python else venv_python(repo)
    if not repo or not os.path.isfile(script) or not os.path.exists(python) and not shutil.which(python):
        raise ModuleNotFoundError(f"ROSVOT is not installed in {repo}: run `us setup rosvot`")
    total = float(librosa.get_duration(path=audio_path))
    with tempfile.TemporaryDirectory(prefix="rosvot_") as tmp:
        item = {"item_name": "song", "wav_fn": os.path.abspath(audio_path)}
        if word_bounds:
            item["word_durs"] = word_durations(timings, total)
        meta = os.path.join(tmp, "meta.json")
        with open(meta, "w", encoding="utf-8") as f:
            json.dump([item], f)
        out = os.path.join(tmp, "out")
        for sub in ("npy", "midi"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        cmd = [python, script, "-o", out, "--metadata", meta, "--thr", str(threshold),
               "--ds_workers", "0", "--no_save_final_npy"]
        env = {**os.environ, "PYTHONPATH": repo}
        if device != "cuda":
            env["CUDA_VISIBLE_DEVICES"] = ""
        log.info("ROSVOT note segmentation")
        proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
        npy = os.path.join(out, "npy", "[note]song.npy")
        if proc.returncode != 0 or not os.path.exists(npy):
            raise RuntimeError(f"ROSVOT failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout)[-3000:]}")
        res = np.load(npy, allow_pickle=True).item()
    return notes_in_syllables(timings, res["pitches"], res["note_durs"])
