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


PAD = 1.0     # s of audio kept around the singing of a piece


def pieces(timings: list[tuple[float, float]], total: float, max_seconds: float) -> list[tuple[float, float]]:
    """(start, end) pieces of at most max_seconds covering every syllable (ROSVOT has a fixed maximum
    input length). Pieces end and start in the gaps between syllables, never inside one, with up to PAD
    of silence around the singing; long instrumental stretches are left out. A single syllable longer
    than max_seconds stays whole."""
    if not timings:
        return []
    out = []
    start = max(0.0, timings[0][0] - PAD)
    prev_end = timings[0][1]
    for a, b in timings[1:]:
        if b - start > max_seconds:
            gap = max(0.0, a - prev_end)
            out.append((start, min(prev_end + min(PAD, gap / 2), total)))
            start = max(a - min(PAD, gap / 2), 0.0)
        prev_end = max(prev_end, b)
    out.append((start, min(prev_end + PAD, total)))
    return out


def run(audio_path: str, timings: list[tuple[float, float]], repo_dir: str, python: str, threshold: float,
        word_bounds: bool, device: str, max_seconds: float) -> list[list[tuple]]:
    """ROSVOT on pieces of at most max_seconds (one call for all pieces), notes cut to our syllables."""
    import librosa
    import soundfile as sf
    from evaluation.setup import venv_python
    repo = os.path.expanduser(repo_dir or "")
    script = os.path.join(repo, "inference", "rosvot.py")
    python = os.path.expanduser(python) if python else venv_python(repo)
    if not repo or not os.path.isfile(script) or not os.path.exists(python) and not shutil.which(python):
        raise ModuleNotFoundError(f"ROSVOT is not installed in {repo}: run `us setup rosvot`")
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    total = len(y) / sr
    parts = pieces(timings, total, max_seconds)
    with tempfile.TemporaryDirectory(prefix="rosvot_") as tmp:
        items, members = [], []
        for k, (c0, c1) in enumerate(parts):
            idx = [i for i, (a, _) in enumerate(timings) if c0 <= a < c1]
            local = [(timings[i][0] - c0, min(timings[i][1], c1) - c0) for i in idx]
            wav = os.path.join(tmp, f"c{k:03d}.wav")
            sf.write(wav, y[int(c0 * sr):int(c1 * sr)], sr)
            item = {"item_name": f"c{k:03d}", "wav_fn": wav}
            if word_bounds:
                item["word_durs"] = word_durations(local, c1 - c0)
            items.append(item)
            members.append((idx, local))
        meta = os.path.join(tmp, "meta.json")
        with open(meta, "w", encoding="utf-8") as f:
            json.dump(items, f)
        out = os.path.join(tmp, "out")
        for sub in ("npy", "midi"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        cmd = [python, script, "-o", out, "--metadata", meta, "--thr", str(threshold),
               "--ds_workers", "0", "--no_save_final_npy"]
        env = {**os.environ, "PYTHONPATH": repo}
        if device != "cuda":
            env["CUDA_VISIBLE_DEVICES"] = ""
        log.info(f"ROSVOT note segmentation ({len(parts)} pieces of at most {max_seconds:.0f} s)")
        proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
        result: list[list[tuple]] = [[] for _ in timings]
        for item, (c0, _), (idx, local) in zip(items, parts, members):
            npy = os.path.join(out, "npy", f"[note]{item['item_name']}.npy")
            if proc.returncode != 0 or not os.path.exists(npy):
                raise RuntimeError(f"ROSVOT failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout)[-3000:]}")
            res = np.load(npy, allow_pickle=True).item()
            for i, notes in zip(idx, notes_in_syllables(local, res["pitches"], res["note_durs"])):
                result[i] = [(a + c0, b + c0, p) for a, b, p in notes]
    return result
