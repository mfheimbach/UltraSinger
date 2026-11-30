"""Evaluation songs: find charted songs in a folder, named song sets from the config, subsets.

    config.yaml  evaluation: {sets: {train: path, holdout: path, ...}, protected: [test], ...}
    songs(cfg, {set: train, n: 50, seed: 0})  ->  [Song(name, txt), ...]
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

import numpy as np

from evaluation import usdx

LANG_ALIASES = {"englisch": "en", "deutsch": "de", "german": "de", "english": "en", "spanisch": "es",
                "französisch": "fr", "italienisch": "it", "niederländisch": "nl", "dutch": "nl",
                "polnisch": "pl", "polish": "pl", "french": "fr", "italian": "it"}
LANGUAGE_STEPS = ("transcribe.whisper", "transcribe.qwen3", "words.align_text")


@dataclass(frozen=True)
class Song:
    name: str
    txt: str            # the reference chart

    def gt_sha(self) -> str:
        with open(self.txt, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:16]


def slug(name: str) -> str:
    return re.sub(r"[^\w\-. ]", "_", name).strip()


def _song_folders(root: str):
    """Every folder below root that holds an UltraStar txt (USDB Syncer may nest by artist)."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):  # split sets are symlinks
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if any(f.lower().endswith(".txt") for f in filenames) and usdx.find_song_txt(dirpath):
            yield dirpath


def discover(songs_dir: str, only: list[str] | None = None, exclude: list[str] | None = None) -> list[tuple[str, str]]:
    """(name, chart txt) of every song with audio below songs_dir."""
    out = []
    songs_dir = os.path.abspath(songs_dir)
    for folder in _song_folders(songs_dir):
        name = os.path.basename(folder)
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        if exclude and any(x.lower() in name.lower() for x in exclude):
            continue
        txt = usdx.find_song_txt(folder)
        song = usdx.read(txt)
        audio = song.audio_path()
        if not audio or not os.path.exists(audio):
            print(f"skip {name}: audio missing ({audio})")
            continue
        if song.is_duet:
            print(f"note {name}: duet, only P1 is scored")
        out.append((name, txt))
    return out


def subset(names: list[str], n: int | str | None, seed: int) -> list[str]:
    """A fixed random subset: the prefix of one fixed shuffle, so a larger subset contains a smaller one
    (their caches are shared). n None / "all": every song."""
    if n in (None, "all"):
        return sorted(names)
    n = int(n)
    if not 0 < n <= len(names):
        raise ValueError(f"subset of {n}: need 1..{len(names)} songs")
    return sorted(np.random.default_rng(int(seed)).permutation(sorted(names))[:n].tolist())


def songs(cfg: dict, sel: dict | str, allow_protected: bool = False) -> list[Song]:
    """Songs of a selection {set, n?, seed?} (or a set name) from the config's evaluation.sets.
    Protected sets (the final test split) only with allow_protected."""
    sel = {"set": sel} if isinstance(sel, str) else sel
    ev = cfg["evaluation"]
    sets = ev["sets"]
    if sel["set"] not in sets:
        raise ValueError(f"config evaluation.sets has no set {sel['set']!r} (sets: {sorted(sets)})")
    if sel["set"] in (ev.get("protected") or []) and not allow_protected:
        raise PermissionError(f"set {sel['set']!r} is protected (final confirmation only): --allow-protected")
    found = dict(discover(sets[sel["set"]]))
    keep = subset(list(found), sel.get("n"), sel.get("seed", 0))
    return [Song(n, found[n]) for n in keep]


def language_code(name: str) -> str:
    key = (name or "").strip().lower()
    if "roman" in key:
        return "en"  # romanized lyrics: Latin-alphabet aligner fits better than the native-script one
    if key in LANG_ALIASES:
        return LANG_ALIASES[key]
    import langcodes
    if not key:
        raise ValueError("chart has no #LANGUAGE (needed with gt_language)")
    try:
        return langcodes.find(key).language
    except LookupError:
        raise ValueError(f"unknown chart language {name!r} (add it to LANG_ALIASES)") from None
