"""Evaluation songs: a catalog (pool of editions + what we know about songs), a seeded split by artist
group stratified by edition, and stratified subsets. Nothing is picked by hand.

    experiments.yaml  songs: {catalog: data/catalog.yaml, seed, split: {train, holdout, test}, protected}
    songs(plan, {split: train, n: 50})  ->  [Song(name, txt), ...]
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

from evaluation import usdx

LANG_ALIASES = {"englisch": "en", "deutsch": "de", "german": "de", "english": "en", "spanisch": "es",
                "französisch": "fr", "italienisch": "it", "niederländisch": "nl", "dutch": "nl",
                "polnisch": "pl", "polish": "pl", "french": "fr", "italian": "it"}
LANGUAGE_STEPS = ("transcribe.whisper", "transcribe.qwen3", "words.align_text")


@dataclass(frozen=True)
class Song:
    name: str
    txt: str            # the reference chart
    edition: str = ""   # the pool folder (collection) it comes from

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


def discover(songs_dir: str, only: list[str] | None = None, exclude: list[str] | None = None,
             missing: list | None = None) -> list[tuple[str, str]]:
    """(name, chart txt) of every song with audio below songs_dir; songs without audio go to `missing`."""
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
            if missing is not None:
                missing.append(name)
            continue
        out.append((name, txt))
    return out


def voices(name: str) -> set[str]:
    """Singers of 'Artist - Title': feat./&/+/vs./comma partners count as voices of the song."""
    artist = name.split(" - ", 1)[0]
    return {v.strip().lower() for v in re.split(r" feat\. | ft\. | & | \+ | vs\. |, | x ", artist) if v.strip()}


def _h(seed: int, key: str) -> str:
    return hashlib.sha1(f"{seed}|{key}".encode()).hexdigest()


@dataclass(frozen=True)
class Catalog:
    songs: tuple            # (Song, edition) of every usable song in the pool
    hard: tuple             # (Song, edition) kept apart
    burned: frozenset       # names never put in the test split


def catalog(path: str) -> Catalog:
    """The song pool (one folder per edition) with the catalog's exclusions, hard songs, burned songs."""
    import yaml
    if not os.path.exists(path):
        raise FileNotFoundError(f"no song catalog at {path}: copy data/catalog.example.yaml there and fill it in")
    with open(path, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    pool = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), c["pool"])) \
        if not os.path.isabs(c["pool"]) else c["pool"]
    usable, hard, missing = [], [], []
    found = discover(pool, missing=missing)
    if missing:
        import logging
        logging.getLogger("ultrasinger.songs").warning(
            f"{len(missing)} songs in the pool have no audio (left out), e.g. {missing[0]}")
    for name, txt in found:
        edition = os.path.relpath(txt, pool).split(os.sep)[0]
        if name in (c.get("exclude") or {}):
            continue
        (hard if name in (c.get("hard") or {}) else usable).append((Song(name, txt, edition), edition))
    return Catalog(tuple(usable), tuple(hard), frozenset(c.get("burned") or ()))


def split(cat: Catalog, fractions: dict[str, float], seed: int) -> dict[str, list[tuple[Song, str]]]:
    """Seeded split by artist group (a voice never sits in two splits), stratified by edition: each
    group goes with its main edition; inside an edition, groups in seeded hash order fill the split
    furthest below its share. Groups with a burned song never go to 'test'."""
    names = [s.name for s, _ in cat.songs]
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    by_voice: dict[str, str] = {}
    for n in names:
        for v in voices(n):
            if v in by_voice:
                parent[find(n)] = find(by_voice[v])
            else:
                by_voice[v] = n
    groups: dict[str, list] = {}
    for s, e in cat.songs:
        groups.setdefault(find(s.name), []).append((s, e))
    by_edition: dict[str, list] = {}
    for g, members in groups.items():
        eds = [e for _, e in members]
        main = max(sorted(set(eds)), key=eds.count)
        by_edition.setdefault(main, []).append(g)
    out = {k: [] for k in fractions}
    g_filled = {k: 0 for k in fractions}
    g_total = 0
    for edition in sorted(by_edition):
        gs = sorted(by_edition[edition], key=lambda g: _h(seed, g))
        total = sum(len(groups[g]) for g in gs)
        filled = {k: 0 for k in fractions}
        for g in gs:
            n = len(groups[g])
            g_total += n
            allowed = [k for k in fractions if not (k == "test" and any(s.name in cat.burned for s, _ in groups[g]))]
            # the split furthest below its share in this edition; ties (small editions) by the overall share
            k = max(allowed, key=lambda k: (round(fractions[k] * total - filled[k], 9),
                                            fractions[k] * g_total - g_filled[k], -list(fractions).index(k)))
            filled[k] += n
            g_filled[k] += n
            out[k] += groups[g]
    return {k: sorted(v, key=lambda x: x[0].name) for k, v in out.items()}


def subset(songs: list[tuple[Song, str]], n: int | str | None, seed: int) -> list[Song]:
    """n songs stratified by edition (largest remainder), each edition's songs in seeded hash order, so
    a larger subset contains a smaller one. n None / "all": every song."""
    if n in (None, "all"):
        return [s for s, _ in songs]
    n = int(n)
    if not 0 < n <= len(songs):
        raise ValueError(f"subset of {n}: need 1..{len(songs)} songs")
    by_ed: dict[str, list] = {}
    for s, e in songs:
        by_ed.setdefault(e, []).append(s)
    quota = {e: n * len(v) / len(songs) for e, v in by_ed.items()}
    take = {e: int(q) for e, q in quota.items()}
    for e in sorted(quota, key=lambda e: (-(quota[e] - take[e]), e))[: n - sum(take.values())]:
        take[e] += 1
    out = []
    for e, v in by_ed.items():
        out += sorted(v, key=lambda s: _h(seed, s.name))[: take[e]]
    return sorted(out, key=lambda s: s.name)


def songs(plan: dict, sel: dict, allow_protected: bool = False) -> list[Song]:
    """Songs of a selection {split, n?, burned?} from the plan's song settings (catalog, seed,
    fractions). burned: exclude -> only songs no decision was made on."""
    cfg = plan["songs"]
    if sel["split"] in (cfg.get("protected") or []) and not allow_protected:
        raise PermissionError(f"split {sel['split']!r} is for decisions only (tuning's holdout score, final test); experiments use train")
    cat = catalog(cfg["catalog"])
    if sel["split"] == "hard":
        pool = list(cat.hard)
    else:
        parts = split(cat, cfg["split"], int(cfg["seed"]))
        if sel["split"] not in parts:
            raise ValueError(f"no split {sel['split']!r} (splits: {sorted(parts)} and hard)")
        pool = parts[sel["split"]]
    if sel.get("burned") == "exclude":
        pool = [(s, e) for s, e in pool if s.name not in cat.burned]
    return subset(pool, sel.get("n"), int(cfg["seed"]))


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
