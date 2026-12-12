"""Evaluation songs: a catalog (pool of editions + what we know about songs), labels that keep every
song in its set (evaluation.labels: assigned once by a seeded split by artist group stratified by
edition, then kept; new songs get labels), and stratified subsets.

    experiments.yaml  songs: {catalog: data/catalog.yaml, labels: data/labels.yaml, seed, split: {train, holdout, test}, protected}
    songs(plan, {split: train, n: 50})                 ->  [Song(name, txt), ...]
    songs(plan, {split: train, names: ["A - B"]})      ->  these songs (all of the split)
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
NO_EDITION = "(no collection)"
LANGUAGE_STEPS = ("transcribe.whisper", "transcribe.qwen3", "words.align_text")


@dataclass(frozen=True)
class Song:
    name: str
    txt: str            # the reference chart
    edition: str = ""   # the pool folder (collection) it comes from
    language: str = ""  # the chart's #LANGUAGE

    def gt_sha(self) -> str:
        with open(self.txt, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:16]


def fold_of(name: str, k: int) -> int:
    """A song's cross-fitting fold (stable across runs and machines): a model trained without fold f is used
    for the songs of fold f, so no evaluated song was seen in training."""
    return int(hashlib.sha1(name.encode("utf-8")).hexdigest(), 16) % k


def fold_path(path: str, f: int) -> str:
    """model.pt -> model.fold1.pt"""
    root, ext = os.path.splitext(path)
    return f"{root}.fold{f}{ext}"


def slug(name: str) -> str:
    return re.sub(r"[^\w\-. ]", "_", name).strip()


def _song_folders(root: str):
    """Every folder below root that holds an UltraStar txt (USDB Syncer may nest by artist)."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):  # split sets are symlinks
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if any(f.lower().endswith(".txt") for f in filenames) and usdx.find_song_txt(dirpath):
            yield dirpath


def discover(songs_dir: str, only: list[str] | None = None, exclude: list[str] | None = None,
             missing: list | None = None, problems: dict | None = None) -> list[tuple[str, str, str]]:
    """(name, chart txt, language) of every song with audio below songs_dir; songs without audio go to
    `missing`; with `problems`, name -> why the chart can't be a reference (reference_problem)."""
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
        if problems is not None:
            why = reference_problem(song)
            if why:
                problems[name] = why
        out.append((name, txt, song.language))
    return out


APPENDED_S = 2.0       # notes ending this far after the audio: a second voice appended after the song


def _audio_seconds(path: str) -> float | None:
    try:
        import soundfile
        return float(soundfile.info(path).duration)
    except Exception:                    # a format libsndfile can't read (m4a, ...): not checked
        return None


def reference_problem(song: usdx.Song) -> str | None:
    """Why a chart can't serve as a reference, or None: made by UltraSinger itself (its #CREATOR or
    #COMMENT names it; training on it would teach our own mistakes), or notes running past the end of the
    audio (a duet's second voice appended after the song)."""
    made_by = " ".join(song.headers.get(k, "") for k in ("CREATOR", "COMMENT", "AUTHOR")).lower()
    if "ultrasinger" in made_by:
        return "made by UltraSinger"
    audio = song.audio_path()
    if song.notes and audio:
        length = _audio_seconds(audio)
        end = max(n.end for n in song.notes)
        if length and end > length + APPENDED_S:
            return f"notes end {end - length:.0f} s after the audio (a second voice appended?)"
    return None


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
    excluded: tuple = ()    # (Song, edition) the catalog excludes
    pool: str = ""          # the pool folder
    notes: tuple = ()       # (name, reason) of the catalog's exclusions and hard songs
    missing: tuple = ()     # names of song folders without audio
    problems: tuple = ()    # (name, why) of charts found unfit as references (reference_problem): excluded


def pool_path(path: str, pool: str) -> str:
    """The catalog's pool folder: absolute, or relative to the repository (the catalog's parent's parent)."""
    pool = os.path.expanduser(str(pool))
    return pool if os.path.isabs(pool) else os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), pool))


_SCANS: dict = {}       # catalog path -> (signature, Catalog): the pool is scanned again only when it changes
_WARNED: dict = {}


def _signature(path: str) -> tuple:
    """The catalog file and the pool's folders two levels down, with their modification times: adding,
    removing or renaming a song changes its folder's time."""
    import yaml
    st = os.stat(path)
    with open(path, encoding="utf-8") as f:
        pool = pool_path(path, (yaml.safe_load(f) or {}).get("pool", ""))
    out = [(path, st.st_mtime_ns)]
    try:
        with os.scandir(pool) as top:
            for e in top:
                if e.is_dir():
                    out.append((e.path, e.stat().st_mtime_ns))
                    with os.scandir(e.path) as sub:
                        out += [(x.path, x.stat().st_mtime_ns) for x in sub if x.is_dir()]
        out.append((pool, os.stat(pool).st_mtime_ns))
    except OSError:
        out.append((pool, None))
    return tuple(sorted(out))


def catalog(path: str) -> Catalog:
    """The song pool (one folder per edition) with the catalog's exclusions, hard songs, burned songs
    (these seed the labels of songs seen for the first time; evaluation.labels keeps them). Kept until the
    catalog or a pool folder changes."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"no song folder chosen yet (no catalog at {path}): choose it in the workbench "
                                "(Songs) or with `us songs --pool DIR`")
    key = os.path.abspath(path)
    sig = _signature(path)
    if key in _SCANS and _SCANS[key][0] == sig:
        return _SCANS[key][1]
    cat = _scan(path)
    _SCANS[key] = (sig, cat)
    return cat


def _scan(path: str) -> Catalog:
    import yaml
    if not os.path.exists(path):
        raise FileNotFoundError(f"no song catalog at {path}: copy data/catalog.example.yaml there and fill it in")
    with open(path, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    pool = pool_path(path, c["pool"])
    if not os.path.isdir(pool):
        raise FileNotFoundError(f"the song pool {pool} (catalog {path}: pool) is not a folder")
    usable, hard, excluded, missing, problems = [], [], [], [], {}
    found = discover(pool, missing=missing, problems=problems)
    if missing and _WARNED.get(pool) != tuple(missing):           # once, not on every look at the pool
        _WARNED[pool] = tuple(missing)
        import logging
        logging.getLogger("ultrasinger.songs").warning(
            f"{len(missing)} songs in the pool have no audio (left out), e.g. {missing[0]}")
    exc, hrd = c.get("exclude") or {}, c.get("hard") or {}
    exc = exc if isinstance(exc, dict) else dict.fromkeys(exc, "")
    for name, why in problems.items():
        exc.setdefault(name, why)                                   # the catalog's own reason wins
    for name, txt, lang in found:
        parts = os.path.relpath(txt, pool).split(os.sep)
        edition = parts[0] if len(parts) > 2 else NO_EDITION       # a song folder right in the pool: no collection
        song = (Song(name, txt, edition, lang), edition)
        (excluded if name in exc else hard if name in hrd else usable).append(song)
    notes = tuple((n, str(r)) for d in (exc, hrd) if isinstance(d, dict) for n, r in d.items() if r)
    return Catalog(tuple(usable), tuple(hard), frozenset(c.get("burned") or ()), tuple(excluded), pool, notes,
                   tuple(missing), tuple(sorted(problems.items())))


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


def _spread(items: list, key, seed: int, order) -> list:
    """items in an order that keeps every prefix proportional across key's groups: each group's items (in
    their own order) sit at evenly spaced positions (rank + a seeded offset) / group size; sorting by that
    position interleaves the groups. Any prefix holds each group in proportion (within one item)."""
    groups: dict = {}
    for it in items:
        groups.setdefault(key(it), []).append(it)
    placed = []
    for g, members in groups.items():
        u = int(_h(seed, f"offset|{g}")[:8], 16) / 16 ** 8
        for r, it in enumerate(order(members)):
            placed.append(((r + u) / len(members), str(g), it))
    return [it for *_, it in sorted(placed, key=lambda x: (x[0], x[1]))]


def subset(songs: list[tuple[Song, str]], n: int | str | None, seed: int, skip: int = 0,
           among: set | None = None, among_skip: int = 0) -> list[Song]:
    """n songs stratified by language, and by edition within each language: any n holds the languages and
    editions in proportion (a 3-song run is not three songs of one language), each edition's songs in
    seeded hash order, so a larger subset contains a smaller one. n None / "all": every song. skip: leave
    out the first `skip` songs of that order (e.g. the songs a 15-song tuning run used: skip 15). among: of the
    songs after `skip`, only these (e.g. songs that so far ran only in the intake): the first n of them, after
    `among_skip` of them (the next fresh batch once the first was used)."""
    if n in (None, "all"):
        return [s for s, _ in songs]
    n, skip = int(n), int(skip or 0)
    if among is None and not 0 < n <= len(songs) - skip:
        raise ValueError(f"subset of {n} after {skip}: need 1..{len(songs) - skip} songs")
    by_hash = lambda v: sorted(v, key=lambda x: _h(seed, x[0].name))            # noqa: E731
    within_lang = lambda v: _spread(v, lambda x: x[1], seed, by_hash)            # noqa: E731  editions spread
    ordered = _spread(songs, lambda x: x[0].language.lower(), seed, within_lang)
    rest = ordered[skip:] if among is None else [x for x in ordered[skip:] if x[0].name in among][among_skip:]
    if not 0 < n <= len(rest):
        raise ValueError(f"subset of {n} after {skip}{' among the listed songs' if among else ''}: {len(rest)} there")
    return sorted((s for s, _ in rest[:n]), key=lambda s: s.name)


def songs(plan: dict, sel: dict, allow_protected: bool = False) -> list[Song]:
    """Songs of a selection {split, n? (skip? among?) | names?, burned?}: the songs labelled with that split
    (evaluation.labels; new songs in the pool get labels first). names: exactly these songs (each must
    carry the split's label). burned: exclude -> only songs no decision was made on."""
    from evaluation import labels
    cfg = plan["songs"]
    if sel["split"] in (cfg.get("protected") or []) and not allow_protected:
        raise PermissionError(f"split {sel['split']!r} is for decisions only (tuning's holdout score, final test); experiments use train")
    cat, doc = labels.current(plan)
    known = tuple(cfg["split"]) + ("hard",)
    if sel["split"] not in known:
        raise ValueError(f"no split {sel['split']!r} (splits: {sorted(known)})")
    found = {s.name: (s, e) for s, e in cat.songs + cat.hard + cat.excluded}
    pool = sorted((found[n] for n, x in doc["songs"].items() if x["split"] == sel["split"] and n in found),
                  key=lambda x: x[0].name)
    if sel.get("burned") == "exclude":
        pool = [(s, e) for s, e in pool if s.name not in doc["burned"]]
    if sel.get("names"):
        here = {s.name: s for s, _ in pool}
        wrong = [n for n in sel["names"] if n not in here]
        if wrong:
            raise ValueError(f"not {sel['split']} songs (or not in the pool): {wrong}")
        return sorted((here[n] for n in dict.fromkeys(sel["names"])), key=lambda s: s.name)
    among = None
    if sel.get("among"):
        from evaluation.intake import read_names
        among = set(read_names(sel["among"]))
    return subset(pool, sel.get("n"), int(cfg["seed"]), int(sel.get("skip") or 0), among,
                  int(sel.get("among_skip") or 0))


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
