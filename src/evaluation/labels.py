"""Song labels: which set every song of the pool belongs to, kept across runs.

    data/labels.yaml (local, git-ignored, next to the catalog; experiments.yaml songs: labels)
      songs:  name: {split: train | holdout | test | hard | exclude, edition, by: auto | hand, since, note?}
      burned: name: {since, why}

A song is labelled once and keeps its label: new songs in the pool get one, nothing moves unless changed
by hand. The first labelling is the seeded split (evaluation.songs.split: by artist group, stratified by
edition) with the catalog's hard and excluded songs; later songs join the set of an artist they share a
voice with, else the set furthest below its share in their edition. Songs that left the pool keep their
label (they get it back when they return).

Charts unfit as references (made by UltraSinger, a second voice appended after the song: songs.reference_problem)
are labelled exclude, also when found after their label was given (unless labelled by hand).

Burned songs (a decision was made on them: `us adopt`) are left out of later holdout scores; when the
objective changes, unburn them all (`us songs --unburn`, or the workbench).
"""
from __future__ import annotations

import datetime
import os
import threading

import yaml

SETS = ("train", "holdout", "test", "hard", "exclude")
HEADER = """\
# Song labels (us songs; the workbench's Songs): the set every song belongs to.
# Assigned once by the seeded split (by artist group, stratified by edition), then kept: new songs in
# the pool get labels, nothing moves unless changed by hand (by: hand). Local data, never in git.
# burned: songs a decision was made on (left out of later holdout scores); unburn when the objective changes.
"""
_LOCK = threading.Lock()


def path_of(plan: dict) -> str:
    cfg = plan["songs"]
    return cfg.get("labels") or os.path.join(os.path.dirname(os.path.abspath(cfg["catalog"])), "labels.yaml")


def _today() -> str:
    return datetime.date.today().isoformat()


def load(path: str) -> dict:
    if not os.path.exists(path):
        return {"songs": {}, "burned": {}}
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    doc.setdefault("songs", {})
    doc.setdefault("burned", {})
    doc["songs"] = doc["songs"] or {}
    doc["burned"] = doc["burned"] or {}
    bad = {n: x.get("split") for n, x in doc["songs"].items() if not isinstance(x, dict) or x.get("split") not in SETS}
    if bad:
        raise ValueError(f"{path}: labels must be one of {SETS}: {dict(list(bad.items())[:5])}")
    return doc


def save(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = {"songs": {n: doc["songs"][n] for n in sorted(doc["songs"])}, "burned": {n: doc["burned"][n] for n in sorted(doc["burned"])}}
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(HEADER)
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False, width=4096, default_flow_style=None)
    os.replace(tmp, path)


def _groups(names: list[str]) -> dict[str, str]:
    """name -> its artist group's root (songs sharing a voice, evaluation.songs.voices)."""
    from evaluation.songs import voices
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
    return {n: find(n) for n in names}


def sync(cat, fractions: dict, seed: int, doc: dict) -> list[str]:
    """Label the pool's songs that have no label yet (doc changes in place); the names labelled."""
    from evaluation.songs import _h, split
    labels, today = doc["songs"], _today()
    note = dict(cat.notes)
    everything = list(cat.songs) + list(cat.hard) + list(cat.excluded)
    new = [(s, e) for s, e in everything if s.name not in labels]
    moved = []                                       # unfit references found later (songs.reference_problem): out
    for n, why in getattr(cat, "problems", ()):
        x = labels.get(n)
        if x and x.get("by", "auto") == "auto" and x["split"] != "exclude":
            x.update(split="exclude", since=today, note=why)
            moved.append(n)
    if not new:
        return moved

    def put(s, e, k):
        labels[s.name] = {"split": k, "edition": e, "by": "auto", "since": today, **({"note": note[s.name]} if s.name in note else {})}
    if not labels:                                   # the first labelling: the seeded split, as before labels existed
        for k, members in split(cat, fractions, seed).items():
            for s, e in members:
                put(s, e, k)
        for s, e in cat.hard:
            put(s, e, "hard")
        for s, e in cat.excluded:
            put(s, e, "exclude")
        for n in cat.burned:
            doc["burned"].setdefault(n, {"since": today, "why": "from the catalog's burned list"})
        return [s.name for s, _ in new] + moved
    hard = {s.name for s, _ in cat.hard}
    excluded = {s.name for s, _ in cat.excluded}
    rest = []
    for s, e in new:
        if s.name in excluded:
            put(s, e, "exclude")
        elif s.name in hard:
            put(s, e, "hard")
        else:
            rest.append((s, e))
    root = _groups(sorted(set(labels) | {s.name for s, _ in rest}))
    groups: dict[str, list] = {}
    for s, e in rest:
        groups.setdefault(root[s.name], []).append((s, e))
    order = list(fractions)
    filled_ed: dict = {}
    filled = dict.fromkeys(order, 0)
    for x in labels.values():
        if x["split"] in fractions:
            filled_ed.setdefault(x.get("edition", ""), dict.fromkeys(order, 0))[x["split"]] += 1
            filled[x["split"]] += 1
    labelled_in: dict[str, list] = {}
    for n, r in root.items():
        if n in labels and labels[n]["split"] in fractions:
            labelled_in.setdefault(r, []).append(labels[n]["split"])
    for g in sorted(groups, key=lambda g: _h(seed, g)):
        members = groups[g]
        known = labelled_in.get(g, [])
        eds = [e for _, e in members]
        ed = max(sorted(set(eds)), key=eds.count)
        here = filled_ed.setdefault(ed, dict.fromkeys(order, 0))
        if known:                                    # an artist already labelled: the same set (a voice never sits in two)
            k = max(order, key=lambda k: (known.count(k), -order.index(k)))
        else:
            tot_ed = sum(here.values()) + len(members)
            tot = sum(filled.values()) + len(members)
            k = max(order, key=lambda k: (round(fractions[k] * tot_ed - here[k], 9), fractions[k] * tot - filled[k], -order.index(k)))
        for s, e in members:
            put(s, e, k)
        here[k] += len(members)
        filled[k] += len(members)
    return [s.name for s, _ in new] + moved


def current(plan: dict):
    """(catalog, labels) with every song of the pool labelled (new labels saved)."""
    from evaluation.songs import catalog
    cfg = plan["songs"]
    cat = catalog(cfg["catalog"])
    path = path_of(plan)
    with _LOCK:
        doc = load(path)
        if sync(cat, cfg["split"], int(cfg["seed"]), doc):
            save(path, doc)
    return cat, doc


def _edit(plan: dict, change) -> dict:
    path = path_of(plan)
    with _LOCK:
        doc = load(path)
        change(doc)
        save(path, doc)
    return doc


def resolve(doc: dict, name: str) -> str:
    """A song by its full name, or by a part of it that only one song's name contains (case ignored)."""
    if name in doc["songs"]:
        return name
    hits = [n for n in doc["songs"] if name.casefold() in n.casefold()]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"no song matches {name!r}" if not hits else
                     f"{name!r} matches {len(hits)} songs: {', '.join(hits[:5])}{' …' if len(hits) > 5 else ''}")


def set_label(plan: dict, names: list[str], label: str, note: str | None = None) -> None:
    """Labels changed by hand (by: hand); a song needs a label first (it is in the pool)."""
    if label not in SETS:
        raise ValueError(f"{label!r} is no label; first comes one of {', '.join(SETS)}, then the songs")

    def change(doc):
        names[:] = [resolve(doc, n) for n in names]
        for n in names:
            x = doc["songs"][n]
            x.update(split=label, by="hand", since=_today())
            if note is not None:
                if note:
                    x["note"] = note
                else:
                    x.pop("note", None)
    _edit(plan, change)


def burn(plan: dict, names: list[str], why: str) -> None:
    if names:
        _edit(plan, lambda doc: [doc["burned"].setdefault(n, {"since": _today(), "why": why}) for n in names])


def unburn(plan: dict, names: list[str] | None = None) -> int:
    """Unburn these songs (None: all); how many were burned."""
    out = {}

    def change(doc):
        gone = list(doc["burned"]) if names is None else [n for n in names if n in doc["burned"]]
        for n in gone:
            del doc["burned"][n]
        out["n"] = len(gone)
    _edit(plan, change)
    return out["n"]


def table(plan: dict) -> dict:
    """The pool for the workbench: every labelled song (in the pool or not), counts, voice conflicts."""
    from evaluation.songs import voices
    cat, doc = current(plan)
    found = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    labels, fractions = doc["songs"], plan["songs"]["split"]
    by_voice: dict[str, set] = {}
    for n, x in labels.items():
        if x["split"] in fractions and n in found:
            for v in voices(n):
                by_voice.setdefault(v, set()).add(n)
    rows = []
    for n in sorted(labels):
        x, s = labels[n], found.get(n)
        others = sorted({labels[m]["split"] for v in voices(n) for m in by_voice.get(v, ()) if m != n} - {x["split"]}) \
            if x["split"] in fractions else []
        rows.append({"name": n, "split": x["split"], "by": x.get("by", "auto"), "since": str(x.get("since", "")),
                     "edition": s.edition if s else x.get("edition", ""), "note": x.get("note", ""), "language": s.language if s else "",
                     "present": s is not None, "burned": n in doc["burned"], "voice_in": others})
    counts = {k: sum(1 for r in rows if r["split"] == k and r["present"]) for k in SETS}
    return {"pool": cat.pool, "catalog": plan["songs"]["catalog"], "labels": path_of(plan), "songs": rows,
            "counts": counts, "fractions": fractions, "protected": plan["songs"].get("protected") or [],
            "burned": len(doc["burned"]), "missing_audio": list(cat.missing),
            "unfit": [list(x) for x in getattr(cat, "problems", ())]}


def set_pool(plan: dict, folder: str) -> str:
    """Point the catalog at another pool folder (written to the catalog, created if missing)."""
    from evaluation.songs import _song_folders
    folder = os.path.abspath(os.path.expanduser(folder.strip()))
    if not os.path.isdir(folder):
        raise ValueError(f"{folder} is not a folder")
    if next(_song_folders(folder), None) is None:
        raise ValueError(f"no UltraStar songs (a folder with a .txt chart) below {folder}")
    path = plan["songs"]["catalog"]
    from ruamel.yaml import YAML
    ry = YAML()
    ry.preserve_quotes = True
    ry.width = 4096
    ry.indent(mapping=2, sequence=2, offset=0)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            doc = ry.load(f)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        doc = ry.load("# Song catalog (see data/catalog.example.yaml); written by the workbench.\npool: x\nexclude: {}\nhard: {}\n")
    doc["pool"] = folder
    with open(path, "w", encoding="utf-8") as f:
        ry.dump(doc, f)
    return folder
