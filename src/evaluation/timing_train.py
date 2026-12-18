"""Training the note timing tree (`us train timing --tap STEP`; modules.Midi.timing_tree).

From train songs only: each needs a measured run with step views (`us exp ... --steps`), which keep our notes
after every step that writes notes and the pitch track. `tap` names the step whose notes the tree learns to
correct: the step right before where `notes.timing_tree` runs (e.g. notes.game_pitch: right after GAME). Our
notes are paired with the chart's (each with the one it overlaps most, both ways, in the played part); the
targets are the chart's start and end minus ours. A chart that fits its vocal worse than min_ref_fit teaches
nothing (bad timing, another version).
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass

import numpy as np

from modules.Midi import timing_tree as tt

log = logging.getLogger("ultrasinger.timing_train")
DEFAULT_MODEL = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "models", "timing_tree.npz")
MAX_TARGET_S = 0.5          # corrections beyond this are pairing errors, not timing


@dataclass
class SongRows:
    song: str
    x: np.ndarray
    y: np.ndarray


def pairs(ours: list, ref: list) -> list[tuple[int, int]]:
    """(our index, chart index): mutual most-overlapping notes."""
    def best(a, cands):
        top, ov = None, 0.0
        for j, c in cands:
            o = min(a[1], c[1]) - max(a[0], c[0])
            if o > ov:
                top, ov = j, o
        return top
    out = []
    rs = sorted(range(len(ref)), key=lambda j: ref[j][0])
    for i, o in enumerate(ours):
        near = [(j, ref[j]) for j in rs if ref[j][1] > o[0] - 1 and ref[j][0] < o[1] + 1]
        j = best(o, near)
        if j is None:
            continue
        back = [(k, ours[k]) for k in range(max(0, i - 8), min(len(ours), i + 9))]
        if best(ref[j], back) == i:
            out.append((i, j))
    return out


def clean_pairs(ours: list, ref: list, pr: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The pairs whose two notes overlap no other note of the other side (no split or merged notes)."""
    def hits(a, others):
        return sum(min(a[1], o[1]) - max(a[0], o[0]) > 0 for o in others)
    return [(i, j) for i, j in pr if hits(ours[i], ref) == 1 and hits(ref[j], ours) == 1]


def song_beats(plan: dict, name: str, audio: str) -> list[float]:
    """The song's beat times as the beats step finds them (same audio, same tracker settings from config.yaml),
    kept under results/cache/beats so a second training reads them back."""
    import json

    from evaluation.songs import slug
    from modules.Audio.bpm import get_beats_from_file
    p = {k: v["value"] for k, v in plan["config"]["stages"]["beats"]["params"].items()}
    audio = os.path.abspath(audio)
    st = os.stat(audio)
    key = {"size": st.st_size, "mtime": int(st.st_mtime), **p}
    path = os.path.join(plan["evaluation"]["results"], "cache", "beats", slug(name) + ".json")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("key") == key:
            return doc["times"]
    except (OSError, ValueError):
        pass
    times = get_beats_from_file(audio, p["start_bpm"], p["tightness"])["times"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"key": key, "times": times}, f)
    return times


def _cached_audio_cues(plan: dict, name: str, audio: str, kind: str) -> dict:
    """tt.audio_cues of a file, kept under results/cache/cues (keyed by the file's size and time)."""
    import json

    from evaluation.songs import slug
    st = os.stat(audio)
    key = {"size": st.st_size, "mtime": int(st.st_mtime)}
    path = os.path.join(plan["evaluation"]["results"], "cache", "cues", f"{slug(name)}.{kind}.json")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("key") == key:
            return doc["cues"]
    except (OSError, ValueError):
        pass
    cues = tt.audio_cues(audio)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"key": key, "cues": {k: [round(float(v), 5) for v in vs] for k, vs in cues.items()}}, f)
    return cues


def vocal_stem(plan: dict, name: str) -> str | None:
    """The separated vocals the separate step left in the work cache (the configured model and seed)."""
    import glob

    from evaluation.songs import slug
    p = {k: v.get("value") for k, v in plan["config"]["stages"]["separate"]["params"].items()}
    engine = os.path.splitext(p["separator_model"])[0] if p.get("separator_model") else p["model"]
    hits = sorted(glob.glob(os.path.join(plan["evaluation"]["work"], "cache", slug(name),
                                         f"separation_*_{engine}_seed{p['seed']}", "vocals.wav")))
    return hits[-1] if hits else None


def song_cues(plan: dict, name: str, audio: str, views: list[dict], tap_view: dict) -> dict:
    """Every cue source of a song for training: beats and mix onsets from its audio, vocal onsets and
    loudness from its separated vocals (when the work cache has them), and our syllables of the newest step
    before the tap."""
    cues = {"beats": song_beats(plan, name, audio), "mix": _cached_audio_cues(plan, name, audio, "mix")}
    stem = vocal_stem(plan, name)
    if stem:
        cues["vocal"] = _cached_audio_cues(plan, name, stem, "vocal")
    syl = [v for v in views if v["artifact"] == "syllables" and v["position"] < tap_view["position"]]
    if syl:
        cues["syllables"] = [(r[0], r[1], r[3]) for r in syl[-1]["data"] if r[0] is not None and r[1] is not None]
    return cues


def song_rows(name: str, gt, notes_view: list, pitch_view: dict, min_ref_fit: float,
              clean: bool = False, cues: dict | None = None) -> SongRows | None:
    from evaluation import usdx
    from evaluation.metrics.steps import ULTRASTAR_C4_MIDI, reference_fit
    t = np.asarray(pitch_view["t"], float)
    m = np.array([np.nan if v is None else v for v in pitch_view["m"]], float)
    voiced = ~np.isnan(m)
    if voiced.sum() < 100:
        return None
    fit, _ = reference_fit(gt, t, m, voiced)
    if not fit == fit or fit < min_ref_fit:
        log.info(f"{name}: left out, the chart fits its vocal at {fit:.2f} (below {min_ref_fit})")
        return None
    w = usdx.played_window(gt)
    if w is not None:
        gt = usdx.crop(gt, w)
    ref = [(n.start, n.end) for n in gt.notes if n.kind != "freestyle"]
    ours = sorted((r for r in notes_view if (r[5] or ":") != "F" and r[1] > r[0]), key=lambda r: r[0])
    if w is not None:
        ours = [r for r in ours if r[1] > w[0] and r[0] < w[1]]
    if len(ours) < 20 or len(ref) < 20:
        return None
    s = np.array([r[0] for r in ours]); e = np.array([r[1] for r in ours])
    p = np.array([r[2] + ULTRASTAR_C4_MIDI for r in ours], float)
    x = tt.features(s, e, p, t, m, cues=cues)
    pr = pairs([(a, b) for a, b in zip(s, e)], ref)
    if clean:
        pr = clean_pairs(list(zip(s, e)), ref, pr)
    if not pr:
        return None
    i, j = np.array([a for a, _ in pr]), np.array([b for _, b in pr])
    y = np.column_stack([np.array([ref[k][0] for k in j]) - s[i], np.array([ref[k][1] for k in j]) - e[i]])
    keep = (np.abs(y) <= MAX_TARGET_S).all(axis=1)
    return SongRows(name, x[i][keep], y[keep])


def collect(plan: dict, tap: str, min_ref_fit: float = 0.5, clean: bool = False,
            cues: bool = False) -> list[SongRows]:
    """Rows of every current train song with stored views of `tap`'s notes (its newest such run without a timing
    tree before the tap: the tree learns from notes no tree has moved). clean: only pairs without split or merged
    notes. cues: with the cue columns (beats, onsets, our syllables: computed once and kept)."""
    from evaluation import usdx
    from evaluation.songs import songs as select
    from evaluation.steps_report import _table
    from evaluation.store import read_views, views_path
    root = plan["evaluation"]["results"]
    train = {s.name: s for s in select(plan, {"split": "train"})}
    charts = _table(root, "charts", ["song", "gt_sha", "key", "created"])
    out, missing = [], 0
    for name, group in charts.sort_values("created", ascending=False).groupby("song", sort=False):
        s = train.get(name)
        if s is None:
            continue
        found = False
        for sha, key in zip(group.gt_sha, group.key):
            if sha != s.gt_sha() or not os.path.isfile(views_path(root, name, sha, key)):
                continue
            views = read_views(root, name, sha, key) or []
            notes = next((v for v in views if v["step"] == tap and v["artifact"] == "notes"), None)
            pitch = next((v for v in views if v["artifact"] == "pitch"), None)
            if notes is None or pitch is None or moved_by_tree(views, notes):
                continue
            gt = usdx.read(s.txt)
            rows = song_rows(name, gt, notes["data"], pitch["data"], min_ref_fit, clean,
                             song_cues(plan, name, gt.audio_path(), views, notes) if cues else None)
            if rows is not None and len(rows.y):
                out.append(rows)
            found = True
            break
        missing += not found
    if missing:
        log.info(f"timing: {missing} train songs have no stored views of {tap!r} (measure them with --steps)")
    return out


def moved_by_tree(views: list[dict], tap_view: dict) -> bool:
    """A timing tree ran before the tap in this run."""
    return any(v["step"].startswith("notes.timing_tree") and v["position"] < tap_view["position"] for v in views)


def _fit(rows: list[SongRows], depth: int, leaf: int, trees: int, seed: int) -> tt.TimingModel:
    from sklearn.ensemble import HistGradientBoostingRegressor
    x = np.vstack([r.x for r in rows]); y = np.vstack([r.y for r in rows])
    regs = []
    for k in range(len(tt.OUTPUTS)):
        reg = HistGradientBoostingRegressor(max_iter=trees, learning_rate=0.05, max_depth=depth,
                                            min_samples_leaf=leaf, l2_regularization=1.0, loss="absolute_error",
                                            random_state=seed)
        reg.fit(x, y[:, k])
        regs.append(reg)
    return tt.from_sklearn(regs, x)


def evaluate(model: tt.TimingModel, rows: list[SongRows]) -> dict:
    """Median absolute start/end error (ms) of the held-out notes before and after the full correction."""
    x = np.vstack([r.x for r in rows]); y = np.vstack([r.y for r in rows])
    pred = model.predict(x)
    out = {}
    for k, name in enumerate(tt.OUTPUTS):
        out[name] = {"before_ms": float(np.median(np.abs(y[:, k])) * 1000),
                     "after_ms": float(np.median(np.abs(y[:, k] - pred[:, k])) * 1000),
                     "bias_before_ms": float(np.median(y[:, k]) * 1000),
                     "bias_after_ms": float(np.median(y[:, k] - pred[:, k]) * 1000)}
    return out


def train(plan: dict, tap: str, out: str = DEFAULT_MODEL, depth: int = 4, leaf: int = 200, trees: int = 200,
          seed: int = 0, min_songs: int = 30, validation: float = 0.2, min_ref_fit: float = 0.5, exclude=None,
          only=None, clean: bool = False, cues: bool = False, cue_set: str = "all") -> dict:
    """Collect, check on a seeded fifth of the songs (fit on the rest), then fit on all and save.
    exclude: songs left out (cross-fitting: one fold); only: the songs that may teach."""
    rows = [r for r in collect(plan, tap, min_ref_fit, clean, cues) if r.song not in (exclude or ())
            and (only is None or r.song in only)]
    if len(rows) < min_songs:
        raise SystemExit(f"timing: {len(rows)} train songs with stored views of {tap!r}, {min_songs} needed")
    sets = cue_sets()
    if cues:
        if cue_set not in sets:
            raise SystemExit(f"timing: no cue set {cue_set!r} (sets: {', '.join(sets)})")
        rows = keep_cues(rows, sets[cue_set])
    order = sorted(r.song for r in rows)
    random.Random(seed).shuffle(order)
    held = set(order[: max(1, int(len(order) * validation))])
    a, b = [r for r in rows if r.song not in held], [r for r in rows if r.song in held]
    check = evaluate(_fit(a, depth, leaf, trees, seed), b)
    model = _fit(rows, depth, leaf, trees, seed)
    model.info = {"tap": tap, "songs": len(rows), "notes": int(sum(len(r.y) for r in rows)), "depth": depth,
                  "leaf": leaf, "trees": trees, "seed": seed, "clean": clean, "cue_set": cue_set if cues else None,
                  "cue_features": list(sets[cue_set]) if cues else [], "validation": check}
    model.save(out)
    return {"model": out, "tap": tap, "songs": len(rows), "notes": model.info["notes"], "validation_songs": len(b),
            "validation": check}


def curve(plan: dict, tap: str, fractions=(0.125, 0.25, 0.5, 0.75, 1.0), repeats: int = 5, depth: int = 4,
          leaf: int = 200, trees: int = 200, validation: float = 0.3, min_ref_fit: float = 0.5, only=None,
          clean: bool = False, cues: bool = False) -> list[dict]:
    """Learning curve: per repeat a seeded share of the songs is kept aside and the tree is fitted on growing
    shares of the rest (each share contains the smaller ones); held-out median |error| of starts and ends.
    Same held-out songs within a repeat, so the steps between shares are paired. Writes no model."""
    rows = [r for r in collect(plan, tap, min_ref_fit, clean, cues) if only is None or r.song in only]
    if len(rows) < 20:
        raise SystemExit(f"timing: {len(rows)} train songs with stored views of {tap!r}, too few for a curve")
    by = {r.song: r for r in rows}
    names = sorted(by)
    res = {f: [] for f in fractions}
    for rep in range(repeats):
        order = names[:]
        random.Random(1000 + rep).shuffle(order)
        k = max(1, int(len(order) * validation))
        held, rest = [by[n] for n in order[:k]], [by[n] for n in order[k:]]
        for f in fractions:
            part = rest[: max(5, int(round(len(rest) * f)))]
            ev = evaluate(_fit(part, depth, leaf, trees, rep), held)
            res[f].append({"songs": len(part), "held": len(held), "notes": int(sum(len(r.y) for r in part)),
                           **{f"{o}_ms": ev[o]["after_ms"] for o in tt.OUTPUTS},
                           **{f"{o}_before_ms": ev[o]["before_ms"] for o in tt.OUTPUTS}})
    out, prev = [], None
    for f in fractions:
        r = res[f]
        row = {"share": f, "songs": int(np.median([x["songs"] for x in r])), "held": r[0]["held"],
               "notes": int(np.median([x["notes"] for x in r])), "repeats": len(r)}
        for o in tt.OUTPUTS:
            v = np.array([x[f"{o}_ms"] for x in r])
            row[f"{o}_ms"] = float(v.mean())
            row[f"{o}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            row[f"{o}_before_ms"] = float(np.mean([x[f"{o}_before_ms"] for x in r]))
            if prev is not None:            # paired step to the next smaller share (same held-out songs)
                d = v - np.array([x[f"{o}_ms"] for x in res[prev]])
                row[f"{o}_step"] = float(d.mean())
                row[f"{o}_step_sd"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        out.append(row)
        prev = f
    return out


def cue_sets() -> dict[str, tuple[str, ...]]:
    """Named choices of cue columns for --screen-cues and --cue-set: none; each group alone; all; all but one
    group (what it adds on top of the rest); the beats' phase alone (the best beat set of 2026-12-18) and with
    the onset groups; the note-level cues only."""
    g = tt.CUE_GROUPS
    out = {"none": ()}
    out.update({name: cols for name, cols in g.items()})
    out["beat_phase"] = ("start_phase", "end_phase")
    out["phase+mix"] = out["beat_phase"] + g["mix_onsets"]
    out["phase+vocal"] = out["beat_phase"] + g["vocal"]
    out["phase+mix+vocal"] = out["beat_phase"] + g["mix_onsets"] + g["vocal"]
    # cues at the note only: no song-wide constants (song stats, bpm), which let the tree tell training songs
    # apart and fit them, worse on new songs (2026-12-18 screen: song +3.3 ms, grid +2.7 ms on starts)
    out["local"] = tuple(f for name in ("beats", "voicing", "pitch_jumps", "syllables", "mix_onsets", "vocal")
                         for f in g[name])
    out["all"] = tt.EXTRA_FEATURES
    for name in g:
        out[f"all-{name}"] = tuple(f for f in tt.EXTRA_FEATURES if f not in set(g[name]))
    return out


def keep_cues(rows: list[SongRows], names) -> list[SongRows]:
    """The rows with every cue column not in names emptied (NaN): the tree cannot use it."""
    drop = [len(tt.FEATURES) + k for k, f in enumerate(tt.EXTRA_FEATURES) if f not in set(names)]
    out = []
    for r in rows:
        x = r.x.copy()
        x[:, drop] = np.nan
        out.append(SongRows(r.song, x, r.y))
    return out


def screen(plan: dict, tap: str, sets: dict | None = None, repeats: int = 5, depth: int = 4, leaf: int = 200,
           trees: int = 200, validation: float = 0.3, min_ref_fit: float = 0.5, only=None,
           clean: bool = False) -> list[dict]:
    """Which cues help: per repeat a seeded share of the songs is kept aside, the tree is fitted on the rest
    once per set of cue columns; held-out median |error| of starts and ends, mean over repeats, and the paired
    difference to the tree without cue columns (same songs). Writes no model."""
    sets = sets or cue_sets()
    rows = [r for r in collect(plan, tap, min_ref_fit, clean, cues=True) if only is None or r.song in only]
    have = {grp: int(sum(np.isfinite(r.x[:, [len(tt.FEATURES) + tt.EXTRA_FEATURES.index(f) for f in cols]]).any()
                         for r in rows)) for grp, cols in tt.CUE_GROUPS.items()}
    log.info("timing screen: songs with each cue group: " + ", ".join(f"{k} {v}" for k, v in have.items()))
    if len(rows) < 20:
        raise SystemExit(f"timing: {len(rows)} train songs with stored views of {tap!r}, too few to screen")
    by = {r.song: r for r in rows}
    names = sorted(by)
    res = {k: [] for k in sets}
    for rep in range(repeats):
        order = names[:]
        random.Random(1000 + rep).shuffle(order)
        k = max(1, int(len(order) * validation))
        held, rest = [by[n] for n in order[:k]], [by[n] for n in order[k:]]
        for label, cols in sets.items():
            ev = evaluate(_fit(keep_cues(rest, cols), depth, leaf, trees, rep), keep_cues(held, cols))
            res[label].append({o: ev[o]["after_ms"] for o in tt.OUTPUTS})
            log.debug(f"timing screen: repeat {rep + 1}/{repeats}, {label}: start {ev['start']['after_ms']:.1f} ms, "
                     f"end {ev['end']['after_ms']:.1f} ms")
    base = res.get("none")
    out = []
    for label, r in res.items():
        row = {"set": label, "columns": len(sets[label]), "repeats": len(r), "songs": len(names)}
        for o in tt.OUTPUTS:
            v = np.array([x[o] for x in r])
            row[f"{o}_ms"], row[f"{o}_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
            if base is not None:
                d = v - np.array([x[o] for x in base])
                row[f"{o}_diff"] = float(d.mean())
                row[f"{o}_diff_sd"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        out.append(row)
    return out
