"""Training the pitch context model (`us train pitch-context`; modules.Pitcher.pitch_context).

From train songs only (never holdout or test): each needs a measured run whose pitch track is stored
(`us exp ... --steps` keeps the pitch step's view). As in MrDix's training tool (tools/train_pitch_context.py,
MIT): every pitched note of the hand-made chart becomes a note with the pitch its sung frames give it
(the 60th percentile of the confident frames); for each shift of -2..+2 semitones the target is the share
of the note's time within one semitone of the charted pitch, and the share exactly on it. The chart is
first laid onto the vocal at its best offset (evaluation.metrics.steps.reference_fit); a chart that fits
worse than min_ref_fit teaches nothing and is left out.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass

import numpy as np

from modules.Pitcher import pitch_context as pc

log = logging.getLogger("ultrasinger.pitch_context_train")
DEFAULT_MODEL = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "models", "pitch_context.npz")
FRAME_MS = 10.0


@dataclass
class SongRows:
    song: str
    features: np.ndarray
    weights: np.ndarray
    within_one: np.ndarray
    exact: np.ndarray


def fold(semitones):
    return (np.asarray(semitones, dtype=float) + 6.0) % 12.0 - 6.0


def shift_targets(starts_ms, ends_ms, pitches, grid: np.ndarray):
    """Per note and shift: share of its time within one semitone of the chart, share exactly on it; and
    whether the chart has a note under it."""
    n = len(pitches)
    within_one, exact = np.zeros((n, len(pc.SHIFTS))), np.zeros((n, len(pc.SHIFTS)))
    charted = np.zeros(n, dtype=bool)
    for i in range(n):
        a, b = max(int(starts_ms[i] // FRAME_MS), 0), min(int(ends_ms[i] // FRAME_MS), len(grid))
        if b <= a:
            continue
        under = grid[a:b]
        there = ~np.isnan(under)
        charted[i] = bool(there.any())
        for k, shift in enumerate(pc.SHIFTS):
            away = np.abs(fold(pitches[i] + shift - under[there]))
            within_one[i, k] = float(np.sum(away <= 1)) / (b - a)
            exact[i, k] = float(np.sum(away == 0)) / (b - a)
    return within_one, exact, charted


def song_rows(name: str, gt, pitch_view: dict, min_ref_fit: float, min_notes: int = 20) -> SongRows | None:
    """The training rows of one song (None: unreliable chart or too few usable notes)."""
    from evaluation.metrics.steps import ULTRASTAR_C4_MIDI, reference_fit
    t = np.asarray(pitch_view["t"], float)
    m = np.array([np.nan if x is None else x for x in pitch_view["m"]], float)
    voiced = ~np.isnan(m)
    if voiced.sum() < 100:
        return None
    fit, offset = reference_fit(gt, t, m, voiced)
    if not fit == fit or fit < min_ref_fit:
        log.info(f"{name}: left out, the chart fits its vocal at {fit:.2f} (below {min_ref_fit})")
        return None
    track = pc.PitchTrack(t, np.where(voiced, 440.0 * 2 ** ((np.nan_to_num(m) - 69) / 12), 0.0), voiced.astype(float))
    notes = sorted((n for n in gt.notes if n.pitched), key=lambda n: n.start)
    starts = np.array([n.start * 1000 + offset for n in notes])
    ends = np.array([n.end * 1000 + offset for n in notes])
    chart = np.array([n.pitch + ULTRASTAR_C4_MIDI for n in notes])
    sung = [pc.track_pitch(track.frames(a, b)) for a, b in zip(starts, ends)]
    kept = np.array([s is not None for s in sung])
    if kept.sum() < min_notes:
        return None
    s0, e0 = starts[kept], ends[kept]
    pitches = np.array([s for s in sung if s is not None])
    features, _ = pc.note_features(s0, e0, pitches, track)
    grid = np.full(int((ends.max() + 1000) // FRAME_MS) + 1, np.nan)
    for a, b, p in zip(starts, ends, chart):
        grid[max(int(a // FRAME_MS), 0): max(int(b // FRAME_MS), 0)] = p
    within_one, exact, charted = shift_targets(s0, e0, pitches, grid)
    return SongRows(name, features[charted], (e0 - s0)[charted], within_one[charted], exact[charted])


def collect(plan: dict, min_ref_fit: float = 0.5) -> list[SongRows]:
    """Rows of every train song with a stored pitch track (its newest measured run)."""
    from evaluation import usdx
    from evaluation.songs import songs as select
    from evaluation.steps_report import _table
    from evaluation.store import read_views, views_path
    root = plan["evaluation"]["results"]
    train = {s.name: s for s in select(plan, {"split": "train"})}
    charts = _table(root, "charts", ["song", "gt_sha", "key", "created"])
    out = []
    if not len(charts):
        return out
    for name, group in charts.sort_values("created", ascending=False).groupby("song", sort=False):
        s = train.get(name)
        if s is None:
            continue
        for sha, key in zip(group.gt_sha, group.key):
            if sha != s.gt_sha() or not os.path.isfile(views_path(root, name, sha, key)):
                continue
            view = next((v for v in read_views(root, name, sha, key) or [] if v["artifact"] == "pitch"), None)
            if view is None:
                continue
            rows = song_rows(name, usdx.read(s.txt), view["data"], min_ref_fit)
            if rows is not None and len(rows.weights):
                out.append(rows)
            break
    return out


def stacked(rows: list[SongRows]) -> SongRows:
    return SongRows("", np.vstack([r.features for r in rows]), np.concatenate([r.weights for r in rows]),
                    np.vstack([r.within_one for r in rows]), np.vstack([r.exact for r in rows]))


def export_trees(regressors: list, check: np.ndarray) -> pc.PitchContextModel:
    """scikit-learn's trees as plain arrays; the export must predict what scikit-learn predicts."""
    parts = {k: [] for k in ("feature", "threshold", "left", "right", "missing_left", "value")}
    roots, outputs, baseline, total = [], [], [], 0
    for output, reg in enumerate(regressors):
        baseline.append(float(np.ravel(reg._baseline_prediction)[0]))
        for iteration in reg._predictors:
            for predictor in iteration:
                nodes = predictor.nodes
                leaf = nodes["is_leaf"].astype(bool)
                if nodes["is_categorical"][~leaf].any():
                    raise ValueError("categorical splits are not supported")
                parts["feature"].append(np.where(leaf, -1, nodes["feature_idx"].astype(np.int64)))
                parts["threshold"].append(np.where(leaf, 0.0, nodes["num_threshold"]))
                parts["left"].append(np.where(leaf, 0, nodes["left"].astype(np.int64) + total))
                parts["right"].append(np.where(leaf, 0, nodes["right"].astype(np.int64) + total))
                parts["missing_left"].append(nodes["missing_go_to_left"].astype(bool) & ~leaf)
                parts["value"].append(np.where(leaf, nodes["value"], 0.0))
                roots.append(total)
                outputs.append(output)
                total += len(nodes)
    model = pc.PitchContextModel(**{k: np.concatenate(v) for k, v in parts.items()}, tree_root=np.array(roots),
                                 tree_output=np.array(outputs), baseline=np.array(baseline))
    sample = check[:2000]
    if not np.allclose(np.hstack(model.predict(sample)), np.column_stack([r.predict(sample) for r in regressors]),
                       rtol=0, atol=1e-8):
        raise RuntimeError("the exported trees do not predict what scikit-learn predicts (unsupported scikit-learn)")
    return model


def fit(rows: SongRows, trees: int, seed: int) -> pc.PitchContextModel:
    from sklearn.ensemble import HistGradientBoostingRegressor
    targets = np.hstack([rows.within_one, rows.exact])
    regs = []
    for k in range(pc.N_OUTPUTS):
        reg = HistGradientBoostingRegressor(max_iter=trees, learning_rate=0.08, max_depth=7, l2_regularization=1.0,
                                            random_state=seed)
        reg.fit(rows.features, targets[:, k], sample_weight=rows.weights)
        regs.append(reg)
    return export_trees(regs, rows.features)


def evaluate(model: pc.PitchContextModel, rows: SongRows) -> dict:
    """Per strength: note time exactly on the chart / within one semitone after the shifts, notes moved."""
    pred = model.predict(rows.features)
    idx = np.arange(len(rows.weights))
    out = {}
    for strength in ("off", *pc.STRENGTHS):
        shifts = np.zeros(len(idx), dtype=int) if strength == "off" else pc.choose_shifts(*pred, strength)
        col = shifts + pc.SHIFTS.index(0)
        out[strength] = {"exact": float(np.average(rows.exact[idx, col], weights=rows.weights)),
                         "within_one": float(np.average(rows.within_one[idx, col], weights=rows.weights)),
                         "moved": float(np.mean(shifts != 0))}
    return out


def train(plan: dict, out: str = DEFAULT_MODEL, trees: int = 300, seed: int = 0, min_songs: int = 30,
          validation: float = 0.2, min_ref_fit: float = 0.5, exclude=None) -> dict:
    """Collect, check on a seeded fifth of the songs (fit on the rest), then fit on all and save.
    exclude: song names left out (cross-fitting: one fold)."""
    rows = [r for r in collect(plan, min_ref_fit) if r.song not in (exclude or ())]
    if len(rows) < min_songs:
        raise SystemExit(f"pitch context: {len(rows)} train songs with a stored pitch track and a fitting chart, "
                         f"{min_songs} needed: measure more train songs with --steps (e.g. us exp word_placement --steps)")
    order = sorted(r.song for r in rows)
    random.Random(seed).shuffle(order)
    held = set(order[: max(1, int(len(order) * validation))])
    a, b = [r for r in rows if r.song not in held], [r for r in rows if r.song in held]
    check = evaluate(fit(stacked(a), trees, seed), stacked(b))
    model = fit(stacked(rows), trees, seed)
    model.info = {"songs": len(rows), "notes": int(sum(len(r.weights) for r in rows)), "trees": trees, "seed": seed,
                  "validation": check}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    model.save(out)
    return {"model": out, "songs": len(rows), "validation_songs": len(b), "validation": check}
