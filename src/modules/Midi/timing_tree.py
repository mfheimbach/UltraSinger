"""Note timing corrections from a small learned tree ensemble (`notes.timing_tree`, trained by `us train timing`).

Each note of ours gets a predicted start and end correction (chart minus ours, seconds) from what the
pipeline knows without the chart: its length, the gaps to its neighbours, the pitch steps to them, how much
of it and of the time around its edges the pitch track hears as sung, how the pitch moves at its end, and
how dense the notes around it are. The same features at training (from stored step views) and at run time.

The model is gradient-boosted regression trees (scikit-learn's HistGradientBoostingRegressor) exported to
plain arrays: running it needs numpy only, and the file is an .npz without pickles.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

FEATURES = ("length", "gap_prev", "gap_next", "step_prev", "step_next", "voiced_in", "voiced_head", "voiced_tail",
            "voiced_before", "voiced_after", "slope_end", "pitch_spread", "density")
# where a note's edges sit in the song's beat grid (NaN without beats): each edge's place inside its beat (0..1),
# its signed distance (s) to the nearest beat and to the nearest half beat; the lengths of the start's beat and of
# up to GRAM beats before and after it (shares of the song's median beat: the beat n-gram), the note's length in
# beats, and how steady the beats around it are (spread of the 8 beat lengths around the start). Training can
# leave any of them out (us train timing --beats-features); a model never splits on a column left empty.
GRAM = 4
BEAT_EDGES = ("start_phase", "start_to_beat", "start_to_half", "end_phase", "end_to_beat", "end_to_half")
BEAT_GRAM = tuple(f"beat_{k:+d}" if k else "beat_0" for k in range(-GRAM, GRAM + 1))
BEAT_FEATURES = BEAT_EDGES + BEAT_GRAM + ("length_beats", "grid_spread")
ALL_FEATURES = FEATURES + BEAT_FEATURES
OUTPUTS = ("start", "end")
EDGE_S = 0.1          # the window at a note's edges for the voicing features (s)
DENSITY_S = 2.0       # notes per second within this distance
MODEL_KIND = "ultrasinger-timing-tree"


def _share(t: np.ndarray, voiced: np.ndarray, a: float, b: float) -> float:
    if b <= a:
        return np.nan
    i, j = np.searchsorted(t, a), np.searchsorted(t, b)
    return float(voiced[i:j].mean()) if j > i else np.nan


def _edge(e: float, b: np.ndarray, ioi: np.ndarray) -> tuple[float, float, float, int]:
    """(phase in its beat, signed distance to the nearest beat, to the nearest half beat, beat index)."""
    k = int(np.clip(np.searchsorted(b, e, side="right") - 1, 0, len(b) - 2))
    d = ioi[k]
    phase = (e - b[k]) / d
    to_beat = e - (b[k] if phase < 0.5 else b[k + 1])
    to_half = e - (b[k] + d * np.round(phase * 2) / 2)
    return float(phase), float(to_beat), float(to_half), k


def beat_features(starts, ends, beats) -> np.ndarray:
    """notes x BEAT_FEATURES; all NaN with fewer than 4 beats."""
    n = len(starts)
    x = np.full((n, len(BEAT_FEATURES)), np.nan)
    b = np.asarray(beats if beats is not None else [], float)
    if n == 0 or len(b) < 4:
        return x
    ioi = np.diff(b)
    med = float(np.median(ioi))
    g0 = len(BEAT_EDGES)
    for i in range(n):
        p0, tb0, th0, k = _edge(starts[i], b, ioi)
        p1, tb1, th1, _ = _edge(ends[i], b, ioi)
        x[i, :g0] = (p0, tb0, th0, p1, tb1, th1)
        for j, d in enumerate(range(-GRAM, GRAM + 1)):
            if 0 <= k + d < len(ioi):
                x[i, g0 + j] = ioi[k + d] / med
        x[i, -2] = (ends[i] - starts[i]) / med
        w = ioi[max(0, k - 4):k + 4]
        x[i, -1] = float(np.std(w) / np.mean(w)) if len(w) >= 2 else np.nan
    return x


def features(starts, ends, midi, t, m, beats=None) -> np.ndarray:
    """notes x ALL_FEATURES (float64, NaN where nothing is measurable). starts/ends in s, midi per note
    (NaN unpitched); t (s) and m (fractional MIDI, NaN unvoiced) the pitch track; beats (s) the song's beat
    times (None: the beat columns stay NaN)."""
    starts, ends, midi = (np.asarray(x, float) for x in (starts, ends, midi))
    t, m = np.asarray(t, float), np.asarray(m, float)
    voiced = ~np.isnan(m)
    n = len(starts)
    x = np.full((n, len(ALL_FEATURES)), np.nan)
    if n == 0:
        return x
    x[:, len(FEATURES):] = beat_features(starts, ends, beats)
    centres = (starts + ends) / 2
    for i in range(n):
        a, b = starts[i], ends[i]
        prv = ends[i - 1] if i > 0 else np.nan
        nxt = starts[i + 1] if i + 1 < n else np.nan
        x[i, 0] = b - a
        x[i, 1] = a - prv
        x[i, 2] = nxt - b
        x[i, 3] = midi[i] - midi[i - 1] if i > 0 else np.nan
        x[i, 4] = midi[i + 1] - midi[i] if i + 1 < n else np.nan
        x[i, 5] = _share(t, voiced, a, b)
        x[i, 6] = _share(t, voiced, a, min(b, a + EDGE_S))
        x[i, 7] = _share(t, voiced, max(a, b - EDGE_S), b)
        x[i, 8] = _share(t, voiced, max(a - EDGE_S, prv if prv == prv else -np.inf), a)
        x[i, 9] = _share(t, voiced, b, min(b + EDGE_S, nxt if nxt == nxt else np.inf))
        k0, k1 = np.searchsorted(t, a), np.searchsorted(t, b)
        seg = m[k0:k1]
        seg = seg[~np.isnan(seg)]
        if seg.size >= 4:
            q = max(1, seg.size // 4)
            x[i, 10] = float(np.median(seg[-q:]) - np.median(seg))
            x[i, 11] = float(np.std(seg))
        x[i, 12] = float(np.sum(np.abs(centres - centres[i]) <= DENSITY_S)) / (2 * DENSITY_S)
    return x


@dataclass
class TimingModel:
    """Regression trees as arrays (as the pitch context model): a node with feature -1 is a leaf adding its
    value to its tree's output; any other node sends a row left when its feature is at most the threshold
    (missing: where missing_left says); a child always comes after its parent."""
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    missing_left: np.ndarray
    value: np.ndarray
    tree_root: np.ndarray
    tree_output: np.ndarray
    baseline: np.ndarray
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.feature = np.asarray(self.feature, np.int32)
        self.threshold = np.asarray(self.threshold, np.float64)
        self.left = np.asarray(self.left, np.int32)
        self.right = np.asarray(self.right, np.int32)
        self.missing_left = np.asarray(self.missing_left, bool)
        self.value = np.asarray(self.value, np.float64)
        self.tree_root = np.asarray(self.tree_root, np.int32)
        self.tree_output = np.asarray(self.tree_output, np.int32)
        self.baseline = np.asarray(self.baseline, np.float64)
        nodes = len(self.feature)
        inner = self.feature >= 0
        idx = np.arange(nodes)
        if (self.baseline.shape != (len(OUTPUTS),) or self.feature.max(initial=-1) >= len(ALL_FEATURES)
                or (self.left[inner] <= idx[inner]).any() or (self.right[inner] <= idx[inner]).any()
                or (self.left[inner] >= nodes).any() or (self.right[inner] >= nodes).any()
                or self.tree_root.min(initial=0) < 0 or self.tree_root.max(initial=0) >= nodes
                or self.tree_output.min(initial=0) < 0 or self.tree_output.max(initial=0) >= len(OUTPUTS)):
            raise ValueError("not a timing model: its arrays are no trees")
        depth = np.zeros(nodes, int)
        for p in np.flatnonzero(inner):
            depth[self.left[p]] = max(depth[self.left[p]], depth[p] + 1)
            depth[self.right[p]] = max(depth[self.right[p]], depth[p] + 1)
        self._depth = int(depth.max(initial=0))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """rows x OUTPUTS (seconds: chart minus ours)."""
        x = np.asarray(x, np.float64)
        if x.ndim != 2 or x.shape[1] != len(ALL_FEATURES):
            raise ValueError(f"timing features need {len(ALL_FEATURES)} columns")
        out = np.tile(self.baseline, (len(x), 1))
        rows = np.arange(len(x))[:, None]
        node = np.broadcast_to(self.tree_root, (len(x), len(self.tree_root))).copy()
        for _ in range(self._depth):
            asked = self.feature[node]
            inner = asked >= 0
            if not inner.any():
                break
            v = x[rows, np.maximum(asked, 0)]
            go_left = np.where(np.isnan(v), self.missing_left[node], v <= self.threshold[node])
            node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)
        leaves = self.value[node]
        for k in range(len(OUTPUTS)):
            out[:, k] += leaves[:, self.tree_output == k].sum(axis=1)
        return out

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".part")
        import json
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, kind=np.array(MODEL_KIND), features=np.array(ALL_FEATURES),
                                info=np.array(json.dumps(self.info)),
                                **{k: getattr(self, k) for k in ("feature", "threshold", "left", "right",
                                                                 "missing_left", "value", "tree_root",
                                                                 "tree_output", "baseline")})
        os.replace(tmp, path)


def load(path: str) -> TimingModel:
    import json
    with np.load(path, allow_pickle=False) as z:
        names = tuple(str(s) for s in z["features"])          # models from before the beat columns read the same
        if str(z["kind"]) != MODEL_KIND or names not in (FEATURES, ALL_FEATURES):
            raise ValueError(f"{path}: not a timing model of this version (features differ): train it again")
        return TimingModel(**{k: z[k] for k in ("feature", "threshold", "left", "right", "missing_left", "value",
                                                "tree_root", "tree_output", "baseline")},
                           info=json.loads(str(z["info"])))


def from_sklearn(regressors: list, check: np.ndarray) -> TimingModel:
    """scikit-learn's HistGradientBoostingRegressors (one per output) as arrays; checked against them."""
    parts = {k: [] for k in ("feature", "threshold", "left", "right", "missing_left", "value")}
    roots, outputs, base, total = [], [], [], 0
    for k, reg in enumerate(regressors):
        base.append(float(np.ravel(reg._baseline_prediction)[0]))
        for it in reg._predictors:
            for pr in it:
                nd = pr.nodes
                leaf = nd["is_leaf"].astype(bool)
                parts["feature"].append(np.where(leaf, -1, nd["feature_idx"].astype(np.int64)))
                parts["threshold"].append(np.where(leaf, 0.0, nd["num_threshold"]))
                parts["left"].append(np.where(leaf, 0, nd["left"].astype(np.int64) + total))
                parts["right"].append(np.where(leaf, 0, nd["right"].astype(np.int64) + total))
                parts["missing_left"].append(nd["missing_go_to_left"].astype(bool) & ~leaf)
                parts["value"].append(np.where(leaf, nd["value"], 0.0))
                roots.append(total)
                outputs.append(k)
                total += len(nd)
    model = TimingModel(**{k: np.concatenate(v) for k, v in parts.items()}, tree_root=np.array(roots),
                        tree_output=np.array(outputs), baseline=np.array(base))
    s = check[:2000]
    if not np.allclose(model.predict(s), np.column_stack([r.predict(s) for r in regressors]), atol=1e-8):
        raise RuntimeError("the exported trees do not predict what scikit-learn predicts")
    return model


def apply(notes, pred: np.ndarray, shrink: float, max_shift: float, min_len: float, starts: bool, ends: bool,
          min_gap: float = 0.0, end_shrink: float | None = None) -> tuple[int, int]:
    """Moves each note's edges by shrink x its predicted correction (ends: end_shrink, default shrink; at most
    max_shift); a note keeps min_len,
    never overlaps its neighbours (a gap of at least min_gap where they did not touch). Returns (starts, ends)
    moved."""
    n = len(notes)
    if n == 0:
        return 0, 0
    ds = np.clip(shrink * pred[:, 0], -max_shift, max_shift) if starts else np.zeros(n)
    de = np.clip((shrink if end_shrink is None else end_shrink) * pred[:, 1], -max_shift, max_shift) if ends else np.zeros(n)
    old = [(x.start, x.end) for x in notes]
    touched = [i > 0 and old[i][0] - old[i - 1][1] < 1e-6 for i in range(n)]
    for i, x in enumerate(notes):
        a, b = old[i][0] + ds[i], old[i][1] + de[i]
        lo = notes[i - 1].end if i > 0 else 0.0     # the first note starts at 0 at the earliest
        hi = old[i + 1][0] + ds[i + 1] if i + 1 < n else np.inf
        a = max(a, lo if touched[i] or i == 0 else lo + min_gap)
        b = min(b, hi)
        x.start, x.end = float(a), float(b)
        j = i                           # a note too short keeps its old edges; the note before it, cut against
        while j >= 0 and notes[j].end - notes[j].start < min_len:   # its predicted start, is cut again
            notes[j].start, notes[j].end = map(float, old[j])
            if j == 0:
                break
            prev = notes[j - 1]
            prev.end = min(prev.end, notes[j].start - (0.0 if touched[j] else min_gap))
            if prev.end - prev.start >= min_len:
                break
            j -= 1
    ms = sum(abs(x.start - o[0]) > 1e-9 for x, o in zip(notes, old))
    me = sum(abs(x.end - o[1]) > 1e-9 for x, o in zip(notes, old))
    return int(ms), int(me)
