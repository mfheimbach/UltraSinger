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
# further cue groups (NaN where their source is missing; training can leave any group out, the tree picks):
CUE_GROUPS = {
    "beats": BEAT_FEATURES,
    # finer grid: distance (s) of each edge to the nearest quarter beat, of the start to the nearest third, tempo
    "grid": ("start_to_quarter", "end_to_quarter", "start_to_third", "bpm"),
    # the pitch track: distance of the start to the nearest voicing onset, of the end to the nearest voicing
    # offset, the length of the voiced run around the start
    "voicing": ("start_to_voiced_on", "end_to_voiced_off", "voiced_run"),
    # the pitch track: distance of each edge to the nearest pitch jump (legato note changes), the jump's size
    "pitch_jumps": ("start_to_jump", "end_to_jump", "jump_at_start"),
    # our syllables (the step before the tap): distance of the start to the nearest syllable and word start,
    # of the end to the nearest syllable end; whether that syllable ends its word
    "syllables": ("start_to_syllable", "start_to_word", "end_to_syllable_end", "end_word_end"),
    # onsets of the mix (drums, band): distance of each edge to the nearest, the start's onset strength
    "mix_onsets": ("start_to_mix_onset", "end_to_mix_onset", "mix_onset_strength"),
    # the vocal stem: distance of each edge to the nearest vocal onset, the start's onset strength, loudness
    # rise at the start and fall at the end (log RMS after minus before)
    "vocal": ("start_to_vocal_onset", "end_to_vocal_onset", "vocal_onset_strength", "rms_rise_start",
              "rms_fall_end"),
    # the phrase (notes between gaps of PHRASE_GAP_S): place in it, notes left, its length (s)
    "phrase": ("phrase_index", "phrase_left", "phrase_len"),
    # the whole song: median note length, notes per second, sung share of the time
    "song": ("song_note_len", "song_density", "song_voiced"),
}
EXTRA_FEATURES = tuple(f for g in CUE_GROUPS.values() for f in g)
ALL_FEATURES = FEATURES + EXTRA_FEATURES
NEAR_S = 0.5          # cues further than this from an edge count as none (NaN)
PHRASE_GAP_S = 0.3    # a gap this long starts a new phrase
JUMP_SEMITONES = 0.8  # a pitch change this large within JUMP_S is a jump
JUMP_S = 0.03
RMS_S = 0.05          # the windows before and after an edge for the loudness rise and fall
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


def _arr(v) -> np.ndarray:
    return np.asarray(v if v is not None else [], float)


def _near(x: float, ts: np.ndarray) -> tuple[float, int]:
    """(x minus the nearest of the sorted times ts, its index); (NaN, -1) when none is within NEAR_S."""
    if len(ts) == 0:
        return np.nan, -1
    k = int(np.searchsorted(ts, x))
    best = min((j for j in (k - 1, k) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - x))
    d = x - ts[best]
    return (float(d), best) if abs(d) <= NEAR_S else (np.nan, -1)


def _sub(x: float, b: np.ndarray, ioi: np.ndarray, parts: int) -> float:
    """x minus the nearest 1/parts subdivision of its beat."""
    k = int(np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(b) - 2))
    return float(x - (b[k] + ioi[k] * np.round((x - b[k]) / ioi[k] * parts) / parts))


def cue_features(starts, ends, t, m, cues: dict | None) -> np.ndarray:
    """notes x EXTRA_FEATURES from cues = {"beats": [s], "syllables": [(start, end, word_end)],
    "mix": {"onsets", "strength"}, "vocal": {"onsets", "strength", "rms_t", "rms"}}; what is missing stays NaN.
    The pitch-track, phrase and song groups need only the notes and the pitch track."""
    cues = cues or {}
    n = len(starts)
    cols = {f: np.full(n, np.nan) for f in EXTRA_FEATURES}
    if n == 0:
        return np.full((0, len(EXTRA_FEATURES)), np.nan)
    b = _arr(cues.get("beats"))
    if len(b) >= 4:
        bx = beat_features(starts, ends, b)
        for k, f in enumerate(BEAT_FEATURES):
            cols[f] = bx[:, k]
        ioi = np.diff(b)
        for i in range(n):
            cols["start_to_quarter"][i] = _sub(starts[i], b, ioi, 4)
            cols["end_to_quarter"][i] = _sub(ends[i], b, ioi, 4)
            cols["start_to_third"][i] = _sub(starts[i], b, ioi, 3)
        cols["bpm"][:] = 60.0 / float(np.median(ioi))
    voiced = ~np.isnan(m)
    if voiced.sum() >= 10:
        on = t[1:][voiced[1:] & ~voiced[:-1]]
        off = t[1:][~voiced[1:] & voiced[:-1]]
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
        lag = max(1, int(round(JUMP_S / dt)))
        both = voiced[lag:] & voiced[:-lag]
        step = np.where(both, np.abs(np.nan_to_num(m[lag:]) - np.nan_to_num(m[:-lag])), 0.0)
        jumps = t[lag:][step >= JUMP_SEMITONES]
        for i in range(n):
            a, e = starts[i], ends[i]
            cols["start_to_voiced_on"][i] = _near(a, on)[0]
            cols["end_to_voiced_off"][i] = _near(e, off)[0]
            k = int(np.clip(np.searchsorted(t, a), 0, len(t) - 1))
            if voiced[k]:
                lo = k
                while lo > 0 and voiced[lo - 1]:
                    lo -= 1
                hi = k
                while hi + 1 < len(t) and voiced[hi + 1]:
                    hi += 1
                cols["voiced_run"][i] = t[hi] - t[lo]
            else:
                cols["voiced_run"][i] = 0.0
            cols["start_to_jump"][i] = _near(a, jumps)[0]
            cols["end_to_jump"][i] = _near(e, jumps)[0]
            k0, k1 = np.searchsorted(t, [a - 2 * JUMP_S - 0.02, a]), np.searchsorted(t, [a, a + 2 * JUMP_S + 0.02])
            before, after = m[k0[0]:k0[1]], m[k1[0]:k1[1]]
            before, after = before[~np.isnan(before)], after[~np.isnan(after)]
            if before.size and after.size:
                cols["jump_at_start"][i] = float(np.median(after) - np.median(before))
        span = (starts[0], ends[-1])
        inside = (t >= span[0]) & (t <= span[1])
        cols["song_voiced"][:] = float(voiced[inside].mean()) if inside.any() else np.nan
    syl = list(cues.get("syllables") if cues.get("syllables") is not None else [])
    if syl:
        ss = np.array(sorted(float(x[0]) for x in syl))
        se_rows = sorted(((float(x[1]), bool(x[2])) for x in syl), key=lambda r: r[0])
        se = np.array([r[0] for r in se_rows])
        ordered = sorted(syl, key=lambda x: x[0])
        ws = np.array([float(x[0]) for j, x in enumerate(ordered) if j == 0 or bool(ordered[j - 1][2])])
        for i in range(n):
            cols["start_to_syllable"][i] = _near(starts[i], ss)[0]
            cols["start_to_word"][i] = _near(starts[i], ws)[0]
            d, j = _near(ends[i], se)
            cols["end_to_syllable_end"][i] = d
            cols["end_word_end"][i] = float(se_rows[j][1]) if j >= 0 else np.nan
    for src, pre in (("mix", "mix"), ("vocal", "vocal")):
        c = cues.get(src) or {}
        on = _arr(c.get("onsets"))
        if len(on) == 0:
            continue
        strength = _arr(c.get("strength"))
        med = float(np.median(strength)) if len(strength) else 1.0
        for i in range(n):
            d, j = _near(starts[i], on)
            cols[f"start_to_{pre}_onset"][i] = d
            cols[f"{pre}_onset_strength"][i] = strength[j] / med if j >= 0 and med > 0 else np.nan
            cols[f"end_to_{pre}_onset"][i] = _near(ends[i], on)[0]
    v = cues.get("vocal") or {}
    rt, rv = _arr(v.get("rms_t")), _arr(v.get("rms"))
    if len(rt) > 2:
        lr = np.log(np.maximum(rv, 1e-6))
        def mean_in(a, e):
            i, j = np.searchsorted(rt, [a, e])
            return float(lr[i:j].mean()) if j > i else np.nan
        for i in range(n):
            a, e = starts[i], ends[i]
            cols["rms_rise_start"][i] = mean_in(a, a + RMS_S) - mean_in(a - RMS_S, a)
            cols["rms_fall_end"][i] = mean_in(e, e + RMS_S) - mean_in(e - RMS_S, e)
    gaps = np.r_[np.inf, starts[1:] - ends[:-1]]
    phrase = np.cumsum(gaps >= PHRASE_GAP_S)
    for p in np.unique(phrase):
        idx = np.flatnonzero(phrase == p)
        cols["phrase_index"][idx] = np.arange(len(idx))
        cols["phrase_left"][idx] = np.arange(len(idx))[::-1]
        cols["phrase_len"][idx] = ends[idx[-1]] - starts[idx[0]]
    cols["song_note_len"][:] = float(np.median(ends - starts))
    cols["song_density"][:] = n / max(ends[-1] - starts[0], 1e-6)
    return np.column_stack([cols[f] for f in EXTRA_FEATURES])


def audio_cues(path: str) -> dict:
    """Onsets (times, strengths) and loudness (RMS) of an audio file, for the mix and vocal cue groups."""
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, units="frames")
    rms = librosa.feature.rms(y=y)[0]
    return {"onsets": librosa.frames_to_time(frames, sr=sr).tolist(), "strength": env[frames].tolist(),
            "rms_t": librosa.frames_to_time(np.arange(len(rms)), sr=sr).tolist(), "rms": rms.tolist()}


CUE_CACHE = "~/.cache/ultrasinger/cues"


def audio_cues_cached(path: str, cache: str = CUE_CACHE) -> dict:
    """audio_cues of a file, kept on disk by the file's path, size and time (a new file is measured again)."""
    import hashlib
    import json
    import os
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
    out = os.path.join(os.path.expanduser(cache), f"{key}.json")
    try:
        with open(out, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        pass
    cues = audio_cues(path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cues, f)
    os.replace(tmp, out)
    return cues


def features(starts, ends, midi, t, m, beats=None, cues: dict | None = None) -> np.ndarray:
    """notes x ALL_FEATURES (float64, NaN where nothing is measurable). starts/ends in s, midi per note
    (NaN unpitched); t (s) and m (fractional MIDI, NaN unvoiced) the pitch track; beats (s) the song's beat
    times; cues the other sources (cue_features); missing sources leave their columns NaN."""
    starts, ends, midi = (np.asarray(x, float) for x in (starts, ends, midi))
    t, m = np.asarray(t, float), np.asarray(m, float)
    voiced = ~np.isnan(m)
    n = len(starts)
    x = np.full((n, len(ALL_FEATURES)), np.nan)
    if n == 0:
        return x
    c = dict(cues or {})
    if beats is not None:
        c["beats"] = beats
    x[:, len(FEATURES):] = cue_features(starts, ends, t, m, c)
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
        names = tuple(str(s) for s in z["features"])          # models from before newer cue columns read the same
        if str(z["kind"]) != MODEL_KIND or names != ALL_FEATURES[:len(names)] or len(names) < len(FEATURES):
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
