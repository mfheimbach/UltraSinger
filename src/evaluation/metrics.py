"""Compare a generated UltraStar song against a ground-truth one.

The objective is `note_score` (see note_score): notes paired one-to-one, every pair scored on start,
end, pitch and syllable text with costs that grow linearly up to a cap, every unpaired note scored 0.
It is 1 only for the chart itself; longer, shorter, shifted, split, merged, extra or missing notes all
cost, and there is no tolerance edge to optimise towards.

Diagnostics, reported next to it:

* frame-level (10 ms grid): voicing and pitch, robust to different note
  segmentation. Pitch metrics are chroma based (octave ignored), as in
  USDX scoring and because charts often move the singer's octave.
* note-level: onset matching with a tolerance; start and end scores (starts matched to starts,
  ends to ends, truncated quadratic loss, see boundary_score); the field's standard note F1s
  COn / COnP / COnPOff (Molina et al. 2014, MIR-ST500; mir_eval.transcription): onset +-50 ms,
  pitch +-50 cents (octave-folded, as USDX), offset within max(50 ms, 20% of the chart note).
  Symmetric: extra or overstretched notes cost as much as missing ones.
* lyrics: word and character error rate.
* time-pitch IoU: time both charts sing the same pitch class over time either sings.

`usdx_medium` approximates what a singer would score on the real chart
if they sang the generated chart perfectly (USDX medium difficulty:
pitch within +-1 semitone, octave ignored, golden notes count double).
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from evaluation.usdx import Song

HOP = 0.01
# note_score: a pair's cost per aspect grows linearly with the error up to its cap (then 1)
NOTE_START_CAP = 1.0     # s; notes whose starts are further apart are never paired
NOTE_END_CAP = 1.0       # s
NOTE_PITCH_CAP = 6.0     # semitones, octave-folded (0..6): 6 = the furthest pitch class
NOTE_WEIGHTS = {"start": 1.0, "end": 1.0, "pitch": 1.0, "text": 1.0}
BOUNDARY_TAU = 0.1   # s: boundary error at which a start/end counts as fully wrong (quadratic below)


def _grid(songs: list[Song]) -> np.ndarray:
    end = max((n.end for s in songs for n in s.notes), default=0.0) + 1.0
    return np.arange(0.0, end, HOP)


def _rasterize(song: Song, t: np.ndarray):
    voiced = np.zeros(t.size, bool)
    pitched = np.zeros(t.size, bool)
    golden = np.zeros(t.size, bool)
    pitch = np.full(t.size, np.nan)
    for n in song.notes:
        a, b = np.searchsorted(t, [n.start, n.end])
        voiced[a:b] = True
        if n.pitched:
            pitched[a:b] = True
            pitch[a:b] = n.pitch
        if n.golden:
            golden[a:b] = True
    return voiced, pitched, golden, pitch


def _chroma_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % 12
    return np.minimum(d, 12 - d)


def _f1(a: float, b: float) -> float:
    return 2 * a * b / (a + b) if a == a and b == b and a + b > 0 else float("nan")


def _safe(num, den):
    return float(num) / float(den) if den else float("nan")


def frame_metrics(gt: Song, pred: Song) -> dict:
    t = _grid([gt, pred])
    gv, gp, gg, gpitch = _rasterize(gt, t)
    pv, _pp, _pg, ppitch = _rasterize(pred, t)

    both = gv & pv
    rec = _safe(both.sum(), gv.sum())
    prec = _safe(both.sum(), pv.sum())
    f1 = _safe(2 * rec * prec, rec + prec) if rec == rec and prec == prec else float("nan")

    # pitch on GT-pitched frames; missing prediction counts as wrong (mir_eval style)
    have = gp & ~np.isnan(ppitch)
    dist = np.full(t.size, np.inf)
    dist[have] = _chroma_dist(gpitch[have], ppitch[have])
    exact = gp & ~np.isnan(ppitch) & (gpitch == ppitch)

    weight = np.where(gg, 2.0, 1.0)
    usdx_hits = (gp & (dist <= 1)) * weight
    usdx_total = gp * weight
    # the other direction: of our note time, how much lies on chart notes with the right pitch (+-1)?
    # usdx alone is recall-like: note time beyond the chart costs nothing, and a singer has to sing it
    pdist = np.full(t.size, np.inf)
    on = ~np.isnan(ppitch) & ~np.isnan(gpitch)
    pdist[on] = _chroma_dist(gpitch[on], ppitch[on])
    pred_pitched = ~np.isnan(ppitch)

    return {
        # informational only: in full mode a shift can come from UltraSinger itself
        # (detuned recording + key quantization), so only repitch mode's
        # "transpose" is trusted to flag a bad chart
        "pitch_shift": _mode_shift(gpitch[have], ppitch[have]),
        "voicing_recall": rec,
        "voicing_precision": prec,
        "voicing_f1": f1,
        "pitch_exact": _safe(exact.sum(), gp.sum()),
        "chroma_acc": _safe((gp & (dist == 0)).sum(), gp.sum()),
        "chroma_acc_pm1": _safe((gp & (dist <= 1)).sum(), gp.sum()),
        # same, but only where something was predicted: isolates pitch from voicing errors
        "chroma_acc_cond": _safe((have & (dist == 0)).sum(), have.sum()),
        "usdx_medium": _safe(usdx_hits.sum(), usdx_total.sum()),
        "usdx_medium_precision": _safe((pred_pitched & (pdist <= 1)).sum(), pred_pitched.sum()),
        # symmetric: chart time hit and our time on the right pitch (harmonic mean)
        "usdx_medium_f1": _f1(_safe(usdx_hits.sum(), usdx_total.sum()),
                              _safe((pred_pitched & (pdist <= 1)).sum(), pred_pitched.sum())),
        # continuous: mean octave-folded distance in semitones (0..6) where both have a note
        "pitch_mae": float(dist[have].mean()) if have.any() else float("nan"),
        # USDX hard: exact pitch class required
        "usdx_hard": _safe(((gp & (dist == 0)) * weight).sum(), usdx_total.sum()),
    }


def _mode_shift(gt_pitch: np.ndarray, pred_pitch: np.ndarray) -> int:
    """Most common chroma shift (semitones, -5..6) between prediction and ground truth.
    Nonzero with a clear majority usually means the chart is transposed relative
    to this audio file (wrong version / pitched master), i.e. a ground-truth problem."""
    if gt_pitch.size == 0:
        return 0
    d = (pred_pitch - gt_pitch).astype(int) % 12
    counts = np.bincount(d, minlength=12)
    k = int(counts.argmax())
    # only flag a clear shift: the mode must beat "no shift" by a wide margin
    if k == 0 or counts[k] < 2 * counts[0]:
        return 0
    return k - 12 if k > 6 else k


def best_offset(gt: Song, pred: Song, max_shift: float = 1.0, step: float = 0.02) -> float:
    """How late (s) the prediction is overall, found by maximising voicing overlap.
    A large value points at a GAP/offset problem rather than note errors."""
    t = _grid([gt, pred])
    gv = _rasterize(gt, t)[0]
    pv = _rasterize(pred, t)[0]
    k = int(round(step / HOP))
    best, best_s = -1, 0.0
    for s in range(-int(max_shift / HOP), int(max_shift / HOP) + 1, k):
        shifted = np.roll(pv, s)
        ov = (gv & shifted).sum()
        if ov > best:
            best, best_s = ov, -s * HOP
    return best_s


CON_ONSET_TOL = 0.05         # s (COn/COnP/COnPOff, the field's standard)
CON_PITCH_TOL_CENTS = 50.0
CON_OFFSET_RATIO = 0.2       # offset tolerance: max(CON_OFFSET_MIN, ratio x chart note duration)
CON_OFFSET_MIN = 0.05


def con_metrics(gt: Song, pred: Song) -> dict:
    """COn / COnP / COnPOff (+ COnOff: onset and offset, any pitch) note F1, precision, recall.
    Pitch is folded to its pitch class (charts move octaves; USDX ignores them): with integer
    MIDI pitches the fold is exact."""
    import mir_eval

    def arrs(s: Song):
        iv = np.array([[n.start, max(n.end, n.start + 1e-3)] for n in s.notes]) if s.notes else np.zeros((0, 2))
        hz = np.array([440.0 * 2 ** ((60 + (round(n.pitch) % 12) - 69) / 12) for n in s.notes]) if s.notes \
            else np.zeros(0)
        return iv, hz

    (g_iv, g_hz), (p_iv, p_hz) = arrs(gt), arrs(pred)
    if len(g_iv) == 0 or len(p_iv) == 0:
        return {}
    out = {}
    t = mir_eval.transcription
    kw = dict(onset_tolerance=CON_ONSET_TOL, pitch_tolerance=CON_PITCH_TOL_CENTS)
    p, r, f, _ = t.precision_recall_f1_overlap(g_iv, g_hz, p_iv, p_hz, offset_ratio=None, **kw)
    out.update(conp_precision=p, conp_recall=r, conp_f1=f)
    p, r, f, _ = t.precision_recall_f1_overlap(g_iv, g_hz, p_iv, p_hz, offset_ratio=CON_OFFSET_RATIO,
                                               offset_min_tolerance=CON_OFFSET_MIN, **kw)
    out.update(conpoff_precision=p, conpoff_recall=r, conpoff_f1=f)
    p, r, f = t.onset_precision_recall_f1(g_iv, p_iv, onset_tolerance=CON_ONSET_TOL)
    out.update(con_precision=p, con_recall=r, con_f1=f)
    p, r, f = t.offset_precision_recall_f1(g_iv, p_iv, offset_ratio=CON_OFFSET_RATIO,
                                           offset_min_tolerance=CON_OFFSET_MIN)
    out.update(off_precision=p, off_recall=r, off_f1=f)
    return out


def note_metrics(gt: Song, pred: Song) -> dict:
    import mir_eval

    def arr(s: Song):
        iv = np.array([[n.start, max(n.end, n.start + 1e-3)] for n in s.notes]) if s.notes else np.zeros((0, 2))
        return iv

    g_iv, p_iv = arr(gt), arr(pred)
    out = {
        "notes_gt": len(gt.notes),
        "notes_pred": len(pred.notes),
        "note_count_ratio": _safe(len(pred.notes), len(gt.notes)),
    }
    if len(g_iv) == 0 or len(p_iv) == 0:
        return out

    for tol in (0.05, 0.1):
        p, r, f = mir_eval.transcription.onset_precision_recall_f1(g_iv, p_iv, onset_tolerance=tol)
        out[f"onset_f1_{int(tol * 1000)}ms"] = f
        out[f"onset_p_{int(tol * 1000)}ms"] = p
        out[f"onset_r_{int(tol * 1000)}ms"] = r

    matches = mir_eval.transcription.match_note_onsets(g_iv, p_iv, onset_tolerance=0.1)
    if matches:
        errs = [abs(g_iv[i, 0] - p_iv[j, 0]) for i, j in matches]
        out["onset_err_median_ms"] = float(np.median(errs) * 1000)
        # note-level pitch: matched notes with equal chroma
        gpn = np.array([gt.notes[i].pitch for i, _ in matches])
        ppn = np.array([pred.notes[j].pitch for _, j in matches])
        pitched = np.array([gt.notes[i].pitched for i, _ in matches])
        hit = (_chroma_dist(gpn, ppn) == 0) & pitched
        n_gt = sum(n.pitched for n in gt.notes)
        n_pred = sum(n.pitched for n in pred.notes)
        out["note_f1_onset_chroma"] = _safe(2 * hit.sum(), n_gt + n_pred)
    return out


def boundary_score(gt_times: np.ndarray, pred_times: np.ndarray, tau: float = BOUNDARY_TAU) -> float:
    """1 - mean loss over events. Chart and output times (starts, or ends) are paired one-to-one to
    minimise the total loss: a pair costs (error / tau)^2, capped at 1; an unpaired time (missed or
    extra) costs 1. Events = pairs + unpaired. 1 = perfect, 0 = nothing within tau."""
    from scipy.optimize import linear_sum_assignment
    n, m = len(gt_times), len(pred_times)
    if n == 0 and m == 0:
        return float("nan")
    if n == 0 or m == 0:
        return 0.0
    cost = np.minimum(((gt_times[:, None] - pred_times[None, :]) / tau) ** 2, 1.0)
    # pairing i-j instead of leaving both unpaired saves 2 - cost; only pairs with cost < 1 are worth it
    rows, cols = linear_sum_assignment(np.where(cost < 1.0, cost - 2.0, 0.0))
    keep = cost[rows, cols] < 1.0
    pairs = int(keep.sum())
    loss = float(cost[rows[keep], cols[keep]].sum()) + (n - pairs) + (m - pairs)
    return 1.0 - loss / (pairs + (n - pairs) + (m - pairs))


def timing_metrics(gt: Song, pred: Song) -> dict:
    """Starts against starts and ends against ends, each paired on its own (boundary_score)."""
    g, p = gt.notes, pred.notes
    return {"start_score": boundary_score(np.array([x.start for x in g]), np.array([x.start for x in p])),
            "end_score": boundary_score(np.array([x.end for x in g]), np.array([x.end for x in p]))}


def line_metrics(gt: Song, pred: Song, tol: float = 0.5) -> dict:
    """Line breaks: start times of lines (first note after a '-'), matched within tol seconds."""
    import mir_eval

    def starts(s: Song):
        return np.array([n.start for n in s.notes[1:] if n.line_start])

    g, p = starts(gt), starts(pred)
    out = {"lines_gt": len(g) + 1, "lines_pred": len(p) + 1, "line_count_ratio": _safe(len(p) + 1, len(g) + 1)}
    if len(g) and len(p):
        out["line_f1"] = mir_eval.onset.f_measure(g, p, window=tol)[0]
    return out


def _norm_words(words: list[str]) -> str:
    out = []
    for w in words:
        w = unicodedata.normalize("NFC", w.lower())
        w = re.sub(r"[’‘´`]", "'", w)  # typographic apostrophes (common in charts) = ASCII
        w = re.sub(r"[^\w']", "", w).strip("'")
        if w:
            out.append(w)
    return " ".join(out)


# Charts in these languages are usually romanized while ASR writes native script,
# so word error rates would be meaningless.
NON_LATIN = ("japan", "chinese", "mandarin", "cantonese", "korean", "russian", "greek", "arab",
             "hebrew", "hindi", "thai", "ukrain")


def lyric_metrics(gt: Song, pred: Song) -> dict:
    import jiwer

    lang = gt.language.lower()
    if "roman" in lang or any(x in lang for x in NON_LATIN):
        return {}

    ref, hyp = _norm_words(gt.words()), _norm_words(pred.words())
    if not ref:
        return {}
    wer = jiwer.wer(ref, hyp or "<empty>")
    # 0..1 factor for objectives: a chart with wrong words is broken whatever its notes
    return {"wer": wer, "cer": jiwer.cer(ref, hyp or "<empty>"), "lyrics_acc": max(0.0, 1.0 - wer)}


def _syllable(text: str) -> str:
    return _norm_words([text.replace("~", "")])


def note_pairing(gt: Song, pred: Song) -> dict | None:
    """The pairing behind note_score: chart notes x our notes. Pair similarity = 1 - weighted mean of
    the aspect costs (start, end, pitch, text; each min(error / cap, 1)); pairs are one-to-one and
    maximise total similarity (starts within NOTE_START_CAP). Unpitched notes (freestyle, rap) meet
    unpitched at no pitch cost and pitched at full cost; text is skipped for languages whose charts are
    romanized. Returns the paired indices (rows: chart, cols: ours), the n x m aspect costs, weights,
    similarities and signed errors; None when either chart has no notes."""
    import Levenshtein
    from scipy.optimize import linear_sum_assignment
    g, p = gt.notes, pred.notes
    n, m = len(g), len(p)
    if n == 0 or m == 0:
        return None
    gs, ge = np.array([x.start for x in g]), np.array([x.end for x in g])
    ps, pe = np.array([x.start for x in p]), np.array([x.end for x in p])
    ds, de = ps[None, :] - gs[:, None], pe[None, :] - ge[:, None]
    gpitch, ppitch = np.array([x.pitch for x in g]), np.array([x.pitch for x in p])
    dp = _chroma_dist(gpitch[:, None], ppitch[None, :]).astype(float)
    pitched = np.array([x.pitched for x in g])
    p_pitched = np.array([x.pitched for x in p])
    both = pitched[:, None] & p_pitched[None, :]
    lang = gt.language.lower()
    use_text = not ("roman" in lang or any(x in lang for x in NON_LATIN))
    near = np.abs(ds) < NOTE_START_CAP
    text_cost = np.zeros((n, m))
    if use_text:
        gt_syl, pr_syl = [_syllable(x.text) for x in g], [_syllable(x.text) for x in p]
        for i, j in zip(*np.nonzero(near)):
            a, b = gt_syl[i], pr_syl[j]
            text_cost[i, j] = 0.0 if a == b else 1.0 - Levenshtein.ratio(a, b)
    cost = {"start": np.minimum(np.abs(ds) / NOTE_START_CAP, 1.0),
            "end": np.minimum(np.abs(de) / NOTE_END_CAP, 1.0),
            # pitched vs pitched: pitch-class distance; unpitched (freestyle, rap) must meet unpitched
            "pitch": np.where(both, np.minimum(dp / NOTE_PITCH_CAP, 1.0),
                              np.where(pitched[:, None] == p_pitched[None, :], 0.0, 1.0)),
            "text": text_cost}
    w = {k: v for k, v in NOTE_WEIGHTS.items() if k != "text" or use_text}
    sim = 1.0 - sum(w[k] * cost[k] for k in w) / sum(w.values())
    sim = np.where(near, sim, 0.0)
    rows, cols = linear_sum_assignment(-sim)
    keep = sim[rows, cols] > 0
    return {"n": n, "m": m, "rows": rows[keep], "cols": cols[keep], "cost": cost, "weights": w, "sim": sim,
            "ds": ds, "de": de, "dp": dp, "both": both, "pitched": pitched, "p_pitched": p_pitched,
            "use_text": use_text, "text_cost": text_cost}


def note_score(gt: Song, pred: Song) -> dict:
    """Soft note F1 over note_pairing: score = 2 x total pair similarity / (chart notes + our notes).
    Also per aspect the same score with only that aspect, signed mean errors of the pairs (biases),
    missing / extra counts and pitched-unpitched pairs."""
    pr = note_pairing(gt, pred)
    if pr is None:
        return {"note_score": 0.0} if gt.notes or pred.notes else {}
    n, m, rows, cols, cost, w, sim = pr["n"], pr["m"], pr["rows"], pr["cols"], pr["cost"], pr["weights"], pr["sim"]
    ds, de, dp, both, pitched, p_pitched = pr["ds"], pr["de"], pr["dp"], pr["both"], pr["pitched"], pr["p_pitched"]
    use_text, text_cost = pr["use_text"], pr["text_cost"]
    k = len(rows)
    out = {"note_score": float(2 * sim[rows, cols].sum() / (n + m)),
           "note_pairs": k, "note_missing": n - k, "note_extra": m - k}
    for a in w:
        out[f"note_score_{a}"] = float(2 * (1.0 - cost[a][rows, cols]).sum() / (n + m))
    if k:
        out["start_bias_ms"] = float(ds[rows, cols].mean() * 1000)
        out["end_bias_ms"] = float(de[rows, cols].mean() * 1000)
        out["duration_bias_ms"] = float((de - ds)[rows, cols].mean() * 1000)
        out["start_mae_ms"] = float(np.abs(ds[rows, cols]).mean() * 1000)
        out["end_mae_ms"] = float(np.abs(de[rows, cols]).mean() * 1000)
        pr = both[rows, cols]
        if pr.any():
            out["pitch_err_semitones"] = float(dp[rows, cols][pr].mean())
        out["kind_mismatch"] = int((pitched[rows] != p_pitched[cols]).sum())   # pitched paired with unpitched
        if use_text:
            out["syllable_text_sim"] = float(1.0 - text_cost[rows, cols].mean())
    return out


def time_pitch_iou(gt: Song, pred: Song) -> dict:
    """Time both sing the same pitch class (or both unpitched: freestyle, rap) over time either sings."""
    t = _grid([gt, pred])
    gv, gp, _, gpitch = _rasterize(gt, t)
    pv, pp, _, ppitch = _rasterize(pred, t)
    same_pitch = gp & pp & (_chroma_dist(np.nan_to_num(gpitch), np.nan_to_num(ppitch)) == 0)
    same = gv & pv & (same_pitch | (~gp & ~pp))
    either = gv | pv
    return {"time_pitch_iou": _safe(same.sum(), either.sum())}


def evaluate(gt: Song, pred: Song) -> dict:
    res = {}
    res.update(frame_metrics(gt, pred))
    res["best_offset_ms"] = best_offset(gt, pred) * 1000
    res.update(note_metrics(gt, pred))
    res.update(con_metrics(gt, pred))
    res.update(timing_metrics(gt, pred))
    res.update(line_metrics(gt, pred))
    res.update(lyric_metrics(gt, pred))
    res.update(note_score(gt, pred))
    res.update(time_pitch_iou(gt, pred))
    return res
