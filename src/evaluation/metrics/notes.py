"""Note level: onset matching (fixed tolerances), the field's COn / COnP / COnPOff note F1s (Molina et al.
2014, MIR-ST500; mir_eval.transcription: onset +-50 ms, pitch +-50 cents octave-folded as USDX, offset
within max(50 ms, 20% of the chart note)), start and end scores (starts paired with starts, ends with
ends, truncated quadratic loss), line starts."""

from __future__ import annotations

import numpy as np

from evaluation.metrics.common import _chroma_dist, _safe
from evaluation.metrics.registry import family
from evaluation.usdx import Song


def con_metrics(gt: Song, pred: Song, onset_tol: float = 0.05, pitch_tol_cents: float = 50.0,
                offset_ratio: float = 0.2, offset_min: float = 0.05) -> dict:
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
    kw = dict(onset_tolerance=onset_tol, pitch_tolerance=pitch_tol_cents)
    p, r, f, _ = t.precision_recall_f1_overlap(g_iv, g_hz, p_iv, p_hz, offset_ratio=None, **kw)
    out.update(conp_precision=p, conp_recall=r, conp_f1=f)
    p, r, f, _ = t.precision_recall_f1_overlap(g_iv, g_hz, p_iv, p_hz, offset_ratio=offset_ratio,
                                               offset_min_tolerance=offset_min, **kw)
    out.update(conpoff_precision=p, conpoff_recall=r, conpoff_f1=f)
    p, r, f = t.onset_precision_recall_f1(g_iv, p_iv, onset_tolerance=onset_tol)
    out.update(con_precision=p, con_recall=r, con_f1=f)
    p, r, f = t.offset_precision_recall_f1(g_iv, p_iv, offset_ratio=offset_ratio,
                                           offset_min_tolerance=offset_min)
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


def boundary_score(gt_times: np.ndarray, pred_times: np.ndarray, tau: float = 0.1) -> float:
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


def timing_metrics(gt: Song, pred: Song, tau: float = 0.1) -> dict:
    """Starts against starts and ends against ends, each paired on its own (boundary_score)."""
    g, p = gt.notes, pred.notes
    return {"start_score": boundary_score(np.array([x.start for x in g]), np.array([x.start for x in p]), tau),
            "end_score": boundary_score(np.array([x.end for x in g]), np.array([x.end for x in p]), tau)}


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


@family("onsets", order=1)
def onsets(gt: Song, pred: Song) -> dict:
    return note_metrics(gt, pred)


@family("con", order=2, onset_tol=0.05, pitch_tol_cents=50.0, offset_ratio=0.2, offset_min=0.05)
def con(gt: Song, pred: Song, **p) -> dict:
    return con_metrics(gt, pred, **p)


@family("timing", order=3, tau=0.1)
def timing(gt: Song, pred: Song, **p) -> dict:
    return timing_metrics(gt, pred, **p)


@family("lines", order=4, tol=0.5)
def lines(gt: Song, pred: Song, **p) -> dict:
    return line_metrics(gt, pred, **p)
