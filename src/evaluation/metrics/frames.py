"""Frame level (10 ms grid): voicing, pitch class, USDX-like scores, overall offset, time-pitch IoU.
Robust to different note segmentation; pitch is chroma based (octave ignored), as in USDX scoring."""

from __future__ import annotations

import numpy as np

from evaluation.metrics.common import HOP, _chroma_dist, _f1, _grid, _rasterize, _safe
from evaluation.metrics.registry import family
from evaluation.usdx import Song


def frame_metrics(gt: Song, pred: Song) -> dict:
    t = _grid([gt, pred])
    gv, gp, gg, gpitch = _rasterize(gt, t)
    pv, _pp, pg, ppitch = _rasterize(pred, t)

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
    pweight = np.where(pg, 2.0, 1.0)                 # mirrored: our golden notes count double, as the chart's do
    usdx_prec = _safe(((pred_pitched & (pdist <= 1)) * pweight).sum(), (pred_pitched * pweight).sum())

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
        # mirrored: our chart as the song, the chart as the singer (golden notes x2 on our side)
        "usdx_medium_precision": usdx_prec,
        # symmetric: chart time hit and our time on the right pitch (harmonic mean)
        "usdx_medium_f1": _f1(_safe(usdx_hits.sum(), usdx_total.sum()), usdx_prec),
        # continuous: mean octave-folded distance in semitones (0..6) where both have a note
        "pitch_mae": float(dist[have].mean()) if have.any() else float("nan"),
        # USDX hard: exact pitch class required
        "usdx_hard": _safe(((gp & (dist == 0)) * weight).sum(), usdx_total.sum()),
        # mirrored hard: our note time on a chart note with exactly its pitch class (golden x2 on our side)
        "usdx_hard_precision": _safe(((pred_pitched & (pdist == 0)) * pweight).sum(), (pred_pitched * pweight).sum()),
        # symmetric hard (harmonic mean): with recall ~0.7 and precision ~0.4 the plain mean pays more for time
        # added than the harmonic one (a variant for the long-notes question, 2026-12-11)
        "usdx_hard_f1": _f1(_safe(((gp & (dist == 0)) * weight).sum(), usdx_total.sum()),
                            _safe(((pred_pitched & (pdist == 0)) * pweight).sum(), (pred_pitched * pweight).sum())),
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


def time_pitch_iou(gt: Song, pred: Song) -> dict:
    """Time both sing the same pitch class (or both unpitched: freestyle, rap) over time either sings."""
    t = _grid([gt, pred])
    gv, gp, _, gpitch = _rasterize(gt, t)
    pv, pp, _, ppitch = _rasterize(pred, t)
    same_pitch = gp & pp & (_chroma_dist(np.nan_to_num(gpitch), np.nan_to_num(ppitch)) == 0)
    same = gv & pv & (same_pitch | (~gp & ~pp))
    either = gv | pv
    return {"time_pitch_iou": _safe(same.sum(), either.sum())}


@family("frames", order=0)
def frames(gt: Song, pred: Song) -> dict:
    return {**frame_metrics(gt, pred), "best_offset_ms": best_offset(gt, pred) * 1000}


@family("time_pitch_iou", order=8)
def iou(gt: Song, pred: Song) -> dict:
    return time_pitch_iou(gt, pred)
