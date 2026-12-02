"""Lyrics: word and character error rate of the whole text (charts in romanized languages skipped)."""

from __future__ import annotations

from evaluation.metrics.common import _norm_words, use_text
from evaluation.metrics.registry import family
from evaluation.usdx import Song


def lyric_metrics(gt: Song, pred: Song) -> dict:
    import jiwer

    if not use_text(gt):
        return {}

    ref, hyp = _norm_words(gt.words()), _norm_words(pred.words())
    if not ref:
        return {}
    wer = jiwer.wer(ref, hyp or "<empty>")
    # 0..1 factor for objectives: a chart with wrong words is broken whatever its notes
    return {"wer": wer, "cer": jiwer.cer(ref, hyp or "<empty>"), "lyrics_acc": max(0.0, 1.0 - wer)}


@family("lyrics", order=5)
def lyrics(gt: Song, pred: Song) -> dict:
    return lyric_metrics(gt, pred)
