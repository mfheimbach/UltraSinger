"""Text metrics: what counts as changed, missing, extra (or any category you name) and what it costs.

Each @metric function gets the chart's tokens and ours (Tok: text, t0, t1, line) and returns judgements:
judge(category, cost, chart=..., ours=...). score = 1 - sum of costs / chart tokens judged.
Helpers: words, normalize, similarity, same, gap, overlap, pair_in_order, pair_by_time (docs in
src/evaluation/textmetrics.py and in the workbench). Edited in the workbench (Metrics) next to live
results; measured steps are scored again when this file changes, without a run.
"""
from evaluation.textmetrics import *  # noqa: F403

HEADLINE = {}   # e.g. {"words": "words_by_time"}: a checkpoint's main value (else the built-in)


@metric(checkpoints=("words", "lyrics", "syllables"))
def words_wer(chart, ours):
    """The built-in word accuracy (1 - word error rate), for comparison: words in order, every
    difference costs 1."""
    chart = normalize(words(chart, tilde="split"))
    ours = normalize(words(ours, tilde="split"))
    out = []
    for p in pair_in_order(chart, ours):
        if not p.ours:
            out.append(judge("missing", 1, chart=p.chart))
        elif not p.chart:
            out.append(judge("extra", 1, ours=p.ours))
        elif same(p):
            out.append(judge("right", 0, p.chart, p.ours))
        else:
            out.append(judge("changed", 1, p.chart, p.ours))
    return out


@metric(checkpoints=("words", "syllables"))
def words_by_time(chart, ours):
    """An example to rewrite: words paired by when they are sung (starts within 0.5 s), so a missing
    word is one nobody sings near its time; a paired word costs by how different its text is."""
    chart = normalize(words(chart))
    ours = normalize(words(ours))
    out = []
    for p in pair_by_time(chart, ours, within=0.5):
        if not p.ours:
            out.append(judge("missing", 1, chart=p.chart))
        elif not p.chart:
            out.append(judge("extra", 1, ours=p.ours))
        elif same(p):
            out.append(judge("right", 0, p.chart, p.ours))
        else:
            out.append(judge("changed", 1 - similarity(p), p.chart, p.ours))
    return out
