"""Which steps make a metric. A Metric lists parse steps (in order), one pair step and grade steps;
functools.partial sets a step's parameters."""
from functools import partial

from evaluation.textmetrics import Metric

from . import grade, pair, parse


def _wer_grade(pairs, t):
    """Every difference costs 1 (the built-in word accuracy)."""
    p = grade.text(pairs, t, spelling_at=1.01)
    return p.assign(cost=[0.0 if c == "right" else 1.0 for c in p["category"]])


# Switches: every NAME = True / False line here is a checkbox in the workbench.
# REPEATS: runs of the same word in a row (oh oh oh, la la la) count as one word (parse.repeats,
# grade.repeats); False: every repeat is a word of its own.
REPEATS = True
R_PARSE = [parse.repeats] if REPEATS else []
R_GRADE = [grade.repeats] if REPEATS else []

METRICS = {
    "words_wer": Metric(
        about="the built-in word accuracy, for comparison: words in order, every difference costs 1",
        parse=[partial(parse.words, tilde="split"), parse.clean],
        pair=partial(pair.in_order, cost=lambda a, b: 0.0 if a == b else 1.0),
        grade=[_wer_grade]),
    "words_text": Metric(
        about="text alone, times ignored: a spelling variant costs by how different it is; both directions "
              "(the chart judged by ours and ours by the chart: missing costs one side, extra the other)",
        per="both",
        parse=[parse.words, parse.clean, *R_PARSE],
        pair=pair.in_order,
        grade=[grade.text, *R_GRADE, grade.shift]),
    "words_sound": Metric(
        about="as words_text, but a word that sounds like the chart's costs by how it sounds (IPA), if that is closer",
        per="both",
        parse=[parse.words, parse.clean, *R_PARSE, parse.phonemes],
        pair=partial(pair.in_order, sounds=True),
        grade=[partial(grade.text, sounds=True), *R_GRADE, grade.shift]),
    "words_timing": Metric(
        about="how far the words whose text matched are off in time (text errors left out)",
        checkpoints=("words", "syllables"),
        parse=[parse.words, parse.clean],
        pair=pair.in_order,
        grade=[grade.text, grade.shift, grade.timing]),
}

HEADLINE = {}   # e.g. {"words": "words_text"}: a checkpoint's main value (else the built-in)
