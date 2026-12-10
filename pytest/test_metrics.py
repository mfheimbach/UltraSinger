"""The objective cannot be gamed: it is 1 only for the chart itself, and every way of making a chart
worse lowers it (and more of the same lowers it more)."""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluation import plan as plan_mod, report, usdx  # noqa: E402
from evaluation.engine import chart_metrics  # noqa: E402

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
GT = usdx.read(CHART)
OBJECTIVE = {"sum": {"note_score": 1.0}}   # these tests prove note_score's properties (the guard; the objective until 2026-12-06)


def score(edit) -> float:
    import pandas as pd
    pred = edit(copy.deepcopy(GT))
    m = chart_metrics(GT, CHART, lambda s: s.notes.__setitem__(slice(None), pred.notes))
    return float(report.objective(pd.DataFrame([m]), OBJECTIVE).iloc[0])


def shift(seconds):
    def f(s):
        for n in s.notes:
            n.start, n.end = max(0.0, n.start + seconds), max(0.0, n.end + seconds)
        return s
    return f


def stretch(seconds):
    return lambda s: usdx.shift_ends(s, seconds)


def gap(fraction):
    """Every note shortened to (1 - fraction) of its length."""
    def f(s):
        for n in s.notes:
            n.end = n.start + (n.end - n.start) * (1 - fraction)
        return s
    return f


def split_every(k):
    def f(s):
        out = []
        for i, n in enumerate(s.notes):
            if i % k == 0 and n.end - n.start > 0.1:
                mid = (n.start + n.end) / 2
                out += [usdx.Note(n.kind, n.start, mid, n.pitch, n.text), usdx.Note(n.kind, mid, n.end, n.pitch, "~")]
            else:
                out.append(n)
        s.notes = out
        return s
    return f


def merge_every(k):
    def f(s):
        out, i = [], 0
        while i < len(s.notes):
            n = s.notes[i]
            if i % k == 0 and i + 1 < len(s.notes):
                nxt = s.notes[i + 1]
                out.append(usdx.Note(n.kind, n.start, nxt.end, n.pitch, n.text + nxt.text))
                i += 2
            else:
                out.append(n)
                i += 1
        s.notes = out
        return s
    return f


def drop_every(k):
    def f(s):
        s.notes = [n for i, n in enumerate(s.notes) if i % k]
        return s
    return f


def add_after_every(k):
    def f(s):
        out = []
        for i, n in enumerate(s.notes):
            out.append(n)
            if i % k == 0:
                out.append(usdx.Note(n.kind, n.end, n.end + 0.05, n.pitch, "~"))
        s.notes = out
        return s
    return f


def pitch_every(k, semitones):
    def f(s):
        for i, n in enumerate(s.notes):
            if i % k == 0:
                n.pitch += semitones
        return s
    return f


def text_every(k):
    def f(s):
        for i, n in enumerate(s.notes):
            if i % k == 0:
                n.text = "xq"
        return s
    return f


def test_the_chart_itself_scores_1():
    assert score(lambda s: s) == pytest.approx(1.0)


@pytest.mark.parametrize("name, edits", [
    ("longer notes", [stretch(x) for x in (0.05, 0.2, 0.5)]),
    ("shorter notes", [gap(x) for x in (0.1, 0.3, 0.6)]),
    ("later", [shift(x) for x in (0.02, 0.2, 0.8)]),
    ("earlier", [shift(-x) for x in (0.02, 0.2, 0.8)]),
    ("split notes", [split_every(k) for k in (8, 3, 1)]),
    ("merged notes", [merge_every(k) for k in (8, 4, 2)]),
    ("missing notes", [drop_every(k) for k in (8, 3, 2)]),
    ("extra notes", [add_after_every(k) for k in (8, 3, 1)]),
    ("wrong pitch", [pitch_every(4, x) for x in (1, 3, 6)]),
    ("wrong pitch, more notes", [pitch_every(k, 1) for k in (8, 3, 1)]),
    ("wrong syllables", [text_every(k) for k in (8, 3, 1)]),
])
def test_every_degradation_lowers_the_objective_and_more_lowers_it_more(name, edits):
    scores = [score(e) for e in edits]
    assert scores[0] < 1.0, name
    assert all(a > b for a, b in zip(scores, scores[1:])), (name, scores)


def test_octaves_are_free_as_in_the_game():
    assert score(pitch_every(1, 12)) == pytest.approx(1.0)


def kind_every(k, kind):
    def f(s):
        for i, n in enumerate(s.notes):
            if i % k == 0:
                n.kind = kind
        return s
    return f


def test_freestyle_must_meet_freestyle():
    """Our freestyle over a pitched chart note costs; a chart's freestyle note met by freestyle is free."""
    worse = [score(kind_every(k, "F")) for k in (8, 3, 1)]
    assert 1.0 > worse[0] > worse[1] > worse[2]
    ref = kind_every(4, "F")(copy.deepcopy(GT))

    def against(edit):
        import pandas as pd
        pred = edit(copy.deepcopy(ref))
        m = chart_metrics(ref, CHART, lambda s: s.notes.__setitem__(slice(None), pred.notes))
        return float(report.objective(pd.DataFrame([m]), OBJECTIVE).iloc[0])
    assert against(lambda s: s) == pytest.approx(1.0)
    assert against(kind_every(4, ":")) < 1.0                 # pitched where the chart has freestyle


def test_metric_parameters_are_declared_checked_and_part_of_the_version():
    import pytest as _pt

    from evaluation import metrics
    assert metrics.resolve(None)["note_score"]["weights"]["text"] == 1.0
    p = metrics.resolve({"note_score": {"weights": {"text": 0.0}}})
    assert p["note_score"]["weights"] == {"start": 1.0, "end": 1.0, "pitch": 1.0, "text": 0.0}   # merged key by key
    for bad in ({"nope": {}}, {"note_score": {"nope": 1}}, {"note_score": {"weights": {"nope": 1}}}):
        with _pt.raises(ValueError):
            metrics.resolve(bad)
    assert metrics.version(None) == metrics.version({}) != metrics.version({"note_score": {"pitch_cap": 3.0}})


def test_a_metric_variant_changes_the_score_without_touching_code():
    from evaluation import metrics
    pred = copy.deepcopy(GT)
    for n in pred.notes:
        n.text = "x"                                          # every syllable wrong
    base = metrics.evaluate(GT, pred)["note_score"]
    no_text = metrics.evaluate(GT, pred, {"note_score": {"weights": {"text": 0.0}}})["note_score"]
    assert base < no_text == 1.0


def test_duration_weighting_counts_long_notes_more():
    from evaluation import metrics
    longest = max(range(len(GT.notes)), key=lambda i: GT.notes[i].end - GT.notes[i].start)
    shortest = min(range(len(GT.notes)), key=lambda i: GT.notes[i].end - GT.notes[i].start)

    def without(i, weighting):
        pred = copy.deepcopy(GT)
        del pred.notes[i]
        return metrics.evaluate(GT, pred, {"note_score": {"weighting": weighting}})["note_score"]
    assert metrics.evaluate(GT, GT, {"note_score": {"weighting": "duration"}})["note_score"] == 1.0
    assert without(longest, "notes") == without(shortest, "notes")
    assert without(longest, "duration") < without(shortest, "duration") < 1.0


def test_review_terms_add_up_under_duration_weighting():
    from evaluation import metrics, review
    pred = copy.deepcopy(GT)
    for n in pred.notes[::3]:
        n.start += 0.12
        n.pitch += 2
    del pred.notes[5]
    p = {"weighting": "duration", "pair_window": 1.0, "start_cap": 1.0, "end_cap": 1.0, "pitch_cap": 6.0,
         "weights": {"start": 1.0, "end": 1.0, "pitch": 1.0, "text": 1.0}}
    tr = review.terms(GT, pred, p)
    assert abs(tr["score"] - metrics.evaluate(GT, pred, {"note_score": p})["note_score"]) < 1e-12


def test_style_metrics_see_words_lines_and_octaves():
    from evaluation.metrics.style import style
    same = style(GT, GT)
    assert same["octave_agree"] == 1.0 and same["line_start_250"] == 1.0 and same["notes_per_word_ours"] == same["notes_per_word_chart"]
    late = copy.deepcopy(GT)
    for n in late.notes:
        n.start, n.end = n.start + 0.4, n.end + 0.4
    up = copy.deepcopy(GT)
    for k, n in enumerate(up.notes):
        n.pitch += 12 * (k % 2)                    # every other note an octave up: same pitch class
    s_late, s_up = style(GT, late), style(GT, up)
    assert s_late["lyrics_agreement"] < 0.9 and s_late["line_start_250"] < 0.5 <= s_late["line_start_500"]
    assert s_up["octave_agree"] < 0.75 and s_up["lyrics_agreement"] == 1.0


def test_golden_f1_where_both_mark_the_same_notes():
    from evaluation.metrics.style import style
    assert style(GT, GT)["golden_f1"] == 1.0
    ours, chart = copy.deepcopy(GT), copy.deepcopy(GT)
    for k in (2, 8):
        chart.notes[k].kind = "*"
    ours.notes[2].kind = "*"
    s = style(chart, ours)
    assert 0.5 < s["golden_f1"] < 1.0 and s["golden_share_chart"] == 2 / len(GT.notes)
    assert style(chart, GT)["golden_f1"] == 0.0


def test_reference_fit_finds_the_offset_and_flags_a_wrong_chart():
    import numpy as np

    from evaluation.metrics.steps import ULTRASTAR_C4_MIDI, oracle_pitch, reference_fit
    t = np.arange(0.0, GT.notes[-1].end + 2, 0.01)
    midi = np.full(t.size, np.nan)
    for n in GT.notes:
        if n.pitched:
            midi[(t >= n.start + 0.3) & (t < n.end + 0.3)] = n.pitch + ULTRASTAR_C4_MIDI + 0.2   # sung 0.3 s late
    voiced = ~np.isnan(midi)
    fit, off = reference_fit(GT, t, midi, voiced)
    assert fit > 0.95 and off == pytest.approx(300, abs=10)
    wrong = copy.deepcopy(GT)
    for n in wrong.notes:
        n.pitch += 5
    assert reference_fit(wrong, t, midi, voiced)[0] < 0.5
    assert oracle_pitch(GT, t - 0.3, midi, voiced) == 1.0             # with the timing undone


def test_objective_terms_are_one_for_the_chart_itself():
    import glob

    from evaluation import metrics
    p = plan_mod.load()
    for path in glob.glob(os.path.join(os.path.dirname(__file__), "fixtures", "*.txt")):
        g = usdx.read(path)
        if not g.notes:
            continue
        v = metrics.evaluate(g, g, p["metrics"])
        for k in p["objective"]["sum"]:
            assert v[k] == pytest.approx(1.0), (os.path.basename(path), k, v[k])


def test_mirrored_usdx_counts_our_golden_notes_double():
    from evaluation.metrics.frames import frame_metrics
    gt, ours = copy.deepcopy(GT), copy.deepcopy(GT)
    for n in ours.notes[:3]:
        n.pitch += 4                                   # three notes off by more than a semitone
    plain = frame_metrics(gt, ours)["usdx_medium_precision"]
    for n in ours.notes[:3]:
        n.kind = "*"
    assert frame_metrics(gt, ours)["usdx_medium_precision"] < plain    # the wrong notes now weigh double


def test_objective_naming_a_missing_metric_is_an_error():
    import pandas as pd
    with pytest.raises(KeyError):
        report.objective(pd.DataFrame({"usdx_medium": [0.5]}), {"sum": {"usdx_medium": 0.5, "words_sound": 0.5}})


def test_the_objective_drops_for_wrong_pitch_wrong_words_and_shifted_time():
    import pandas as pd
    p = plan_mod.load()

    def obj(edit):
        pred = edit(copy.deepcopy(GT))
        m = chart_metrics(GT, CHART, lambda s: s.notes.__setitem__(slice(None), pred.notes), params=p["metrics"])
        return float(report.objective(pd.DataFrame([m]), p["objective"]).iloc[0])

    def pitch(s):
        for n in s.notes[::2]:
            n.pitch += 3
        return s

    def words(s):
        for n in s.notes[::3]:
            n.text = "xyz" + n.text
        return s

    def late(s):
        for n in s.notes:
            n.start, n.end = n.start + 0.3, n.end + 0.3
        return s
    assert obj(lambda s: s) == pytest.approx(1.0)
    assert all(obj(f) < 0.99 for f in (pitch, words, late))


def test_only_the_part_the_game_plays_is_judged():
    """#START 154 s (SingStar's edit of a 6:40 album version): our notes before it are not extra notes."""
    from evaluation import metrics
    from evaluation.usdx import Note, Song, crop, played_window
    gt = Song("g", {"START": "154,0"}, [Note(":", 160.0 + k, 160.5 + k, 60, "la ", k == 0) for k in range(10)])
    ours = Song("o", {}, [Note(":", 10.0 + k, 10.5 + k, 60, "la ", k == 0) for k in range(10)] + gt.notes)
    assert played_window(gt) == (154.0, float("inf")) and played_window(ours) is None
    assert len(crop(ours, (154.0, float("inf"))).notes) == 10
    m = metrics.evaluate(gt, ours)
    assert m["voicing_precision"] > 0.99 and m["note_extra"] == 0
    assert played_window(Song("e", {"END": "217000"})) == (0.0, 217.0)


def test_hard_precision_mirrors_hard():
    """Our note time on a chart note with exactly its pitch class (the objective since 2026-12-10)."""
    from evaluation import metrics
    from evaluation.usdx import Note, Song
    gt = Song("g", {}, [Note(":", 1.0, 2.0, 0, "a ", True), Note(":", 2.0, 3.0, 2, "b ", False)])
    ours = Song("o", {}, [Note(":", 1.0, 2.0, 0, "a ", True), Note(":", 2.0, 3.0, 3, "b ", False),
                          Note(":", 4.0, 5.0, 0, "c ", False)])
    m = metrics.evaluate(gt, ours)
    assert abs(m["usdx_hard"] - 0.5) < 0.05 and abs(m["usdx_hard_precision"] - 1 / 3) < 0.05
    assert m["usdx_medium_precision"] > m["usdx_hard_precision"]
