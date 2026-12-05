"""Text metrics written in Python (text_metrics.py): your categories and costs; the built-in word accuracy
as a special case; helpers; errors with their line; the lab; step values from the views."""
import os
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evaluation import lines, textmetrics as tm, usdx
from evaluation.metrics import steps as sm

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def gt():
    return usdx.read(CHART)


@pytest.fixture(scope="module")
def found():
    return tm.compile_text(tm.TEMPLATE)[0]


def _words(gt, rng, timed=False):
    out = []
    for w in lines._chart_words(gt):
        r = rng.random()
        if r < .1:
            continue
        t0 = gt.notes[w["ix"][0]].start + rng.gauss(0, .05) if timed else None
        out.append(NS(word=w["w"] if r > .25 else w["w"] + "q", start=t0, end=None if t0 is None else t0 + .2))
        if rng.random() < .08:
            out.append(NS(word="extra", start=t0, end=None if t0 is None else t0 + .1))
    return out


def test_the_shipped_file_is_the_template_and_words_wer_is_the_built_in(gt, found):
    assert open(os.path.join(REPO, "text_metrics.py"), encoding="utf-8").read() == tm.TEMPLATE
    for seed in range(5):
        ws = _words(gt, random.Random(seed))
        r = tm.evaluate(found["words_wer"], gt, "words", lines.view("words", ws))
        assert r.score == pytest.approx(sm.words_metrics(gt, ws)["word_acc"], abs=1e-12)
        plain = " ".join(w.word for w in ws)
        r = tm.evaluate(found["words_wer"], gt, "lyrics", {"plain": plain})
        assert r.score == pytest.approx(sm.lyrics_metrics(gt, [{"plain": plain}])["lyrics_acc"], abs=1e-12)
        assert set(r.categories) <= {"right", "changed", "missing", "extra"}


def test_your_own_categories_and_denominator(gt):
    code = '''from evaluation.textmetrics import *
HEADLINE = {"words": "mine"}
@metric(checkpoints="words", per="longer")
def mine(chart, ours):
    chart, ours = normalize(words(chart)), normalize(words(ours))
    out = []
    for p in pair_in_order(chart, ours, cost=lambda c, o: 0 if same(c, o) else (0.3 if similarity(c, o) > 0.7 else 1),
                           join=lambda cs, os: 0.1 if same(cs, os) else None):
        if not p.ours:
            out.append(judge("not sung", 1, chart=p.chart))
        elif not p.chart:
            out.append(judge("added", 0.5, ours=p.ours))
        elif len(p.chart) + len(p.ours) > 2:
            out.append(judge("split", 0.1, p.chart, p.ours, note="joined"))
        elif same(p):
            out.append(judge("right", 0, p.chart, p.ours))
        else:
            out.append(judge("spelling" if similarity(p) > 0.7 else "other word", p.cost, p.chart, p.ours))
    return out
'''
    found, head = tm.compile_text(code)
    assert head == {"words": "mine"} and found["mine"].checkpoints == ("words",)
    cw = [w["w"] for w in lines._chart_words(gt)]
    r = tm.evaluate(found["mine"], gt, "words", [[None, None, w] for w in ["".join(cw[:2]).lower()] + cw[2:10] + cw[11:] + ["zzz"]])
    assert {"split", "not sung", "added", "right"} <= set(r.categories)
    assert r.denom == max(len({id(t) for j in r.judgements for t in j.chart}), len({id(t) for j in r.judgements for t in j.ours}))
    assert r.score == pytest.approx(max(0, 1 - sum(j.cost for j in r.judgements) / r.denom))


def test_pairing_helpers():
    T = tm.Tok
    c = [T("a", 0.0, 0.4), T("b", 1.0, 1.4), T("c", 2.0, 2.4)]
    o = [T("a", 0.1, 0.5), T("x", 1.9, 2.3), T("y", 5.0, 5.2)]
    ps = tm.pair_by_time(c, o, within=0.5)
    assert [([t.text for t in p.chart], [t.text for t in p.ours]) for p in ps] == [(["a"], ["a"]), (["b"], []), (["c"], ["x"]), ([], ["y"])]
    ps = tm.pair_by_time(c, o, by="overlap")
    assert sum(1 for p in ps if p.chart and p.ours) == 2
    with pytest.raises(ValueError, match="needs times"):
        tm.pair_by_time(c, [T("a")])
    ps = tm.pair_in_order([T("any"), T("more")], [T("anymore")], join=lambda cs, os: 0.25 if tm.same(cs, os) else None)
    assert len(ps) == 1 and ps[0].cost == 0.25
    assert tm.similarity("mamma", "mama") == pytest.approx(0.8) and tm.gap(c[0], o[0]) == pytest.approx(0.1)
    assert tm.overlap(c[0], o[0]) == pytest.approx(0.3)


def test_join_syllables_and_cleaning():
    T = tm.Tok
    syl = [T("Lie", syl=True, newline=True), T("be ", syl=True), T(" ~", syl=True), T(" ~e", syl=True), T("Ma-", syl=True),
           T("ma ", syl=True), T("Don’t", syl=True), T(" stop!", syl=True)]
    assert [t.text for t in tm.words(syl)] == ["Liebee", "Mama", "Don’t", "stop!"]
    assert [t.text for t in tm.words(syl, tilde="split", hyphen="split")] == ["Liebe", "eMa-", "ma", "Don’t", "stop!"]
    assert [t.text for t in tm.normalize(tm.words(syl))] == ["liebee", "mama", "don't", "stop"]
    assert [t.text for t in tm.replace([T("gonna")], map={"gonna": "going to"})] == ["going", "to"]
    assert tm.drop_words([T("oh")]) == [T("oh")] and tm.drop_words([T("oh")], words=["oh"]) == []


def test_errors_point_at_their_line(gt):
    with pytest.raises(tm.MetricsError) as e:
        tm.compile_text("from evaluation.textmetrics import *\n\ndef broken(:\n")
    assert e.value.line == 3
    with pytest.raises(tm.MetricsError, match="HEADLINE"):
        tm.compile_text("from evaluation.textmetrics import *\nHEADLINE = {'words': 'nope'}\n")
    found, _ = tm.compile_text("from evaluation.textmetrics import *\n@metric()\ndef m(chart, ours):\n    x = 1\n    return [1 / 0]\n")
    with pytest.raises(tm.MetricsError) as e:
        tm.evaluate(found["m"], gt, "words", [])
    assert e.value.line == 5 and "ZeroDivisionError" in str(e.value)
    found, _ = tm.compile_text("from evaluation.textmetrics import *\n@metric()\ndef m(chart, ours):\n    return ['x']\n")
    with pytest.raises(tm.MetricsError, match="judge"):
        tm.evaluate(found["m"], gt, "words", [])


def test_line_losses_and_the_lines_page_with_your_categories(gt, found):
    ws = _words(gt, random.Random(3), timed=True)
    data = lines.view("words", ws)
    r = tm.evaluate(found["words_by_time"], gt, "words", data)
    n = len(lines._chart_lines(gt)[0])
    assert sum(sum(x.values()) for x in tm.line_losses(r, n)) == pytest.approx(100 * (1 - r.score), abs=1e-6)
    params = {"text": {"file": os.path.join(REPO, "text_metrics.py")}, "headline": {"words": "words_by_time"}}
    d = lines.song_data("words", gt, data, params)
    assert d["score"] == pytest.approx(r.score) and sum(sum(ln["loss"].values()) for ln in d["lines"]) == pytest.approx(100 * (1 - r.score), abs=1e-3)
    spec = lines.tm_spec("words_by_time", d["categories"])
    html = lines.page("words", [lines.section("A", "words", d, spec=spec)], "t", "s", spec=spec)
    assert all(f'data-m="{c}"' in html for c in d["categories"])
    d = lines.song_data("lyrics", gt, {"plain": " ".join(w.word for w in ws)}, {**params, "headline": {"lyrics": "words_wer"}})
    assert sum(len(t) for t in d["text"]) >= len(lines._chart_words(gt))


def test_step_values_from_the_views_equal_the_measured_ones(gt):
    import librosa

    from evaluation import restep
    rng = random.Random(4)
    syl = [NS(start=n.start + .01, end=n.end, word=n.text.strip(), is_word_end=n.text.endswith(" ")) for n in gt.notes]
    t = np.arange(0, 5, .01)
    pv = NS(times=t, frequencies=np.where(t < 3, 330.0, 0.0), confidence=np.where(t < 4, .9, .1))
    notes = [NS(note=librosa.midi_to_note(n.pitch + 48 + rng.choice([0, 1])), start=n.start, end=n.end, word=n.text,
                line_start=n.line_start, kind=n.kind) for n in gt.notes]
    ws = _words(gt, rng, timed=True)
    params = tm.params_for(os.path.join(REPO, "text_metrics.py"))
    for art, val in [("words", ws), ("syllables", syl), ("pitch", pv), ("notes", notes), ("lyrics", [{"plain": "la na"}])]:
        want = sm.measure(art, val, gt, params)
        got = sm.measure(art, restep.from_view(art, lines.view(art, val)), gt, params)
        assert want.keys() == got.keys()
        for k in want:
            assert got[k] == pytest.approx(want[k], abs=1e-3, nan_ok=True), (art, k)
    assert "words_wer" in sm.measure("words", ws, gt, params)
    views = [{"position": 0, "step": "a", "artifact": "notes", "data": lines.view("notes", notes)},
             {"position": 1, "step": "w", "artifact": "file.txt", "data": None}]
    rows = restep.rows(views, gt, open(CHART, encoding="utf-8").read(), params)
    assert {(r[1], r[2]) for r in rows} == {("a", "notes"), ("w", "file.txt")}


def test_the_lab_tries_your_code_on_a_stored_step_and_saves_it(tmp_path, monkeypatch, gt):
    from evaluation import lab, metrics, restep
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    from evaluation.store import Store
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    plan["metrics_path"] = str(tmp_path / "text_metrics.py")
    (tmp_path / "text_metrics.py").write_text(tm.TEMPLATE, encoding="utf-8")
    song = Song("Test - Song", CHART)
    monkeypatch.setattr("evaluation.songs.songs", lambda *a, **k: [song])
    ws = _words(gt, random.Random(5), timed=True)
    st = Store(str(tmp_path))
    st.put_steps(song.name, song.gt_sha(), "k1", metrics.version(plan["metrics"]), [(0, "transcribe.whisper", "words", "word_acc", 0.5)])
    st.put_views(song.name, song.gt_sha(), "k1", [{"position": 0, "step": "transcribe.whisper", "artifact": "words", "data": lines.view("words", ws)}])
    st.put(song.name, song.gt_sha(), "k1", "current", "[]", "cpu", open(CHART, encoding="utf-8").read(), 1.0, "v", {})
    st.flush()
    code = tm.TEMPLATE.replace('"""An example to rewrite', 'print("hello from", len(chart))\n    """An example to rewrite')
    d = lab.preview(plan, tm.TEMPLATE, "words_wer", [], 0, "transcribe.whisper")
    s = d["songs"][0]
    assert d["kind"] == "words" and s["score"] == pytest.approx(sm.words_metrics(gt, ws)["word_acc"]) and s["builtin"] == pytest.approx(s["score"])
    f = d["focus"]
    assert f["judgements"] and f["chart_in"] and f["timed"]
    d = lab.preview(plan, code.replace("def words_by_time(chart, ours):\n    print", "def words_by_time(chart, ours):\n    print"), "words_by_time", [], 0, "transcribe.whisper")
    assert "error" not in d
    bad = tm.TEMPLATE.replace("chart = normalize(words(chart))\n    ours = normalize(words(ours))\n    out = []\n    for p in pair_by_time",
                              "chart = normalize(words(chart))\n    ours = normalize(words(ours))\n    out = undefined_name\n    for p in pair_by_time")
    d = lab.preview(plan, bad, "words_by_time", [], 0, "transcribe.whisper")
    assert "NameError" in d["error"] and bad.splitlines()[d["line"] - 1].strip() == "out = undefined_name"
    assert lab.preview(plan, tm.TEMPLATE, "nope", [], 0, "transcribe.whisper")["error"].startswith("no @metric")
    assert "Measure it first" in lab.preview(plan, tm.TEMPLATE, "words_wer", [], 3, "other.step")["error"]
    before = metrics.version(plan["metrics"])
    r = lab.save(plan, tm.TEMPLATE.replace("HEADLINE = {}", 'HEADLINE = {"words": "words_by_time"}'), lab.file_version(tm.TEMPLATE))
    assert plan["metrics"]["headline"] == {"words": "words_by_time"} and r["metrics_version"] != before
    assert len(os.listdir(tmp_path / "plans")) == 1
    with pytest.raises(ValueError, match="changed since"):
        lab.save(plan, tm.TEMPLATE, "stale")
    with pytest.raises(tm.MetricsError):
        lab.save(plan, "def x(:\n", r["version"])
    assert restep.refresh(plan, []) == 1                   # the step values follow without a run
    vals = {m for _p, _s, _a, m, _v in Store(str(tmp_path)).step_values(song.name, song.gt_sha(), "k1", metrics.version(plan["metrics"]))}
    assert {"words_wer", "words_by_time", "word_acc"} <= vals and restep.refresh(plan, []) == 0
