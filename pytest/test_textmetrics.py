"""Text metrics: parse steps and the cost-table alignment (metrics.yaml), the built-in word accuracy as a
special case, spelling variants and splits cheaper, your own steps, the lab, step values from the views."""
import os
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from evaluation import lines, textmetrics as tm, usdx
from evaluation.metrics import steps as sm

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def gt():
    return usdx.read(CHART)


@pytest.fixture(scope="module")
def defs():
    return tm.load(os.path.join(REPO, "metrics.yaml"))["text"]


def _words(gt, rng, timed=False):
    out = []
    for w in gt.words():
        r = rng.random()
        if r < .1:
            continue
        out.append(NS(word=w if r > .25 else w + "q", start=0.0 if timed else None, end=None))
        if rng.random() < .08:
            out.append(NS(word="extra", start=None, end=None))
    return out


def test_words_wer_is_the_built_in_word_accuracy(gt, defs):
    for seed in range(5):
        ws = _words(gt, random.Random(seed))
        r = tm.evaluate(defs["words_wer"], gt, "words", lines.view("words", ws))
        assert r.score == pytest.approx(sm.words_metrics(gt, ws)["word_acc"], abs=1e-12)
        plain = " ".join(w.word for w in ws)
        r = tm.evaluate(defs["words_wer"], gt, "lyrics", {"plain": plain})
        assert r.score == pytest.approx(sm.lyrics_metrics(gt, [{"plain": plain}])["lyrics_acc"], abs=1e-12)


def _one(text_ours, chart_words, d):
    ops, total = tm.align(chart_words, text_ours, d["cost"], d["near_at"], d["split_at"])
    return [o[0] for o in ops], total


def test_spelling_variants_and_splits_cost_less(defs):
    d = defs["words_lenient"]
    ops, total = _one(["mama", "mia"], ["mamma", "mia"], d)
    assert ops == ["near", "ok"] and total == pytest.approx(0.2)              # 1 - similarity 0.8
    ops, total = _one(["any", "more"], ["anymore"], d)
    assert ops == ["merge"] and total == pytest.approx(0.25)
    ops, total = _one(["anymore"], ["any", "more"], d)
    assert ops == ["split"] and total == pytest.approx(0.25)
    ops, _ = _one(["dog"], ["cat"], d)
    assert ops == ["changed"]
    w = defs["words_wer"]
    assert _one(["any", "more"], ["anymore"], w)[1] == 2 and _one(["mama"], ["mamma"], w)[1] == 1


def test_parse_steps(gt):
    T = tm.Tok
    syl = [T("Lie", syl=True, newline=True), T("be ", syl=True), T(" ~", syl=True), T(" ~e", syl=True), T("Ma-", syl=True),
           T("ma ", syl=True), T("Don’t", syl=True), T(" stop!", syl=True)]
    assert [t.text for t in tm.join_syllables(syl)] == ["Liebee", "Mama", "Don’t", "stop!"]
    assert [t.text for t in tm.join_syllables(syl, tilde="split", hyphen="split")] == ["Liebe", "eMa-", "ma", "Don’t", "stop!"]   # spaces alone decide
    toks = [T(x) for x in ["Don’t", "stop!", "gonna", "oh", "rock-n-roll"]]
    toks = tm.replace(tm.lowercase(tm.unicode_fold(toks)), map={"gonna": "going to"})
    assert [t.text for t in toks] == ["don't", "stop!", "going", "to", "oh", "rock-n-roll"]
    assert tm.drop_words(toks) == toks                                        # no built-in word list
    toks = tm.drop_words(tm.split_on(tm.strip_punctuation(toks, keep="'-"), chars="-"), words=["oh"])
    assert [t.text for t in toks] == ["don't", "stop", "going", "to", "rock", "n", "roll"]
    assert [t.text for t in tm.unicode_fold([T("Grüße")], accents=True, map={"ß": "ss"})] == ["Grusse"]
    assert [t.text for t in tm.regex([T("hey123")], pattern=r"\d+", repl="")] == ["hey"]


def test_check_refuses_what_it_cannot_run():
    ok = {"text": {"m": {"parse": ["lowercase"], "score": {"cost": {"near": 0.5}}}}, "headline": {"words": "m"}}
    out = tm.check(ok)
    assert out["text"]["m"]["parse"][0][0] == "join_syllables" and out["text"]["m"]["cost"]["near"] == 0.5
    for bad, msg in [({"text": {"m": {"parse": ["nope"]}}}, "no step"), ({"text": {"m": {"parse": [{"lowercase": {"x": 1}}]}}}, "no parameter"),
                     ({"text": {"m": {"checkpoints": ["pitch"]}}}, "checkpoints"), ({"text": {"m": {"score": {"cost": {"typo": 1}}}}}, "unknown costs"),
                     ({"text": {"M x": {}}}, "lower case"), ({"headline": {"words": "zz"}}, "no text metric"),
                     (yaml.safe_load("text:\n  m:\n    on: [words]\n"), "unknown keys")]:
        with pytest.raises(ValueError, match=msg):
            tm.check(bad)


def test_your_own_steps_are_loaded_and_their_errors_shown(tmp_path):
    p = tmp_path / "steps.py"
    p.write_text("from evaluation.textmetrics import step\n@step(n=2)\ndef firstn(toks, n=2):\n    '''Keep n letters.'''\n"
                 "    return [t.like(t.text[:n]) for t in toks]\n", encoding="utf-8")
    assert tm.load_custom(str(p)) is None and tm.STEPS["firstn"].custom
    assert tm.check({"text": {"m": {"parse": [{"firstn": {"n": 3}}]}}})["text"]["m"]["parse"][1] == ("firstn", {"n": 3})
    p.write_text("def broken(:\n", encoding="utf-8")
    os.utime(p, (1, 1))
    assert "SyntaxError" in tm.load_custom(str(p)) and "firstn" not in tm.STEPS
    tm.load_custom(str(tmp_path / "gone.py"))


def test_line_losses_add_up_and_the_lines_page_draws_a_text_headline(gt, defs):
    ws = _words(gt, random.Random(3))
    data = lines.view("words", ws)
    r = tm.evaluate(defs["words_lenient"], gt, "words", data)
    n = len(lines._chart_lines(gt)[0])
    assert sum(sum(x.values()) for x in tm.line_losses(r, n)) == pytest.approx(100 * (1 - r.score), abs=1e-6)
    params = {"text": defs, "headline": {"words": "words_lenient"}}
    d = lines.song_data("words", gt, data, params)
    assert d["score"] == pytest.approx(r.score) and sum(sum(ln["loss"].values()) for ln in d["lines"]) == pytest.approx(100 * (1 - r.score), abs=1e-3)
    html = lines.page("words", [lines.section("A", "words", d, spec=lines.tm_spec("words", "words_lenient"))], "t", "s",
                      spec=lines.tm_spec("words", "words_lenient"))
    assert 'data-m="near"' in html and "Split/merge" in html
    d = lines.song_data("lyrics", gt, {"plain": " ".join(w.word for w in ws)}, {**params, "headline": {"lyrics": "words_lenient"}})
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
    params = {"text": tm.load(os.path.join(REPO, "metrics.yaml"))["text"]}
    for art, val in [("words", ws), ("syllables", syl), ("pitch", pv), ("notes", notes), ("lyrics", [{"plain": "la na"}])]:
        want = sm.measure(art, val, gt, params)
        got = sm.measure(art, restep.from_view(art, lines.view(art, val)), gt, params)
        assert want.keys() == got.keys()
        for k in want:
            assert got[k] == pytest.approx(want[k], abs=1e-3, nan_ok=True), (art, k)
    views = [{"position": 0, "step": "a", "artifact": "notes", "data": lines.view("notes", notes)},
             {"position": 1, "step": "w", "artifact": "file.txt", "data": None}]
    rows = restep.rows(views, gt, open(CHART, encoding="utf-8").read(), params)
    assert {(r[1], r[2]) for r in rows} == {("a", "notes"), ("w", "file.txt")}
    assert next(v for p, s, a, m, v in rows if a == "file.txt" and m == "note_score") == pytest.approx(1.0)


def test_the_lab_tries_a_metric_on_a_stored_step_and_saves_it(tmp_path, monkeypatch, gt):
    from evaluation import lab, metrics
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    from evaluation.store import Store
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    plan["metrics_path"] = str(tmp_path / "metrics.yaml")
    text = open(os.path.join(REPO, "metrics.yaml"), encoding="utf-8").read()
    song = Song("Test - Song", CHART)
    monkeypatch.setattr("evaluation.songs.songs", lambda *a, **k: [song])
    ws = _words(gt, random.Random(5), timed=True)
    st = Store(str(tmp_path))
    st.put_steps(song.name, song.gt_sha(), "k1", metrics.version(plan["metrics"]), [(0, "transcribe.whisper", "words", "word_acc", 0.5)])
    st.put_views(song.name, song.gt_sha(), "k1", [{"position": 0, "step": "transcribe.whisper", "artifact": "words", "data": lines.view("words", ws)}])
    st.put(song.name, song.gt_sha(), "k1", "current", "[]", "cpu", open(CHART, encoding="utf-8").read(), 1.0, "v", {})
    st.flush()
    d = lab.preview(plan, text, "words_lenient", [], 0, "transcribe.whisper")
    s = d["songs"][0]
    assert d["kind"] == "words" and s["builtin"] == pytest.approx(sm.words_metrics(gt, ws)["word_acc"]) and s["score"] >= s["builtin"]
    f = d["focus"]
    assert f["stages"][0]["step"] == "join_syllables" and f["align"] and f["timed"]
    assert lab.preview(plan, text, "nope", [], 0, "transcribe.whisper")["error"].startswith("no text metric")
    assert "no step" in lab.preview(plan, text.replace("- lowercase", "- lowercasee"), "words_lenient", [], 0, "transcribe.whisper")["error"]
    assert "Measure it first" in lab.preview(plan, text, "words_lenient", [], 3, "other.step")["error"]
    # saving: checked, versioned, a backup, the plan's metrics (and so the metric version) change
    before = metrics.version(plan["metrics"])
    r = lab.save(plan, text.replace("headline: {}", "headline: {words: words_lenient}"), "")
    assert plan["metrics"]["headline"] == {"words": "words_lenient"} and r["metrics_version"] != before
    with pytest.raises(ValueError, match="changed since"):
        lab.save(plan, text, "stale")
    with pytest.raises(ValueError):
        lab.save(plan, "text: {m: {parse: [nope]}}", r["version"])
    assert not (tmp_path / "plans").exists()                              # the first save had nothing to back up
    lab.save(plan, text.replace("split_at: 0.9", "split_at: 0.95"), r["version"])
    assert len(os.listdir(tmp_path / "plans")) == 1
    # the step values follow without a run
    from evaluation import restep
    assert restep.refresh(plan, []) == 1
    vals = dict((m, v) for _p, _s, _a, m, v in Store(str(tmp_path)).step_values(song.name, song.gt_sha(), "k1", metrics.version(plan["metrics"])))
    assert "words_lenient" in vals and "word_acc" in vals and restep.refresh(plan, []) == 0
