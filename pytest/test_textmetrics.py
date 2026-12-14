"""Text metrics: the workspace metrics/text (parse, pair, grade steps; metrics; checks), the runner that only
feeds and records them, errors with their file and line, the lab, step values from the views."""
import os
import random
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evaluation import lines, textmetrics as tm, usdx
from evaluation.metrics import steps as sm

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")


@pytest.fixture(scope="module")
def gt():
    return usdx.read(CHART)


@pytest.fixture(scope="module")
def ws():
    return tm.load()


def plain(m, **kw):
    """The metric without the repeat steps (the fixture's lyrics are all la-la-la)."""
    from dataclasses import replace
    return replace(m, parse=[f for f in m.parse if getattr(f, "__name__", "") != "repeats"],
                   grade=[f for f in m.grade if getattr(f, "__name__", "") != "repeats"], **kw)


def _words(gt, rng, timed=False, shift=0.0):
    out = []
    for w in lines._chart_words(gt):
        r = rng.random()
        if r < .1:
            continue
        t0 = gt.notes[w["ix"][0]].start + shift + rng.gauss(0, .05) if timed else None
        out.append(NS(word=w["w"] if r > .25 else w["w"] + "q", start=t0, end=None if t0 is None else t0 + .2))
        if rng.random() < .08:
            out.append(NS(word="extra", start=t0, end=None if t0 is None else t0 + .1))
    return out


def test_the_workspace_loads_and_its_checks_hold(ws):
    assert {"words_wer", "words_text", "words_timing"} <= set(ws.metrics)
    res = tm.run_checks(ws)
    assert res and all(c["ok"] for c in res), res


def test_words_wer_is_the_built_in_word_accuracy(gt, ws):
    for seed in range(5):
        w = _words(gt, random.Random(seed))
        r = tm.run(ws.metrics["words_wer"], gt, "words", lines.view("words", w), root=ws.root)
        assert r.score == pytest.approx(sm.words_metrics(gt, w)["word_acc"], abs=1e-12)
        plain = " ".join(x.word for x in w)
        r = tm.run(ws.metrics["words_wer"], gt, "lyrics", {"plain": plain}, root=ws.root)
        assert r.score == pytest.approx(sm.lyrics_metrics(gt, [{"plain": plain}])["lyrics_acc"], abs=1e-12)


def test_text_ignores_time_and_timing_measures_only_matched_words(gt, ws):
    on_time = lines.view("words", _words(gt, random.Random(1), timed=True))
    late = lines.view("words", _words(gt, random.Random(1), timed=True, shift=3.0))
    a = tm.run(ws.metrics["words_text"], gt, "words", on_time, root=ws.root)
    b = tm.run(ws.metrics["words_text"], gt, "words", late, root=ws.root)
    assert a.score == pytest.approx(b.score) and list(a.pairs["category"]) == list(b.pairs["category"])
    s = b.pairs["shift"].dropna()
    assert len(s) and (abs(s - 3.0) < 0.3).mean() > 0.8          # every matched word knows its shift
    ta = tm.run(ws.metrics["words_timing"], gt, "words", on_time, root=ws.root)
    tb = tm.run(ws.metrics["words_timing"], gt, "words", late, root=ws.root)
    assert ta.score > 0.9 and tb.score < 0.3 and set(tb.pairs["category"]) <= {"late", "early", "in time", "not matched"}


def test_sounds_use_the_chart_language_and_never_cost_more_than_letters(gt, ws):
    w = _words(gt, random.Random(3), timed=True)
    r = tm.run(ws.metrics["words_sound"], gt, "words", lines.view("words", w), trace=True, root=ws.root)
    t = r.tokens
    assert t["ipa"].notna().mean() > 0.9, t.attrs                  # the chart's #LANGUAGE reached parse.phonemes
    assert {"chart_ipa", "ours_ipa"} <= set(r.pairs.columns)
    sound = tm.run(plain(ws.metrics["words_sound"]), gt, "words", lines.view("words", w), root=ws.root)
    letters = tm.run(plain(ws.metrics["words_text"]), gt, "words", lines.view("words", w), root=ws.root)
    assert sound.score >= letters.score - 1e-9


def test_both_directions_charge_missing_to_the_chart_and_extra_to_ours(gt, ws):
    perfect = [NS(word=w["w"], start=None, end=None) for w in lines._chart_words(gt)]
    n = len(perfect)
    one = plain(ws.metrics["words_text"], per="chart")
    both = plain(ws.metrics["words_text"], per="both")
    doubled = lines.view("words", perfect + perfect)          # every word once more: n extra
    half = lines.view("words", perfect[: n // 2])             # half the words missing
    assert tm.run(one, gt, "words", doubled).score == 0.0      # the chart alone: n extra cost n / n
    assert tm.run(both, gt, "words", doubled).score == pytest.approx(1 - 0.5 * n / (2 * n))
    r = tm.run(both, gt, "words", half)
    assert r.score == pytest.approx(1 - 0.5 * (n - n // 2) / n)   # ours are all right; the chart misses half
    assert sum(sum(x.values()) for x in tm.line_losses(r, len(lines._chart_lines(gt)[0]))) == pytest.approx(100 * (1 - r.score), abs=1e-6)


def test_the_trace_has_every_stage(gt, ws):
    r = tm.run(ws.metrics["words_timing"], gt, "words", lines.view("words", _words(gt, random.Random(2), True)), trace=True, root=ws.root)
    names = [s for s, _, _ in r.trace]
    assert names[0] == "inputs" and names[1] == "words" and names[2] == "clean" and names[3] == "in_order"
    assert [k for _, k, _ in r.trace] == ["tokens"] * 3 + ["pairs"] * 5 and names[-1] == "score"
    n = len(lines._chart_lines(gt)[0])
    assert sum(sum(x.values()) for x in tm.line_losses(r, n)) == pytest.approx(100 * (1 - r.score), abs=1e-6)


def _copy(tmp_path):
    d = tmp_path / "text"
    shutil.copytree(tm.WORKSPACE, d)
    return d


def test_errors_point_at_their_file_and_line(tmp_path, gt):
    d = _copy(tmp_path)
    files = tm.sources(str(d))
    bad = dict(files, **{"grade.py": files["grade.py"].replace("def shift(pairs, t):", "def shift(pairs, t)")})
    with pytest.raises(tm.MetricsError) as e:
        tm.load(str(d), bad)
    assert e.value.file == "grade.py" and bad["grade.py"].splitlines()[e.value.line - 1].startswith("def shift(pairs, t)")
    bad = dict(files, **{"grade.py": files["grade.py"].replace('"""The time shift of every pair', 'x = 1 / 0\n    """The time shift of every pair', 1)})
    w = tm.load(str(d), bad)
    with pytest.raises(tm.MetricsError) as e:
        tm.run(w.metrics["words_text"], gt, "words", lines.view("words", _words(gt, random.Random(3), True)), root=w.root)
    assert e.value.file == "grade.py" and "ZeroDivisionError" in str(e.value) and "shift" in str(e.value)
    bad = dict(files, **{"checks.py": files["checks.py"] + "\n\ndef check_fails():\n    assert 1 == 2\n"})
    res = tm.run_checks(tm.load(str(d), bad))
    f = next(c for c in res if c["name"] == "checks.check_fails")
    assert not f["ok"] and f["file"] == "checks.py" and bad["checks.py"].splitlines()[f["line"] - 1].strip() == "assert 1 == 2"
    with pytest.raises(tm.MetricsError, match="HEADLINE"):
        tm.load(str(d), dict(files, **{"metrics.py": files["metrics.py"].replace("HEADLINE = {}", 'HEADLINE = {"words": "nope"}')}))


def test_the_lines_page_draws_your_categories(gt, ws):
    data = lines.view("words", _words(gt, random.Random(3), timed=True))
    params = {"text": {"dir": tm.WORKSPACE}, "headline": {"words": "words_text"}}
    d = lines.song_data("words", gt, data, params)
    r = tm.run(ws.metrics["words_text"], gt, "words", data, root=ws.root)
    assert d["score"] == pytest.approx(r.score) and sum(sum(ln["loss"].values()) for ln in d["lines"]) == pytest.approx(100 * (1 - r.score), abs=1e-3)
    spec = lines.tm_spec("words_text", d["categories"])
    html = lines.page("words", [lines.section("A", "words", d, spec=spec)], "t", "s", spec=spec)
    assert all(f'data-m="{c}"' in html for c in d["categories"])


def test_step_values_from_the_views_equal_the_measured_ones(gt):
    import librosa

    from evaluation import restep
    rng = random.Random(4)
    syl = [NS(start=n.start + .01, end=n.end, word=n.text.strip(), is_word_end=n.text.endswith(" ")) for n in gt.notes]
    t = np.arange(0, 5, .01)
    pv = NS(times=t, frequencies=np.where(t < 3, 330.0, 0.0), confidence=np.where(t < 4, .9, .1))
    notes = [NS(note=librosa.midi_to_note(n.pitch + 48 + rng.choice([0, 1])), start=n.start, end=n.end, word=n.text,
                line_start=n.line_start, kind=n.kind) for n in gt.notes]
    params = tm.params_for()
    for art, val in [("words", _words(gt, rng, True)), ("syllables", syl), ("pitch", pv), ("notes", notes), ("lyrics", [{"plain": "la na"}])]:
        want = sm.measure(art, val, gt, params)
        got = sm.measure(art, restep.from_view(art, lines.view(art, val)), gt, params)
        assert want.keys() == got.keys()
        for k in want:
            assert got[k] == pytest.approx(want[k], abs=1e-3, nan_ok=True), (art, k)
    assert "words_text" in sm.measure("words", _words(gt, rng, True), gt, params)


def test_the_lab_tries_unsaved_files_on_a_stored_step_and_saves_them(tmp_path, monkeypatch, gt):
    from evaluation import lab, metrics, restep
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    from evaluation.store import Store
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    d = _copy(tmp_path)
    plan["metrics_path"] = str(d)
    song = Song("Test - Song", CHART)
    monkeypatch.setattr("evaluation.songs.songs", lambda *a, **k: [song])
    w = _words(gt, random.Random(5), timed=True)
    st = Store(str(tmp_path))
    st.put_steps(song.name, song.gt_sha(), "k1", metrics.version(plan["metrics"]), [(0, "transcribe.whisper", "words", "word_acc", 0.5)])
    st.put_views(song.name, song.gt_sha(), "k1", [{"position": 0, "step": "transcribe.whisper", "artifact": "words", "data": lines.view("words", w)}])
    st.put(song.name, song.gt_sha(), "k1", "current", "[]", "cpu", open(CHART, encoding="utf-8").read(), 1.0, "v", {})
    st.flush()
    files = tm.sources(str(d))
    out = lab.preview(plan, files, "words_wer", [], 0, "transcribe.whisper")
    s = out["songs"][0]
    assert out["kind"] == "words" and s["score"] == pytest.approx(s["builtin"]) and all(c["ok"] for c in out["checks"])
    stages = out["focus"]["stages"]
    assert stages[0]["stage"] == "inputs" and stages[-1]["kind"] == "pairs" and "category" in stages[-1]["columns"]
    edited = dict(files, **{"grade.py": files["grade.py"].replace("spelling_at=0.8", "spelling_at=0.5")})
    out2 = lab.preview(plan, edited, "words_text", [], 0, "transcribe.whisper")
    assert "error" not in out2
    assert "Measure it first" in lab.preview(plan, files, "words_wer", [], 3, "other.step")["error"]
    assert lab.preview(plan, files, "nope", [], 0, "transcribe.whisper")["file"] == "metrics.py"
    before = metrics.version(plan["metrics"])
    r = lab.save(plan, edited, tm.digest(files))
    assert r["metrics_version"] != before and tm.sources(str(d))["grade.py"] == edited["grade.py"]
    assert len(os.listdir(tmp_path / "plans")) == 1
    with pytest.raises(ValueError, match="changed since"):
        lab.save(plan, files, "stale")
    with pytest.raises(tm.MetricsError):
        lab.save(plan, dict(files, **{"pair.py": "def x(:\n"}), r["version"])
    with pytest.raises(ValueError, match="only .py"):
        lab.save(plan, {"../evil.py": "x"}, r["version"])
    assert restep.refresh(plan, []) == 1
    vals = {m for _p, _s, _a, m, _v in Store(str(tmp_path)).step_values(song.name, song.gt_sha(), "k1", metrics.version(plan["metrics"]))}
    assert {"words_wer", "words_text", "words_timing", "word_acc"} <= vals and restep.refresh(plan, []) == 0


def test_runs_merge_by_repetition_alone(gt, ws):
    chart = [x["w"] for x in lines._chart_words(gt)]
    w = [NS(word=x, start=None, end=None) for x in chart]
    w2 = [NS(word=x.word, start=None, end=None) for x in w for _ in range(2)]       # every word twice
    r = tm.run(ws.metrics["words_text"], gt, "words", lines.view("words", w2), trace=True, root=ws.root)
    ours = r.tokens[r.tokens["side"] == "ours"]
    assert (ours["repeat"] >= 2).all()                                   # found by repetition, no word list
    # ours has no lines: a run can span a chart line break ("la / la la"), leaving a chart "la" unpaired
    assert set(r.pairs["category"]) <= {"right", "repeats", "spelling", "missing"} and r.score > 0.95, r.score
    off = tm.run(plain(ws.metrics["words_text"]), gt, "words", lines.view("words", w2), root=ws.root)
    assert off.score < 0.9


def test_memo_on_disk_survives_a_new_process(tmp_path, monkeypatch):
    import subprocess
    import sys
    monkeypatch.setenv("ULTRASINGER_MEMO_DIR", str(tmp_path))
    mod = tmp_path / "slowmod.py"
    mod.write_text("from evaluation.textmetrics import memo\nCALLS = []\n\n@memo(disk=True, depends=('numpy',))\n"
                   "def f(a, b):\n    CALLS.append(1)\n    return [a, b * 2]\n", encoding="utf-8")
    code = ("import sys; sys.path[:0] = [sys.argv[1], 'src']; import slowmod; "
            "assert slowmod.f('x', 2) == ['x', 4] and slowmod.f('x', 2) == ['x', 4]; print(len(slowmod.CALLS))")
    runs = [subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=True).stdout.strip()
            for _ in range(2)]
    assert runs == ["1", "0"] and len(list(tmp_path.glob("*.sqlite"))) == 1


def test_syllable_views_with_a_placement_field_are_read(gt):
    """Syllables after segment.onto_notes carry a 5th field (their placement) in the step views."""
    four = [[n.start, n.end, n.text.strip(), n.text.endswith(" ")] for n in gt.notes[:6] if n.text]
    five = [row + ["note"] for row in four]
    a = tm.inputs(gt, "syllables", four)
    b = tm.inputs(gt, "syllables", five)
    assert a.equals(b)
