"""Step metrics: intermediate artifacts against the chart, the same way the final chart is scored."""
from types import SimpleNamespace as NS

from evaluation import usdx
from evaluation.metrics import steps
from evaluation.store import Store


def _chart():
    s = usdx.Song(path="x.txt", headers={"LANGUAGE": "English"})
    s.notes = [usdx.Note(":", 0.0, 0.4, 12, "Hel", True), usdx.Note(":", 0.4, 0.9, 14, "lo ", False),
               usdx.Note(":", 1.0, 1.5, 16, "world ", False)]
    return s


def _syl(word, start, end, word_end):
    return NS(word=word, start=start, end=end, is_word_end=word_end, is_hyphen=False)


def test_words_syllables_pitch_and_notes_against_the_chart():
    gt = _chart()
    w = steps.measure("words", [NS(word="hello", start=0.0, end=0.9), NS(word="word", start=1.3, end=1.5)], gt)
    assert w["wer"] == 0.5 and w["word_acc"] == 0.5 and 0 < w["word_start_score"] < 1
    s = steps.measure("syllables", [_syl("Hel", 0.0, 0.4, False), _syl("lo", 0.4, 0.9, True), _syl("world", 1.0, 1.5, True)], gt)
    assert s["syllable_start_score"] == 1.0 and s["syllable_count_ratio"] == 1.0 and s["syllable_wer"] == 0.0
    times = [i / 100 for i in range(150)]
    freq = [261.63 * 2 ** ((12 if t < 0.4 else 14 if t < 0.9 else 16) / 12 - 1) for t in times]   # right chroma, other octave
    p = steps.measure("pitch", NS(times=times, frequencies=freq, confidence=[0.9] * 150), gt)
    assert p["pitch_acc"] > 0.9 and p["voicing_recall"] > 0.9
    notes = [NS(note="C4", start=0.0, end=0.4, word="Hel", line_start=True, kind=":"),
             NS(note="D4", start=0.4, end=0.9, word="lo ", line_start=False, kind=":"),
             NS(note="E4", start=1.0, end=1.5, word="world ", line_start=False, kind=":")]
    n = steps.measure("notes", notes, gt)
    assert abs(n["note_score"] - 1.0) < 1e-9 and set(n) <= set(steps.NOTE_KEEP)   # the writer's pitch convention
    assert steps.measure("tempo", 120.0, gt) == {}


def test_step_values_are_stored_and_read_back(tmp_path):
    st = Store(str(tmp_path))
    rows = [(0, "notes.from_pitch", "notes", "note_score", 0.7), (1, "notes.calibrate", "notes", "note_score", 0.72)]
    st.put_steps("s", "sha", "k", "v1", rows)
    st.put_steps("s", "sha", "k", "v1", rows[:1])                # once per key and metric version
    st.flush()
    again = Store(str(tmp_path))
    assert again.step_values("s", "sha", "k", "v1") == rows and again.step_values("s", "sha", "k", "v2") is None


def test_the_engine_measures_steps_on_request_and_reuses_them(tmp_path, monkeypatch):
    import os
    from evaluation import engine as eng_mod
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    chart = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    song = Song("Test - Song", chart)
    text = open(chart, encoding="utf-8").read()
    calls = []

    def fake_run(self, s, p, measure=False, cancelled=None):
        calls.append(measure)
        return text, ([(0, "notes.from_pitch", "notes", "note_score", 0.5)] if measure else []), []
    monkeypatch.setattr(eng_mod.Engine, "_run", fake_run)
    plain = eng_mod.Engine(plan, "cpu")
    job = eng_mod.Job(song, "current", [])
    assert plain._one(job).status == "computed" and calls == [False]          # no steps unless asked
    plain.store.flush()
    steps = eng_mod.Engine(plan, "cpu", steps=True)
    r = steps._one(job)
    assert r.status == "measured" and calls == [False, True]                  # the stored chart, its steps measured
    assert steps.store.step_values(song.name, song.gt_sha(), r.key, steps.mversion) == [(0, "notes.from_pitch", "notes", "note_score", 0.5)]
    assert steps._one(job).status == "stored" and len(calls) == 2              # measured once
    steps.store.flush()
    from evaluation.steps_report import summary
    s = summary(plan, [])
    assert s["songs"] == [song.name] and s["steps"][0]["metrics"]["note_score"]["mean"] == 0.5


def test_run_measures_what_each_step_wrote_and_survives_a_bad_artifact(tmp_path, monkeypatch):
    import os
    from evaluation import engine as eng_mod
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    from pipeline import core
    chart = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path), "work": str(tmp_path)}
    song = Song("Test - Song", chart)

    def fake_pipeline_run(self, ctx, store, observe=None, cancelled=None):
        observe("transcribe.whisper", {"words": [NS(word="x", start=0.0, end=0.1)], "language": "en"})
        observe("notes.from_pitch", {"notes": "not notes"})          # a broken artifact: logged, skipped
        observe("write.ultrastar", {"file.txt": chart})
        return {"file.txt": chart}
    monkeypatch.setattr(core.Pipeline, "run", fake_pipeline_run)
    monkeypatch.setattr("evaluation.songs.Song.gt_sha", lambda self: "sha")
    eng = eng_mod.Engine(plan, "cpu", steps=True)
    eng.gt(song).headers["AUDIO"] = os.path.basename(chart)
    text, rows, views = eng._run(song, eng.pipeline(song, []), measure=True)
    steps_seen = {(pos, step, art) for pos, step, art, _m, _v in rows}
    assert steps_seen == {(0, "transcribe.whisper", "words"), (2, "write.ultrastar", "file.txt")}
    assert [(v["step"], v["artifact"], v["data"]) for v in views] == [("transcribe.whisper", "words", [[0.0, 0.1, "x"]]),
                                                                      ("write.ultrastar", "file.txt", None)]
    assert any(m == "note_score" and abs(v - 1.0) < 1e-9 for _p, s, _a, m, v in rows if s == "write.ultrastar")


def test_a_step_effect_carries_its_noise():
    from evaluation.steps_report import half
    assert half([0.1]) is None
    h = half([0.10, 0.12, 0.08, 0.11])                       # t(0.975, 3) * sd / 2
    assert abs(h - 3.182 * 0.017078 / 2) < 1e-3


def test_a_fresh_job_runs_once_in_its_engine_before_the_store_answers(tmp_path, monkeypatch):
    """A reference compared with configurations that run now runs again: a stored chart may come from an
    older stage cache (expensive stages ignore module code), and the pairs would differ by that alone."""
    import os
    from evaluation import engine as eng_mod
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    chart = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    song = Song("Test - Song", chart)
    text = open(chart, encoding="utf-8").read()
    calls = []

    def fake_run(self, s, p, measure=False, cancelled=None):
        calls.append(1)
        return text, [], []
    monkeypatch.setattr(eng_mod.Engine, "_run", fake_run)
    first = eng_mod.Engine(plan, "cpu")
    job = eng_mod.Job(song, "current", [])
    assert first._one(job).status == "computed"
    first.store.flush()
    again = eng_mod.Engine(plan, "cpu")
    assert again.stored(job) and again._one(job).status == "stored" and len(calls) == 1
    fresh = eng_mod.Job(song, "current", [], fresh=True)
    assert again._one(fresh).status == "computed" and len(calls) == 2         # runs in this engine once
    assert again._one(fresh).status == "stored" and len(calls) == 2           # then the store answers
    again.store.flush()
    later = eng_mod.Engine(plan, "cpu")
    assert later._one(job).status == "stored" and len(later.store.charts) == 2   # the fresh row is the one read
