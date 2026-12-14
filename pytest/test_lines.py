"""The lines of every checkpoint: each line's loss adds up to the step's headline metric (evaluation.metrics.steps),
the views the engine stores are enough to draw them, and the page renders for every kind."""
import os
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evaluation import lines, usdx
from evaluation.metrics import steps as sm

CHART = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")


@pytest.fixture(scope="module")
def gt():
    return usdx.read(CHART)


def _loss(d):
    return sum(sum(ln["loss"].values()) for ln in d["lines"])


def _syllables(gt, rng):
    out = []
    for n in gt.notes:
        if rng.random() < .1:
            continue
        d = rng.gauss(0, .06)
        out.append(NS(start=n.start + d, end=n.end + d, word=n.text.strip(), is_word_end=n.text.endswith(" ")))
    out.append(NS(start=gt.notes[3].start + .5, end=gt.notes[3].start + .7, word="zz", is_word_end=True))
    return sorted(out, key=lambda s: s.start)


def _words(gt, rng, timed=True):
    out = []
    for w in lines._chart_words(gt):
        r = rng.random()
        if r < .1:
            continue
        t0 = gt.notes[w["ix"][0]].start if timed else None
        out.append(NS(word=w["w"] if r > .25 else w["w"] + "q", start=t0, end=None if t0 is None else t0 + .2))
        if rng.random() < .08:
            out.append(NS(word="extra", start=t0, end=None if t0 is None else t0 + .1))
    return out


def test_every_kind_adds_up_to_its_headline(gt):
    rng = random.Random(1)
    syl = _syllables(gt, rng)
    d = lines.song_data("syllables", gt, lines.view("syllables", syl))
    assert abs(d["score"] - sm.syllables_metrics(gt, syl, .1)["syllable_start_score"]) < 1e-3   # times kept to 0.1 ms
    assert abs(_loss(d) - 100 * (1 - d["score"])) < 1e-2
    for timed in (True, False):
        ws = _words(gt, rng, timed)
        d = lines.song_data("words", gt, lines.view("words", ws))
        assert abs(d["score"] - sm.words_metrics(gt, ws)["word_acc"]) < 1e-12 and abs(_loss(d) - 100 * (1 - d["score"])) < 1e-2
    plain = " ".join(w.word for w in ws)
    d = lines.song_data("lyrics", gt, lines.view("lyrics", [{"plain": ""}, {"plain": plain}]))     # the first with text
    assert abs(d["score"] - sm.lyrics_metrics(gt, [{"plain": plain}])["lyrics_acc"]) < 1e-12
    assert sum(len(t) for t in d["text"]) == len(lines._chart_words(gt)) + sum(c[1] for c in d["counts"] if c[0] == "extra")
    t = np.arange(0, gt.notes[-1].end + 1, 0.01)
    f, c = np.zeros_like(t), np.zeros_like(t)
    f[::5], c[::5] = 220.0, .9                       # voiced between the notes too: costs on the curve's side
    for n in gt.notes:
        sel = (t >= n.start) & (t < n.end)
        f[sel] = 440 * 2 ** ((n.pitch + 48 + rng.choice([0, 12, 1.2, -0.3]) - 69) / 12)
        c[sel] = np.where(np.arange(sel.sum()) % 7 == 0, .2, .9)
    pv = NS(times=t, frequencies=f, confidence=c)
    d = lines.song_data("pitch", gt, lines.view("pitch", pv))
    pm = sm.pitch_metrics(gt, pv)
    assert abs(d["score"] - pm["pitch_both"]) < 1e-9 and abs(_loss(d) - 100 * (1 - d["score"])) < 1e-2
    assert pm["pitch_both"] == (pm["pitch_acc"] + pm["pitch_precision"]) / 2 and any(ln["loss"]["extra"] > 0 for ln in d["lines"])
    import librosa
    notes = [NS(note=librosa.midi_to_note(n.pitch + 48 + rng.choice([0, 0, 1])), start=n.start + abs(rng.gauss(0, .03)), end=n.end,
                word=n.text, line_start=n.line_start, kind=n.kind) for n in gt.notes if rng.random() > .1]
    d = lines.song_data("notes", gt, lines.view("notes", notes))
    assert abs(d["score"] - sm.measure("notes", notes, gt)["note_score"]) < 1e-3
    assert abs(_loss(d) - 100 * (1 - d["score"])) < 1e-2


def test_a_perfect_artifact_loses_nothing_and_romanized_text_is_not_scored(gt):
    syl = [NS(start=n.start, end=n.end, word=n.text.strip(), is_word_end=False)
           for n in gt.notes if n.text.replace("~", "").strip() or n.pitched]
    assert lines.song_data("syllables", gt, lines.view("syllables", syl))["score"] == pytest.approx(1.0)
    d = lines.song_data("lyrics", gt, {"plain": " ".join(gt.words())})
    assert d["score"] == 1.0 and _loss(d) == 0
    rom = usdx.read(CHART)
    rom.headers["LANGUAGE"] = "Japanese (romanized)"
    d = lines.song_data("lyrics", rom, {"plain": "x"})
    assert d["score"] is None and _loss(d) == 0


@pytest.mark.parametrize("kind", ["words", "lyrics", "syllables", "pitch", "notes"])
def test_the_page_renders_for_every_kind_with_the_change_from_the_step_before(gt, kind):
    import json
    import re
    rng = random.Random(2)
    value = {"words": lambda: _words(gt, rng), "lyrics": lambda: [{"plain": " ".join(gt.words()[:-3])}],
             "syllables": lambda: _syllables(gt, rng),
             "pitch": lambda: NS(times=np.arange(0, 5, .01), frequencies=np.full(500, 330.0), confidence=np.full(500, .9)),
             "notes": lambda: [NS(note="C4", start=n.start, end=n.end, word=n.text, line_start=n.line_start, kind=":") for n in gt.notes]}[kind]
    d, b = lines.song_data(kind, gt, lines.view(kind, value())), lines.song_data(kind, gt, lines.view(kind, value()))
    html = lines.page(kind, [lines.section("A - B", kind, d, b, "x.before")], "t", "s", "x.before")
    blob = json.loads(re.search(r'class="song-data">(.*?)</script>', html, re.S).group(1))
    assert all("before" in ln for ln in blob["lines"]) and 'data-m="change"' in html and "Change from x.before" in html
    assert ('class="lyr"' in html) == (kind == "lyrics") and ('id="zoom"' in html) == (kind != "lyrics")


def test_build_draws_a_stored_measured_run(tmp_path, monkeypatch, gt):
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    from evaluation.store import Store
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    song = Song("Test - Song", CHART)
    monkeypatch.setattr("evaluation.songs.songs", lambda *a, **k: [song])
    st = Store(str(tmp_path))
    syl = [NS(start=n.start, end=n.end, word=n.text.strip(), is_word_end=False) for n in gt.notes]
    views = [{"position": 3, "step": "syllables.hyphenate", "artifact": "syllables", "data": lines.view("syllables", syl[:-5])},
             {"position": 5, "step": "syllables.split", "artifact": "syllables", "data": lines.view("syllables", syl)},
             {"position": 9, "step": "write.ultrastar", "artifact": "file.txt", "data": None}]
    from evaluation import metrics
    st.put_steps(song.name, song.gt_sha(), "k1", metrics.version(plan.get("metrics")), [(5, "syllables.split", "syllables", "syllable_start_score", 1.0)])
    st.put_views(song.name, song.gt_sha(), "k1", views)
    st.put(song.name, song.gt_sha(), "k1", "current", "[]", "cpu", open(CHART, encoding="utf-8").read(), 1.0, "v", {})
    st.flush()
    assert Store(str(tmp_path)).views(song.name, song.gt_sha(), "k1") == json_roundtrip(views)
    html = lines.build(plan, [], 5, "syllables.split")
    assert "syllables after syllables.split" in html and "Change from syllables.hyphenate" in html and "1 train songs" in html
    html = lines.build(plan, [], 9, "write.ultrastar")
    assert "file.txt after write.ultrastar" in html and ">100.0<" in html
    assert "No stored lines" in lines.build(plan, ["other=1"], 5, "syllables.split")


def json_roundtrip(x):
    import json
    return json.loads(json.dumps(x))


def test_a_songs_stored_runs_and_their_lines_need_no_measured_steps(tmp_path, monkeypatch, gt):
    import json
    from evaluation import metrics, song_runs
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    from evaluation.store import Store
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    plan["objective"] = {"sum": {"usdx_medium_f1": 1.0}}
    song = Song("Test - Song", CHART)
    monkeypatch.setattr("evaluation.songs.songs", lambda *a, **k: [song])
    version = metrics.version(plan.get("metrics"))
    text = open(CHART, encoding="utf-8").read()
    st = Store(str(tmp_path))
    st.put(song.name, song.gt_sha(), "aaaaaa01", "current", "[]", "cpu", text, 1.0, version, {"usdx_medium_f1": 0.5})
    st.put(song.name, song.gt_sha(), "aaaaaa02", "gaps_003", json.dumps(["notes.gaps.enabled=true"]), "cpu", text, 1.0,
           version, {"usdx_medium_f1": 0.45})
    syl = [NS(start=n.start, end=n.end, word=n.text.strip(), is_word_end=False) for n in gt.notes]
    st.put_views(song.name, song.gt_sha(), "aaaaaa01",
                 [{"position": 5, "step": "syllables.split", "artifact": "syllables", "data": lines.view("syllables", syl)},
                  {"position": 9, "step": "write.ultrastar", "artifact": "file.txt", "data": None}])
    st.flush()
    # an experiment report: per song and configuration its run, objective, gain over the reference
    rep = tmp_path / "reports" / "gaps_fresh" / "20261214-2028"
    rep.mkdir(parents=True)
    (rep / "jobs.csv").write_text("song,label,key,status,seconds,error\n"
                                  f"{song.name},current,aaaaaa01,computed,1,\n{song.name},gaps_003,aaaaaa02,computed,1,\n")
    plan["experiments"] = {**plan["experiments"], "gaps_fresh": {"reference": "current"}}
    r = song_runs.report_songs(plan, str(rep))
    assert r["reference"] == "current" and r["labels"] == ["current", "gaps_003"]
    cells = r["songs"][0]["cells"]
    assert cells["current"]["measured"] and not cells["gaps_003"]["measured"]
    assert abs(cells["gaps_003"]["gain"] + 0.05) < 1e-9 and cells["current"]["gain"] == 0
    # every stored run of the song, and the lines of one: its written chart without steps, a checkpoint with them
    runs = song_runs.song_runs(plan, song.name)["runs"]
    assert {x["key"] for x in runs} == {"aaaaaa01", "aaaaaa02"} and {x["label"] for x in runs} == {"current", "gaps_003"}
    assert [c["artifact"] for c in lines.checkpoints(plan, song.name, "aaaaaa02")] == ["file.txt"]
    assert [c["step"] for c in lines.checkpoints(plan, song.name, "aaaaaa01")] == ["syllables.split", "write"]
    html = lines.build_run(plan, song.name, "aaaaaa02")
    assert "file.txt after write" in html and "gaps_003 (notes.gaps.enabled=true)" in html
    assert "syllables after syllables.split" in lines.build_run(plan, song.name, "aaaaaa01", 5, "syllables.split")
    with pytest.raises(ValueError, match="not measured"):
        lines.build_run(plan, song.name, "aaaaaa02", 5, "syllables.split")
    with pytest.raises(ValueError, match="no stored run"):
        lines.build_run(plan, song.name, "ffffff99")
