"""Evaluation library: results store, reports, experiment expansion, song selection."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")]

from evaluation import report  # noqa: E402
from evaluation.experiments import configs  # noqa: E402
from evaluation import plan as plan_mod  # noqa: E402
from evaluation.songs import Catalog, Song, songs, split, subset, voices  # noqa: E402
from evaluation.store import Store  # noqa: E402

PLAN = plan_mod.load()


def test_store_roundtrip_and_lookup(tmp_path):
    s = Store(str(tmp_path), flush_every=1)
    s.put("A", "g1", "k1", "cur", "[]", "cpu", "chart A", 1.0, "m1", {"x": 0.5, "y": 1})
    s.put("A", "g1", "k1", "cur", "[]", "cpu", "chart A", 1.0, "m1", {"x": 0.9})   # same key: kept once
    s.flush()
    r = Store(str(tmp_path))
    assert r.chart("A", "g1", "k1") == "chart A"
    assert r.metric_values("A", "g1", "k1", "m1") == {"x": 0.5, "y": 1.0}
    assert r.metric_values("A", "g1", "k1", "m2") is None        # other metrics code: recompute from chart
    assert r.chart("A", "g2", "k1") is None                      # other reference chart
    assert len(r.charts) == 1 and len(r.metrics) == 2


def test_objective_formula():
    spec = {"sum": {"a": 1.0, "b": 0.5}, "multiply": {"c": 0.5}}
    w = pd.DataFrame({"a": [0.2, 0.4], "b": [0.4, np.nan], "c": [0.8, np.nan]})
    assert np.allclose(report.objective(w, spec).to_numpy(), [(0.2 + 0.2) * (0.5 + 0.5 * 0.8), 0.4])


def test_paired_and_noise_reports():
    rows = []
    rng = np.random.default_rng(1)
    for i in range(20):
        base = rng.uniform(0.2, 0.4)
        rows += [(f"s{i}", "ref", base), (f"s{i}", "better", base + 0.05)]
        rows += [(f"s{i}", f"g seed {k}", base + rng.normal(0, 0.01)) for k in range(3)]
    w = pd.DataFrame(rows, columns=["song", "label", "objective"])
    text = report.paired(w, "ref", ["objective"], 500, 0)
    assert "+0.0500" in text
    _, m = report.noise(w, {"g": ["g seed 0", "g seed 1", "g seed 2"]})
    assert 0.001 < m["g"]["sd"] < 0.005 and m["g"]["changed"] == 20


def test_experiment_expansion_uses_declared_seeds():
    labels = configs(PLAN, {"configs": {"cur": []}, "sweeps": {"notes.calibrate.offset": [0.0, -0.05]},
                           "replicates": {"engines": ["segment.game"], "seeds": [0, 1]}})
    assert labels["cur"] == [] and labels["notes.calibrate.offset=-0.05"] == ["notes.calibrate.offset=-0.05"]
    assert labels["segment.game seed 1"] == ["segment.game.seed=1"]
    with pytest.raises(ValueError, match="chaos"):
        configs(PLAN, {"replicates": {"engines": ["notes.merge"], "seeds": [0, 1]}})


def _cat(n_artists=40, editions=("E1", "E2", "E3"), burned=()):
    songs_ = []
    for i in range(n_artists):
        for k in range(1 + i % 3):
            songs_.append((Song(f"Artist{i} - Song{k}", f"/x/{i}/{k}.txt"), editions[i % len(editions)]))
    songs_.append((Song("Artist1 feat. Artist2 - Duet", "/x/d.txt"), "E1"))
    return Catalog(tuple(songs_), (), frozenset(burned))


def test_split_keeps_voices_together_is_stratified_and_seeded():
    cat = _cat()
    fr = {"train": 0.6, "holdout": 0.2, "test": 0.2}
    a, b = split(cat, fr, 7), split(cat, fr, 7)
    assert a == b                                              # seeded: same split
    side = {}
    for k, v in a.items():
        for s, _ in v:
            for voice in voices(s.name):
                assert side.setdefault(voice, k) == k, voice    # a voice never in two splits
    for e in ("E1", "E2", "E3"):                                # every edition in every split
        assert all(any(ed == e for _, ed in v) for v in a.values()), e
    assert split(cat, fr, 8) != a


def test_burned_songs_never_go_to_test():
    burned = {f"Artist{i} - Song0" for i in range(0, 40, 2)}
    parts = split(_cat(burned=burned), {"train": 0.6, "holdout": 0.2, "test": 0.2}, 3)
    assert not any(s.name in burned for s, _ in parts["test"])


def test_subset_is_stratified_and_nested():
    pool = [(Song(f"s{i}", "t"), "E1" if i < 20 else "E2") for i in range(30)]
    small, big = subset(pool, 6, 0), subset(pool, 12, 0)
    assert set(s.name for s in small) <= set(s.name for s in big)
    assert sum(int(s.name[1:]) < 20 for s in small) == 4      # 2/3 from E1
    assert len(subset(pool, "all", 0)) == 30


def test_subset_spreads_languages_first_then_editions():
    pool = [(Song(f"de{i}", "t", language="German"), "DE1" if i < 12 else "DE2") for i in range(18)] \
        + [(Song(f"en{i}", "t", language="English"), "EN1") for i in range(12)]
    for seed in range(5):
        three = [s.name for s in subset(pool, 3, seed)]
        assert sum(n.startswith("en") for n in three) in (1, 2)                 # 12 of 30 English: never none
        ten = subset(pool, 10, seed)
        assert sum(s.language == "English" for s in ten) == 4
        de = [s for s in ten if s.language == "German"]
        assert sum(int(s.name[2:]) < 12 for s in de) == 4                       # 2/3 of the German from DE1
        assert set(three) <= {s.name for s in ten}


def test_protected_split_needs_explicit_permission():
    with pytest.raises(PermissionError):
        songs(PLAN, {"split": PLAN["songs"]["protected"][0]})


def test_every_experiment_is_well_formed():
    for name, spec in PLAN["experiments"].items():
        assert spec["songs"]["split"] in list(PLAN["songs"]["split"]) + ["hard"], name
        assert configs(PLAN, spec, resolve=False), name
        assert set(spec["report"]) <= {"summary", "paired", "noise"}, name
        if "paired" in spec["report"]:
            assert spec["reference"] in configs(PLAN, spec, resolve=False), name


def test_small_editions_still_fill_every_split():
    cat = Catalog(tuple((Song(f"A{i} - S", "t"), f"E{i}") for i in range(10)), (), frozenset())
    parts = split(cat, {"train": 0.5, "holdout": 0.5}, 0)
    assert len(parts["train"]) == len(parts["holdout"]) == 5


def test_burned_songs_can_be_left_out_of_a_selection(monkeypatch, tmp_path):
    import evaluation.songs as S
    burned = {f"Artist{i} - Song0" for i in range(0, 40, 2)}
    monkeypatch.setattr(S, "catalog", lambda path: _cat(burned=burned))
    plan = {"songs": {"catalog": "x", "labels": str(tmp_path / "labels.yaml"), "seed": 3,
                      "split": {"train": 0.6, "holdout": 0.2, "test": 0.2}, "protected": []}}
    hold = S.songs(plan, {"split": "holdout", "burned": "exclude"})
    assert hold and not any(s.name in burned for s in hold)
    assert len(S.songs(plan, {"split": "holdout"})) > len(hold)               # the catalog's burned list seeded the labels



def test_one_run_at_a_time_and_a_dead_runs_lock_is_taken_over(tmp_path):
    import json
    import pytest
    from evaluation import jobs
    with jobs.lock(str(tmp_path), ["exp", "noise"]):
        held = json.loads((tmp_path / "run.lock").read_text())
        assert held["command"] == ["exp", "noise"]
    assert not (tmp_path / "run.lock").exists()
    (tmp_path / "run.lock").write_text(json.dumps({"pid": 1, "command": ["tune"], "started": "x"}))
    with pytest.raises(SystemExit, match="another run is active"):      # pid 1 is alive
        with jobs.lock(str(tmp_path), ["exp", "noise"]):
            pass
    (tmp_path / "run.lock").write_text(json.dumps({"pid": 2 ** 22 + 12345, "command": ["tune"], "started": "x"}))
    with jobs.lock(str(tmp_path), ["exp", "noise"]):                   # dead pid: taken over
        pass


def test_error_summary_finds_the_inner_exception_of_a_worker_traceback():
    from evaluation.engine import error_summary
    text = ("Traceback (most recent call last):\n  File x\nRuntimeError: transcribe.whisper failed in its worker:\n"
            "Traceback (most recent call last):\n  File y\ntorch.OutOfMemoryError: CUDA out of memory\n\n")
    assert error_summary(text) == "torch.OutOfMemoryError: CUDA out of memory"
    assert error_summary("") == "(no message)"


def test_report_by_group_shows_paired_differences_per_subgroup():
    import pandas as pd
    from evaluation import report
    w = pd.DataFrame([{"song": s, "label": lb, "objective": v} for s, lb, v in
                      [("a", "ref", 0.5), ("a", "new", 0.6), ("b", "ref", 0.4), ("b", "new", 0.4),
                       ("c", "ref", 0.3), ("c", "new", 0.2)]])
    text = report.by_group(w, {"a": "German", "b": "German", "c": "English"}, "language", "ref", 200, 0)
    assert "| German | 2 | 0.4500 | +0.0500" in text and "| English | 1 | 0.3000 | -0.1000" in text


def test_follow_returns_when_the_run_has_finished(tmp_path):
    import io
    import json
    import subprocess
    import sys
    from evaluation import jobs
    (tmp_path / "runs").mkdir()
    log = tmp_path / "runs" / "20261201-000000-exp-x.log"
    log.write_text("line 1\n")
    proc = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(0.5); open({str(log)!r}, 'a').write('done\\n')"])
    (tmp_path / "run.lock").write_text(json.dumps({"pid": proc.pid, "command": ["exp", "x"], "started": "now",
                                                   "log": str(log)}))
    out = io.StringIO()
    assert jobs.follow(str(tmp_path), poll=0.05, out=out) == 0
    proc.wait()
    assert "line 1" in out.getvalue() and "done" in out.getvalue() and "run finished" in out.getvalue()


def test_every_evaluation_command_parses_and_follow_runs(tmp_path, monkeypatch):
    import cli
    from evaluation import jobs
    for argv in (["exp", "noise"], ["tune", "--list"], ["adopt", "x.yaml"], ["follow"],
                 ["cache", "--older-than-hours", "1"], ["check"]):
        assert cli.parser().parse_args(argv).plan, argv
    seen = []
    monkeypatch.setattr(jobs, "follow", lambda results: seen.append(results) or 0)
    assert cli.main(["follow"]) == 0 and seen


def test_a_long_run_logs_in_line_format_and_keeps_a_status_file(tmp_path, monkeypatch):
    import json
    import logging

    import cli
    from evaluation import jobs
    from evaluation import plan as plan_mod
    from pipeline import bars

    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    monkeypatch.setattr(plan_mod, "load", lambda *a, **k: plan)

    def fake(a, p):
        bars.run("exp fake", total=2, done=1, detail="half")
        logging.getLogger("ultrasinger.engine").info("a job")
        logging.getLogger("ultrasinger.engine").warning("a warning\nwith detail")
        raise RuntimeError("boom")
    monkeypatch.setattr(cli, "_evaluation", fake)
    assert cli.main(["exp", "fake"]) == 1                   # a crash is logged, not raised
    assert not os.environ.get(jobs.RUN_LOG_ENV)
    log = jobs.latest_log(str(tmp_path))
    text = open(log, encoding="utf-8").read()
    heads = [ln for ln in text.splitlines() if jobs._HEAD.match(ln)]
    assert any(" INFO    ultrasinger.engine: a job" in ln for ln in heads)
    assert any(" ERROR   ultrasinger: us exp fake failed" in ln for ln in heads)
    assert "RuntimeError: boom" in text                     # the traceback follows its record
    status = json.load(open(bars.status_path(log), encoding="utf-8"))
    assert status["finished"] and status["run"]["title"] == "exp fake" and status["run"]["done"] == 1
    assert not bars.active()


def test_follow_shows_reports_in_full_and_problems_in_one_line():
    from evaluation.jobs import Records
    r = Records()
    t = "2026-12-01T19:51:00.123+01:00"
    out = r.feed(f"{t} INFO    ultrasinger.engine: [1/2] computed\n"
                 f"{t} WARNING ultrasinger.stage.x: FALLBACK: something\n"
                 f"{t} ERROR   ultrasinger.engine: job failed: KeyError\nTraceback (most recent call last):\n  x\n"
                 f"{t} INFO    ultrasinger.report: # Experiment\n\n| a | b |\n"
                 f"{t} INFO    ultrasinger.engine: half a li")
    assert out == ["warning: FALLBACK: something", "error: job failed: KeyError (details in the log)"]
    assert r.feed("ne\n") == ["# Experiment\n\n| a | b |"]
    assert r.flush() == []


def test_review_terms_split_the_loss_exactly_and_the_page_renders():
    from evaluation import metrics, review, usdx

    def song(notes):
        s = usdx.Song(path="x.txt", headers={"LANGUAGE": "English"})
        s.notes = [usdx.Note(":", a, b, p, t, line_start=ls) for a, b, p, t, ls in notes]
        return s
    gt = song([(0.0, 0.4, 0, "la", True), (0.5, 0.9, 2, "di", False), (2.0, 2.5, 4, "da", True),
               (3.0, 3.2, 5, "lost", False)])
    pred = song([(0.05, 0.45, 12, "la", True), (0.6, 1.0, 3, "do", False), (2.1, 2.4, 4, "da", True),
                 (5.0, 5.3, 0, "new", False)])
    tr = review.terms(gt, pred)
    assert abs(tr["score"] - metrics.note_score(gt, pred)["note_score"]) < 1e-12
    assert (tr["pairs"], tr["missing"], tr["extra"]) == (3, 1, 1)
    assert tr["totals"]["missing"] == tr["totals"]["extra"] == 1 / 8
    assert tr["notes"][0]["loss"]["pitch"] == 0.0                       # an octave is free
    assert [len(x) for x in tr["lines"]] == [2, 2] and len(tr["line_extras"][1]) == 1
    html = review.page([review.song_section("A - B", gt, pred)], "test")
    assert html.startswith("<!DOCTYPE html>") and "missing" in html and "<svg" in html and "C5" not in html.split("<h2>")[0]


def test_rescore_reads_stored_charts_under_each_metric_variant(tmp_path, monkeypatch):
    from evaluation import engine as eng_mod, metrics, rescore
    from evaluation import plan as plan_mod
    from evaluation.songs import Song
    chart = os.path.join(os.path.dirname(__file__), "fixtures", "golden_tail.txt")
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    plan["experiments"] = {"t": {"songs": {"split": "train", "n": 1}, "configs": {"a": [], "b": ["notes.merge.slides=true"]},
                                 "reference": "a", "report": ["paired"]}}
    plan["metric_variants"] = {"no_text": {"note_score": {"weights": {"text": 0.0}}},
                               "old": {"objective": {"sum": {"note_score": 1.0}}}}         # a variant's own objective
    song = Song("Test - Song", chart)
    monkeypatch.setattr("evaluation.songs.songs", lambda *a, **k: [song])
    e = eng_mod.Engine(plan, "cpu")
    with open(chart, encoding="utf-8") as f:
        text = f.read()
    for ov in ([], ["notes.merge.slides=true"]):                 # the reference itself as both charts
        e.store.put(song.name, song.gt_sha(), e.key(e.pipeline(song, ov)), "x", "[]", "cpu", text, 1.0, "old", {})
    e.store.flush()
    path = rescore.run(plan, "t", "cpu", workers=1)
    out = open(path, encoding="utf-8").read()
    assert "| a | 1.0000 (1) | 1.0000 (1) | 1.0000 (1) |" in out and "no_text" in out and "never made" in out
    assert rescore.objectives(plan)["old"] == {"sum": {"note_score": 1.0}}
    assert metrics.version(rescore.variants(plan)["old"]) == metrics.version(plan["metrics"])   # same values, read once
    again = rescore.run(plan, "t", "cpu", workers=1)           # second time: from the store
    assert os.path.exists(again)
    assert metrics.version(plan["metrics"]) != metrics.version(rescore.variants(plan)["no_text"])


def test_review_page_is_one_zoomable_timeline_per_song():
    import json as _json
    import re as _re
    from evaluation import review, usdx

    def song(notes):
        s = usdx.Song(path="x.txt", headers={"LANGUAGE": "English"})
        s.notes = [usdx.Note(":", a, b, p, t, line_start=ls) for a, b, p, t, ls in notes]
        return s
    gt = song([(0.0, 0.4, 0, "la", True), (0.5, 0.9, 2, "di", False), (2.0, 2.5, 4, "</da", True)])
    pred = song([(0.05, 0.45, 12, "la", True), (0.6, 1.0, 9, "do", False), (5.0, 5.3, 0, "new", False)])
    html = review.page([review.song_section("A - B", gt, pred)], "test")
    blob = _re.search(r'<script type="application/json" class="song-data">(.*?)</script>', html, _re.S).group(1)
    d = _json.loads(blob)                                           # "</" in a syllable does not end the script
    assert [ln["words"] for ln in d["lines"]] == ["ladi", "</da"]
    assert d["notes"][0]["o"][2] == 0                               # ours drawn in the chart's octave (12 -> 0)
    assert d["notes"][1]["dom"] == "pitch" and d["notes"][2]["o"] is None and len(d["extras"]) == 1
    assert abs(sum(sum(ln["loss"].values()) for ln in d["lines"]) - (100 - 100 * review.terms(gt, pred)["score"])) < 1e-3
    assert 'id="zoom"' in html and "drawTimeline" in html and ".chart {" in html   # assets inlined: one file, offline


def test_a_configuration_can_be_the_latest_tuning_result_of_a_group(tmp_path):
    import yaml

    from evaluation import experiments
    from evaluation.tuning import latest_candidate
    plan = {"evaluation": {"results": str(tmp_path)}, "tuning": {"groups": [{"name": "G"}, {"name": "H"}]}}
    for stamp, group, ov in (("20261201-100000", "G", ["a.x=1"]), ("20261202-100000", "G", ["a.x=2"]),
                             ("20261203-100000", "H", ["b.y=1"])):
        d = tmp_path / "tuning" / stamp
        d.mkdir(parents=True)
        (d / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ov, "evidence": {"groups": [{"name": group}]}}))
    assert latest_candidate(str(tmp_path), "G") == ["a.x=2"]
    quick = tmp_path / "tuning" / "20261204-100000"
    quick.mkdir()
    (quick / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ["a.x=9"], "max_trials": 5,
                                                          "evidence": {"groups": [{"name": "G"}]}}))
    assert latest_candidate(str(tmp_path), "G") == ["a.x=2"]                    # a --trials check is skipped
    spec = {"configs": {"cur": [], "g": {"candidate": "G"}}}
    assert experiments.configs(plan, spec) == {"cur": [], "g": ["a.x=2"]}
    assert experiments.configs(plan, spec, resolve=False) == {"cur": [], "g": []}
    with pytest.raises(ValueError):
        experiments.configs(plan, {"configs": {"x": {"candidate": "nope"}}}, resolve=False)
    with pytest.raises(SystemExit):
        latest_candidate(str(tmp_path), "unrun")


def test_skip_leaves_out_the_songs_a_smaller_run_used():
    pool = [(Song(f"s{i:02d}", "t", language="English" if i % 3 else "German"), "E1" if i % 2 else "E2") for i in range(40)]
    first = {s.name for s in subset(pool, 15, 0)}
    rest = {s.name for s in subset(pool, 15, 0, skip=15)}
    assert len(rest) == 15 and not first & rest
    with pytest.raises(ValueError):
        subset(pool, 30, 0, skip=15)


def test_an_experiment_fails_when_nothing_can_be_compared(tmp_path, monkeypatch):
    """A configuration failing on every song is reported (an extra not installed); the reference failing
    everywhere, or every job failing, is an error (the queue must not count it as done)."""
    from types import SimpleNamespace as NS

    from evaluation import experiments as ex
    from evaluation import plan as plan_mod
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    songs = [NS(name="a", edition="x"), NS(name="b", edition="x")]
    monkeypatch.setattr(ex, "select", lambda *a, **k: songs)
    dead = set()

    class Eng:
        def __init__(self, *a, **k):
            pass

        def evaluate(self, jobs, stop=None):
            return [NS(job=j, key="k", seconds=1.0, status="failed" if j.label in dead else "computed",
                       error="ImportError: backend espeak" if j.label in dead else None,
                       values=None if j.label in dead else {"note_score": 0.5, "usdx_medium": 0.5,
                                                            "usdx_medium_precision": 0.5, "usdx_hard": 0.5, "usdx_hard_precision": 0.5, "usdx_medium_f1": 0.5, "usdx_hard_f1": 0.5, "words_sound": 0.5})
                    for j in jobs]

        def gt(self, s):
            return NS(language="en")

        def stored(self, j):
            return False
    monkeypatch.setattr(ex, "Engine", Eng)
    dead.add("rosvot")
    ex.run(plan, "engines", "cpu", only=["rosvot"])                         # reported, no error
    dead.add("current")
    with pytest.raises(RuntimeError, match="every job failed"):
        ex.run(plan, "engines", "cpu", only=["rosvot"])
    dead.discard("rosvot")
    with pytest.raises(RuntimeError, match="reference 'current' failed on every song"):
        ex.run(plan, "engines", "cpu", only=["rosvot"])


def test_a_configuration_can_take_a_groups_pick_even_when_it_was_not_adopted(tmp_path):
    """Tuned against tuned: a module's best settings count even when the guard stopped their adoption
    (the comparison on unseen songs decides). Older results without a recorded pick: from report.md."""
    import yaml

    from evaluation import experiments
    from evaluation.tuning import latest_candidate
    plan = {"evaluation": {"results": str(tmp_path)}, "tuning": {"groups": [{"name": "R (x)"}, {"name": "G"}]}}
    new = tmp_path / "tuning" / "20261208-100000"
    new.mkdir(parents=True)
    (new / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ["m=r"], "evidence": {"groups": [
        {"name": "R (x)", "adopted": [], "pick": ["m=r", "t=0.5"]}]}}))
    assert latest_candidate(str(tmp_path), "R (x)") == ["m=r"]                     # adopted: nothing
    assert latest_candidate(str(tmp_path), "R (x)", pick=True) == ["m=r", "t=0.5"]
    spec = {"configs": {"r": {"candidate": "R (x)", "pick": True}}}
    assert experiments.configs(plan, spec) == {"r": ["m=r", "t=0.5"]}
    with pytest.raises(ValueError):
        experiments.configs(plan, {"configs": {"r": {"candidate": "R (x)", "pick": "yes"}}}, resolve=False)
    old = tmp_path / "tuning" / "20261207-100000"
    old.mkdir()
    (old / "candidate.yaml").write_text(yaml.safe_dump({"overrides": [], "evidence": {"groups": [{"name": "G"}]}}))
    (old / "report.md").write_text("# Tuning\n\n## G\n\nguard note_score significantly worse: not adopted\n"
                                   "base 0.6; best 0.7 ['t=0.5']; pick 0.7 ['t=0.5', 'e=true']\n"
                                   "gain +0.1000 -> not adopted (guard)\n\n## Holdout\n")
    assert latest_candidate(str(tmp_path), "G", pick=True) == ["t=0.5", "e=true"]
    (old / "report.md").write_text("# Tuning\n\n## G\n\nbase 0.6; best 0.5 ['t=0.9']; pick 0.5 ['t=0.9']\n"
                                   "gain -0.1000 -> not adopted (gain within the threshold)\n")
    assert latest_candidate(str(tmp_path), "G", pick=True) == []                  # worse than the base: none


def test_an_experiment_stops_a_configuration_significantly_worse_than_its_reference(tmp_path, monkeypatch):
    """evaluation.early_stop: the reference runs first on every song; a configuration whose paired interval
    falls below 0 stops, its remaining songs do not run, and the summary says so."""
    from types import SimpleNamespace as NS

    from evaluation import experiments as ex
    from evaluation import plan as plan_mod
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    songs = [NS(name=f"s{i:02d}", edition="x") for i in range(12)]
    monkeypatch.setattr(ex, "select", lambda *a, **k: songs)
    ran: list = []

    class Eng:
        def __init__(self, *a, **k):
            pass

        def evaluate(self, jobs, stop=None):
            stopped, out = set(), []
            for j in sorted(jobs, key=lambda j: j.label != "current"):     # references first, like the engine
                if j.label in stopped:
                    continue
                i = int(j.song.name[1:])
                v = 0.5 + (0.01 if i % 2 else -0.01) - (0.1 if j.label == "rosvot" else 0.0)
                r = NS(job=j, key="k", seconds=1.0, status="computed", error=None,
                       values={"note_score": v, "usdx_medium": v, "usdx_medium_precision": v, "usdx_hard": v, "usdx_hard_precision": v, "usdx_medium_f1": v, "usdx_hard_f1": v, "words_sound": v})
                out.append(r)
                ran.append(j.label)
                stopped |= set(stop(r)) if stop else set()
            return out

        def gt(self, s):
            return NS(language="en")

        def stored(self, j):
            return False
    monkeypatch.setattr(ex, "Engine", Eng)
    out = ex.run(plan, "engines", "cpu", only=["rosvot"])
    text = open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    assert ran.count("current") == 12 and ran.count("rosvot") == 5
    assert "## Stopped early" in text and "rosvot: after 5 of 12 songs" in text


def test_an_experiment_builds_on_the_working_best_and_promotes_its_winner(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from evaluation import best
    from evaluation import experiments as ex
    from evaluation import plan as plan_mod
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    plan["experiments"]["engines"] = {**plan["experiments"]["engines"], "promote": True}
    best.add(plan, "earlier", ["notes.merge.slides=true"])
    songs = [NS(name=f"s{i:02d}", edition="x") for i in range(8)]
    monkeypatch.setattr(ex, "select", lambda *a, **k: songs)
    seen: list = []

    class Eng:
        def __init__(self, *a, **k):
            pass

        def evaluate(self, jobs, stop=None):
            out = []
            for j in jobs:
                seen.append(j.overrides)
                i = int(j.song.name[1:])
                v = 0.5 + (0.01 if i % 2 else -0.01) + (0.05 if j.label == "rosvot" else 0.0)
                out.append(NS(job=j, key="k", seconds=1.0, status="computed", error=None,
                              values={"note_score": 0.6 + (0.01 if i % 2 else -0.01), "usdx_medium": v,
                                      "usdx_medium_precision": v, "usdx_hard": v, "usdx_hard_precision": v, "usdx_medium_f1": v, "usdx_hard_f1": v, "words_sound": v}))
            return out

        def gt(self, s):
            return NS(language="en")

        def stored(self, j):
            return False
    monkeypatch.setattr(ex, "Engine", Eng)
    out = ex.run(plan, "engines", "cpu", only=["rosvot"])
    text = open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    assert all(ov[0] == "notes.merge.slides=true" for ov in seen)
    assert "## Working best" in text and "added rosvot" in text
    import json
    gains = json.load(open(os.path.join(out, "gains.json"), encoding="utf-8"))
    assert gains["reference"] == "current" and gains["configs"]["rosvot"]["gain"] == pytest.approx(0.05)
    assert gains["configs"]["rosvot"]["complete"] and not gains["reduced"]
    assert best.entries(plan)[-1]["source"] == "exp engines rosvot"
    ex.run(plan, "engines", "cpu", only=["rosvot"], use_best=False)
    assert len(best.entries(plan)) == 2                      # --no-best writes nothing


def test_an_experiment_runs_everything_again_where_anything_runs(tmp_path, monkeypatch):
    """Pairs share one stage cache: every configuration is fresh on songs where any one is not stored;
    where everything is stored nothing reruns."""
    from types import SimpleNamespace as NS

    from evaluation import experiments as ex
    from evaluation import plan as plan_mod
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    songs = [NS(name=f"s{i:02d}", edition="x") for i in range(4)]
    monkeypatch.setattr(ex, "select", lambda *a, **k: songs)
    fresh: dict = {}

    class Eng:
        def __init__(self, *a, **k):
            pass

        def stored(self, j):
            return j.song.name in ("s00", "s01") or (j.song.name == "s02" and j.label == "current")

        def evaluate(self, jobs, stop=None):
            fresh.update({(j.song.name, j.label): j.fresh for j in jobs})
            v = {"note_score": 0.5, "usdx_medium": 0.5, "usdx_medium_precision": 0.5, "usdx_hard": 0.5, "usdx_hard_precision": 0.5, "usdx_medium_f1": 0.5, "usdx_hard_f1": 0.5, "words_sound": 0.5}
            return [NS(job=j, key="k", seconds=1.0, status="computed", error=None, values=v) for j in jobs]

        def gt(self, s):
            return NS(language="en")
    monkeypatch.setattr(ex, "Engine", Eng)
    ex.run(plan, "engines", "cpu", only=["rosvot"])
    assert [fresh[(s, "current")] for s in ("s00", "s01", "s02", "s03")] == [False, False, True, True]
    assert [fresh[(s, "rosvot")] for s in ("s00", "s01", "s02", "s03")] == [False, False, True, True]


def test_us_best_add_candidate_adds_only_what_the_working_best_lacks(tmp_path):
    import yaml

    from evaluation import best
    plan = {"evaluation": {"results": str(tmp_path)}}
    best.add(plan, "earlier", ["a.x=1", "b.y=2"])
    c = tmp_path / "tuning" / "20261210-020600"
    c.mkdir(parents=True)
    (c / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ["a.x=1", "b.y=2", "b.y=3", "c.z=true"],
                                                      "evidence": {"holdout_gain": 0.01, "holdout_ci": [-0.01, 0.03]}}))
    e = best.add_candidate(plan, str(c / "candidate.yaml"), "provisional")
    assert e["overrides"] == ["b.y=3", "c.z=true"] and e["source"] == "candidate 20261210-020600 (by hand)"
    assert best.add_candidate(plan, str(c / "candidate.yaml")) is None             # nothing new now
    (c / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ["d=1"], "max_trials": 5}))
    with pytest.raises(SystemExit):
        best.add_candidate(plan, str(c / "candidate.yaml"))
    n = tmp_path / "tuning" / "20261211-200933"                  # a --no-promote run: adopted nothing, a pick
    n.mkdir(parents=True)
    (n / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ["a.x=1"], "evidence": {"groups": [
        {"name": "end trim (joint)", "pick": ["a.x=1", "t.enabled=true", "t.share=0.3"]}]}}))
    assert best.add_candidate(plan, str(n / "candidate.yaml")) is None
    e = best.add_candidate(plan, str(n / "candidate.yaml"), "confirmed", pick="end trim (joint)")
    assert e["overrides"] == ["t.enabled=true", "t.share=0.3"]
    with pytest.raises(SystemExit):
        best.add_candidate(plan, str(n / "candidate.yaml"), pick="no such group")
    st = tmp_path / "tuning" / "20261213-022748"                 # its base repeats a setting changed since: not undone
    st.mkdir(parents=True)
    best.add(plan, "by hand", ["s.v=2"])
    (st / "candidate.yaml").write_text(yaml.safe_dump({"overrides": ["s.v=1", "n.x=5"], "evidence": {"groups": [
        {"name": "length", "adopted": ["n.x=5"], "pick": ["s.v=1", "n.x=5"]}]}}))
    e = best.add_candidate(plan, str(st / "candidate.yaml"))
    assert e["overrides"] == ["n.x=5"] and "s.v=2" in best.overrides(plan)


def test_chart_diff_puts_each_configurations_notes_under_the_reference_line_they_start_in():
    from evaluation import chart_diff as cd
    from evaluation.usdx import Note, Song

    def song(notes):
        return Song("x", notes=[Note(":", a, b, 60, t, ls) for a, b, t, ls in notes])
    gt = song([(1.0, 1.4, "Hel", True), (1.4, 2.0, "lo ", False), (3.0, 3.5, "world ", True)])
    a = song([(0.8, 1.5, "Hel", True), (1.5, 2.2, "lo world ", False)])
    b = song([(1.0, 1.4, "Hel", True), (1.4, 2.0, "lo ", False), (2.9, 3.6, "world ", False)])
    rs = cd.rows(gt, {"a": a, "b": b})
    assert [cd.text(r["by"]["a"]) for r in rs] == ["Hel|[lo world ]", ""]
    assert [cd.text(r["by"]["b"]) for r in rs] == ["Hel|lo ", "world "]           # 2.9: nearer line 2 (rows split at 2.5)
    t = cd.write_text({"Song": (gt, {"a": a, "b": b})})
    assert "a: 2 notes, 1 with two words" in t and "* 0:01.0" in t
    assert 'class="two">lo world' in cd.write_html({"Song": (gt, {"a": a, "b": b})}, "t")


def test_cross_fitting_gives_each_song_the_model_trained_without_its_fold(tmp_path, monkeypatch):
    """{fold} in a model path becomes the song's fold; a retrained model file is a new evaluation key."""
    from types import SimpleNamespace as NS

    import cli
    from evaluation import engine as eng_mod
    from evaluation import plan as plan_mod
    from evaluation.songs import fold_of, fold_path
    assert fold_path("/m/segmentation.pt", 1) == "/m/segmentation.fold1.pt"
    names = [f"Artist - Song {i}" for i in range(40)]
    assert {fold_of(n, 2) for n in names} == {0, 1} and fold_of(names[0], 2) == fold_of(names[0], 2)
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path), "gt_language": False}
    e = eng_mod.Engine(plan, "cpu")
    model = tmp_path / "pc.fold{fold}.npz"
    ov = ["notes.pitch_context.enabled=true", f"notes.pitch_context.model={model}"]
    by = {}
    for n in names[:6]:
        p = e.pipeline(NS(name=n), ov)
        st = next(s for s in p.stages if s.name == "notes.pitch_context")
        by[n] = st.params.model
        assert st.params.model == str(tmp_path / f"pc.fold{fold_of(n, 2)}.npz")
    song = NS(name=names[0])
    k0 = e.key(e.pipeline(song, ov))
    f = tmp_path / f"pc.fold{fold_of(names[0], 2)}.npz"
    f.write_bytes(b"one")
    k1 = e.key(e.pipeline(song, ov))
    f.write_bytes(b"other model")
    assert len({k0, k1, e.key(e.pipeline(song, ov))}) == 3
    monkeypatch.setattr("evaluation.songs.songs", lambda plan, sel, **k: [NS(name=n) for n in names])
    jobs = cli._folds(plan, "/m/pc.npz", True)
    assert [p for p, _ in jobs] == ["/m/pc.npz", "/m/pc.fold0.npz", "/m/pc.fold1.npz"] and jobs[0][1] is None
    assert jobs[1][1] | jobs[2][1] == set(names) and not jobs[1][1] & jobs[2][1]
    assert all(fold_of(n, 2) == 0 for n in jobs[1][1])


def test_the_audit_finds_a_chart_covering_part_of_the_audio_and_long_stretches_we_miss():
    from evaluation import audit
    from evaluation.usdx import Note, Song

    def song(spans):
        return Song("x", notes=[Note(":", a, a + 0.4, 60, "la ", False) for s, e in spans for a in
                                [s + 0.5 * k for k in range(int((e - s) / 0.5))]])
    ref = song([(100, 160)])                        # the chart sings from 100 s on
    ours = song([(0, 60), (100, 120), (140, 160)])  # we sing the whole song, and miss 120-140
    c = audit.coverage(ref, ours, audio_s=200)
    assert 0.55 < c["ours_outside"] < 0.65 and 0.3 < c["chart_missed"] < 0.36 and c["longest_missed"] >= 19
    assert abs(c["audio_cover"] - 0.3) < 0.01
    ok = audit.coverage(ref, ref)
    assert ok["ours_outside"] == 0 and ok["chart_missed"] == 0


def test_a_low_fit_is_explained_by_another_key_and_start_or_left_to_the_voice():
    import numpy as np

    from evaluation import audit
    from evaluation.usdx import Note, Song
    rng = np.random.default_rng(1)
    pitches = rng.integers(0, 12, 60)
    ref = Song("r", notes=[Note(":", 2.0 + k, 2.8 + k, int(p), "la ", k == 0) for k, p in enumerate(pitches)])
    t = np.arange(0, 70, 0.01)
    m = np.full(t.size, np.nan)
    for k, p in enumerate(pitches):                  # sung 2 semitones higher and 5 s later (another version)
        sel = (t >= 7.0 + k) & (t < 7.8 + k)
        m[sel] = p + 62
    f, semis, off = audit.wide_fit(ref, t, m, 20.0)
    assert f > 0.95 and semis == 2 and abs(off - 5.0) < 0.06
    p = dict(audit.DEFAULTS)
    assert audit.diagnose(0.2, (f, semis, off), 0.3, p).startswith("exclude: fits")
    assert audit.diagnose(0.2, (0.3, 0, 0.0), 0.8, p).startswith("hard")
    assert audit.diagnose(0.2, (0.3, 0, 0.0), 0.3, p).startswith("exclude: no shift")
    assert audit.diagnose(0.7, None, None, p) == ""


def test_the_audit_flags_a_chart_our_notes_sit_off_in_every_run(tmp_path, monkeypatch):
    import pandas as pd

    from evaluation import audit, labels, steps_report
    from evaluation.songs import Song
    chart = "#TITLE:{t}\n#ARTIST:A\n#BPM:300\n#GAP:0\n" + "".join(f": {8 * k} 6 0 la\n" for k in range(40)) + "E\n"
    songs = []
    for name in ("A - Late", "A - Fine"):
        d = tmp_path / name
        d.mkdir()
        (d / "s.txt").write_text(chart.format(t=name), encoding="utf-8")
        songs.append(Song(name, str(d / "s.txt")))
    late, fine = songs
    monkeypatch.setattr(labels, "current", lambda plan: (type("C", (), {"songs": [(s, "E") for s in songs], "hard": [],
                                                                            "excluded": []})(),
                                                         {"songs": {s.name: {"split": "train"} for s in songs}}))
    ours = chart.format(t="x")
    tables = {"charts": [(s.name, s.gt_sha(), ours, "2026-12-14 10:00:00") for s in songs],
              "metrics": [(late.name, late.gt_sha(), "best_offset_ms", v) for v in (640.0, 620.0, 660.0)]
                         + [(fine.name, fine.gt_sha(), "best_offset_ms", v) for v in (20.0, -20.0, 0.0)]}
    monkeypatch.setattr(steps_report, "_table", lambda root, t, cols: pd.DataFrame(tables.get(t, []), columns=cols)
                        if t in tables else pd.DataFrame(columns=cols))
    path, rows = audit.run({"evaluation": {"results": str(tmp_path / "results")}, "audit": {}})
    by = {r["song"]: r for r in rows}
    assert by["A - Late"]["flag"] and by["A - Late"]["offset_ms"] == 640.0 and "offset: ours sit +640 ms" in by["A - Late"]["diagnosis"]
    assert not by["A - Fine"]["flag"] and by["A - Fine"]["diagnosis"] == ""
    text = open(path, encoding="utf-8").read()
    assert "| A - Late | train | +640 |" in text and "A - Fine" not in text


def test_offsets_move_the_gap_of_charts_our_notes_sit_off_and_keep_the_originals(tmp_path, monkeypatch):
    import pandas as pd

    from evaluation import labels, offsets, steps_report, usdx
    from evaluation.songs import Song
    assert offsets.shift_gap("#BPM:300\r\n#GAP:1234,5\r\n", 640)[0] == "#BPM:300\r\n#GAP:1874,5\r\n"
    assert offsets.shift_gap("#gap: 1000\n", -260)[0] == "#gap: 740\n"
    assert offsets.shift_gap("#TITLE:x\n#BPM:300\n: 0 1 0 a\n", 500)[0] == "#TITLE:x\n#BPM:300\n#GAP:500\n: 0 1 0 a\n"
    body = "".join(f": {8 * k} 6 {k % 5} la\n" for k in range(60)) + "E\n"
    def chart(gap, t="x"):
        return f"#TITLE:{t}\n#ARTIST:A\n#BPM:300\n#GAP:{gap}\n" + body
    songs, split = [], {}
    for name, sp in (("A - Late", "train"), ("A - Fine", "train"), ("A - Gone", "exclude"), ("A - Odd", "train")):
        d = tmp_path / name
        d.mkdir()
        (d / "s.txt").write_bytes(chart(1000, name).replace("la", "lä").encode("cp1252"))
        songs.append(Song(name, str(d / "s.txt")))
        split[name] = {"split": sp}
    monkeypatch.setattr(labels, "current", lambda plan: (type("C", (), {"songs": [(s, "E") for s in songs], "hard": [],
                                                                            "excluded": []})(), {"songs": split}))
    late, fine, gone, odd = songs
    t0 = "2026-12-14 10:00:0"
    tables = {"charts": [(late.name, late.gt_sha(), chart(1640), t0 + "1"), (late.name, late.gt_sha(), chart(1660), t0 + "2"),
                         (fine.name, fine.gt_sha(), chart(1020), t0 + "1"),
                         (gone.name, gone.gt_sha(), chart(1640), t0 + "1"),
                         (odd.name, odd.gt_sha(), chart(1400), t0 + "1"), (odd.name, odd.gt_sha(), chart(1900), t0 + "2")]}
    monkeypatch.setattr(steps_report, "_table", lambda root, t, cols: pd.DataFrame(tables.get(t, []), columns=cols)
                        if t in tables else pd.DataFrame(columns=cols))
    plan = {"evaluation": {"results": str(tmp_path / "results")}, "audit": {}}
    path, rows = offsets.run(plan)
    by = {r["song"]: r for r in rows}
    assert by["A - Late"]["move"] and 620 <= by["A - Late"]["offset_ms"] <= 680
    assert by["A - Fine"]["why"] == "small" and by["A - Gone"]["why"] == "excluded"
    assert by["A - Odd"]["why"].startswith("runs disagree")
    assert usdx.read(late.txt).headers["GAP"] == "1000"                     # a dry run changes nothing
    path, rows = offsets.run(plan, apply=True)
    moved = usdx.read(late.txt)
    assert abs(float(moved.headers["GAP"]) - 1000 - by["A - Late"]["offset_ms"]) < 1 and moved.notes[0].text == "lä"
    assert usdx.read(fine.txt).headers["GAP"] == "1000" and usdx.read(gone.txt).headers["GAP"] == "1000"
    kept = [r for r in rows if r.get("kept")]
    assert len(kept) == 1 and usdx.read(kept[0]["kept"]).headers["GAP"] == "1000"
    assert "| A - Late | train |" in open(path, encoding="utf-8").read()


def test_offsets_take_the_pitch_tracks_shift_for_a_chart_a_longer_intro_put_far_off(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from evaluation import labels, offsets, steps_report, usdx
    from evaluation.songs import Song
    from evaluation.store import Store
    rng = np.random.default_rng(3)
    pitches = rng.integers(0, 12, 60)
    body = "".join(f": {20 * k} 16 {int(q)} la\n" for k, q in enumerate(pitches)) + "E\n"   # BPM 300: 1 s per note
    chart = "#TITLE:x\n#ARTIST:A\n#BPM:300\n#GAP:2000\n" + body
    d = tmp_path / "A - Intro"
    d.mkdir()
    (d / "s.txt").write_text(chart, encoding="utf-8")
    song = Song("A - Intro", str(d / "s.txt"))
    monkeypatch.setattr(labels, "current", lambda plan: (type("C", (), {"songs": [(song, "E")], "hard": [], "excluded": []})(),
                                                         {"songs": {song.name: {"split": "train"}}}))
    t = np.arange(0, 80, 0.01)                                   # the voice sings 8 s after the chart's notes
    m = np.full(t.size, np.nan)
    for k, q in enumerate(pitches):
        m[(t >= 10.0 + k) & (t < 10.8 + k)] = q + 60
    Store(str(tmp_path / "results")).put_views(song.name, song.gt_sha(), "k1", [{"position": 3, "step": "pitch.rmvpe",
        "artifact": "pitch", "data": {"t": [round(float(x), 2) for x in t], "m": [None if np.isnan(x) else float(x) for x in m]}}])
    ours = "#TITLE:x\n#ARTIST:A\n#BPM:300\n#GAP:5000\n" + body           # our chart: as far as the search goes
    tables = {"charts": [(song.name, song.gt_sha(), ours, "2026-12-14 10:00:01")],
              "steps": [(song.name, song.gt_sha(), "k1", "ref_fit", 0.1)]}
    monkeypatch.setattr(steps_report, "_table", lambda root, tb, cols: pd.DataFrame(
        [r[:len(cols)] if tb != "steps" or "key" in cols else (r[0], r[1], r[3], r[4]) for r in tables.get(tb, [])],
        columns=cols) if tb in tables else pd.DataFrame(columns=cols))
    path, rows = offsets.run({"evaluation": {"results": str(tmp_path / "results")}, "audit": {}}, apply=True)
    r = rows[0]
    assert r["move"] and r["source"].startswith("pitch track") and abs(r["offset_ms"] - 8000) <= 50
    assert abs(float(usdx.read(song.txt).headers["GAP"]) - 10000) <= 50


def test_intake_lists_new_and_redownloaded_train_songs_and_only_names_protected_ones(tmp_path, monkeypatch):
    import datetime
    import time

    import pandas as pd

    from evaluation import intake, labels
    from evaluation import steps_report
    from evaluation.songs import Song

    def song(name):
        d = tmp_path / name
        d.mkdir()
        (d / "s.txt").write_text(f"#TITLE:{name}\n#ARTIST:A\n#BPM:100\n#GAP:0\n: 0 4 60 la\nE\n", encoding="utf-8")
        return Song(name, str(d / "s.txt"))
    old, new, redl, edited, hold = (song(n) for n in ("A - Old", "A - New", "A - Redl", "A - Edited", "A - Hold"))
    cat = type("C", (), {"songs": [(s, "E") for s in (old, new, redl, edited, hold)]})()
    doc = {"songs": {s.name: {"split": "train"} for s in (old, new, redl, edited)} | {hold.name: {"split": "holdout", "since": datetime.date.today().isoformat()}},
           "burned": {}}
    monkeypatch.setattr(labels, "current", lambda plan: (cat, doc))
    monkeypatch.setattr(labels, "load", lambda path: {"songs": {}, "burned": {}})
    monkeypatch.setattr(labels, "path_of", lambda plan: "x")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + 3600))   # stored after the files
    rows = [(old.name, old.gt_sha(), "c", stamp), (edited.name, "othersha", "c", stamp),
            (redl.name, redl.gt_sha(), "c", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 3600)))]
    monkeypatch.setattr(steps_report, "_table", lambda root, t, cols: pd.DataFrame(rows, columns=cols))
    x = intake.find({"evaluation": {"results": str(tmp_path / "results")}})
    assert sorted(x["measure"]) == ["A - Edited", "A - New", "A - Redl"]
    assert x["protected"] == ["A - Hold (holdout)"]
    path, _ = intake.run({"evaluation": {"results": str(tmp_path / "results")}})
    assert sorted(intake.read_names(path)) == ["A - Edited", "A - New", "A - Redl"]


def test_a_text_parameter_keeps_text_yaml_would_read_as_a_bool():
    import pipeline.stages  # noqa: F401
    from pipeline import config
    from pipeline.core import load_preset
    p = load_preset(config.load("config.yaml"), ["transcribe.whisper.language=no"])
    assert next(st for st in p.stages if st.id == "transcribe.whisper").params.language == "no"


def test_the_removal_list_names_song_folders_without_audio(tmp_path):
    from evaluation import intake
    pool = tmp_path / "pool"
    for name, audio in (("A - Full", True), ("A - Half", False)):
        d = pool / "E" / name
        d.mkdir(parents=True)
        (d / "s.txt").write_text(f"#TITLE:{name}\n#ARTIST:A\n#MP3:a.mp3\n#BPM:100\n#GAP:0\n: 0 4 60 la\nE\n", encoding="utf-8")
        if audio:
            (d / "a.mp3").write_bytes(b"x")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "catalog.yaml").write_text(f"pool: {pool}\n", encoding="utf-8")
    path, folders = intake.missing({"songs": {"catalog": str(tmp_path / "data" / "catalog.yaml")},
                                    "evaluation": {"results": str(tmp_path / "results")}})
    assert folders == [str(pool / "E" / "A - Half")] and open(path, encoding="utf-8").read() == folders[0] + "\n"


def test_pitch_context_weight_and_margin_replace_the_strengths_and_span_them():
    import numpy as np

    from modules.Pitcher import pitch_context as pc
    within = np.array([[0.1, 0.2, 0.50, 0.1, 0.0], [0.0, 0.0, 0.50, 0.55, 0.0]])
    exact = np.array([[0.0, 0.3, 0.10, 0.0, 0.0], [0.0, 0.0, 0.40, 0.10, 0.0]])
    for name, (w, m) in pc.STRENGTHS.items():
        assert (pc.choose_shifts(within, exact, name) == pc.choose_shifts(within, exact, "balanced", w, m)).all()
    assert list(pc.choose_shifts(within, exact, "strong", weight=0.0, margin=0.0)) == [0, 1]
    assert list(pc.choose_shifts(within, exact, "strong", weight=2.0, margin=0.0)) == [-1, 0]


def test_enabled_takes_only_true_or_false():
    import pytest as _pt

    import pipeline.stages  # noqa: F401
    from pipeline import config
    from pipeline.core import load_preset
    with _pt.raises(ValueError):
        load_preset(config.load("config.yaml"), ["notes.snap_edges.enabled=flase"])


def test_note_ends_script_contexts_pairs_and_shifted_scoring():
    import importlib.util
    import os

    from evaluation import usdx
    from evaluation.engine import chart_metrics
    from evaluation.plan import load
    spec = importlib.util.spec_from_file_location("note_ends", os.path.join("scripts", "note_ends.py"))
    ne = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ne)
    chart = os.path.join("pytest", "fixtures", "golden_tail.txt")
    gt = usdx.read(chart)
    g = [n for n in gt.notes if n.kind != "freestyle"]
    ctx = [ne.context(g, i, 0.03, 0.3)[0] for i in range(len(g))]
    assert ctx[-1] == "line end" and set(ctx) <= set(ne.CONTEXTS)
    assert len(ne.pairs(g, g)) == len(g)                       # a chart pairs with itself one to one
    plan = load()
    same = chart_metrics(gt, chart, params=plan["metrics"])
    short = chart_metrics(gt, chart, transform=lambda s: usdx.shift_ends(s, -0.1), params=plan["metrics"])
    assert same["end_bias_ms"] == 0 and short["end_bias_ms"] < 0
    import copy as _copy
    some = ne.shift_some(_copy.deepcopy(gt), -0.05, 0.3)
    moved = [a.end != b.end for a, b in zip(gt.notes, some.notes)]
    assert any(moved) and not all(moved)                       # only ends before pauses / line ends


def test_subset_among_takes_listed_songs_beyond_skip_in_the_same_order():
    from evaluation.songs import Song, subset
    pool = [(Song(f"A - {i:02d}", "x.txt"), "E") for i in range(40)]
    full = subset(pool, 40, 7)
    later = set(subset(pool, 30, 7, skip=10))                  # songs beyond the first 10 of the order
    listed = {f"A - {i:02d}" for i in range(0, 40, 2)}
    got = subset(pool, 5, 7, skip=10, among=listed)
    assert len(got) == 5 and all(s.name in listed and s in later for s in got) and len(full) == 40
    nxt = subset(pool, 5, 7, skip=10, among=listed, among_skip=5)
    assert not set(nxt) & set(got) and all(s.name in listed for s in nxt)


def test_archive_moves_only_dated_results_before_the_day(tmp_path):
    from evaluation import archive
    r = tmp_path
    for p in ("reports/exp_a/20261209-101010", "reports/exp_a/20261211-090000", "tuning/20261210-120000-15songs",
              "runs/20261209-111111-exp-a.log", "store/x.parquet", "queue/queue.lock"):
        f = r / p
        f.parent.mkdir(parents=True, exist_ok=True)
        (f.mkdir() if "." not in f.name else f.write_text("x"))
    listed = archive.run(str(r), "20261211", move=False)
    assert len(listed) == 3 and (r / "reports/exp_a/20261209-101010").exists()
    archive.run(str(r), "20261211", move=True)
    assert (r / "archive/reports/exp_a/20261209-101010").exists() and (r / "reports/exp_a/20261211-090000").exists()
    assert (r / "store/x.parquet").exists() and (r / "queue/queue.lock").exists()


def test_sound_similarity_without_ipa_is_none_also_for_nan():
    from metrics.text import sounds
    assert sounds.similarity(float("nan"), "a") is None and sounds.similarity(None, "a") is None


def _refcheck_song(n=60, seed=5):
    import numpy as np

    from evaluation.usdx import Note, Song
    pitches = np.random.default_rng(seed).integers(0, 12, n)
    return Song("r", notes=[Note(":", 2.0 + k, 2.8 + k, int(q), "la ", k == 0) for k, q in enumerate(pitches)]), pitches


def _refcheck_curve(pitches, shift=lambda k: 0.0, semis=0):
    import numpy as np
    t = np.arange(0, 90, 0.01)
    m = np.full(t.size, np.nan)
    for k, q in enumerate(pitches):
        a = 2.0 + k + shift(k)
        m[(t >= a) & (t < a + 0.8)] = q + 60 + semis
    return t, m


def test_refcheck_tells_a_chart_on_its_audio_from_one_off_by_an_offset_a_drift_or_another_key():
    from evaluation import refcheck
    p = dict(refcheck.DEFAULTS)
    ref, pitches = _refcheck_song()
    r = refcheck.judge(ref, *_refcheck_curve(pitches), p)
    assert r["verdict"] == "ok" and r["fit_here"] > 0.9 and abs(r["offset_s"]) < 0.06
    r = refcheck.judge(ref, *_refcheck_curve(pitches, lambda k: 3.0), p)
    assert r["verdict"] == "offset" and abs(r["offset_s"] - 3.0) < 0.06 and r["fit_here"] < 0.5 and r["drift_s"] < 0.06
    r = refcheck.judge(ref, *_refcheck_curve(pitches, lambda k: 0.0 if k < 30 else 0.6), p)      # a cut in the middle
    assert r["verdict"] == "drift" and r["drift_s"] > 0.5
    r = refcheck.judge(ref, *_refcheck_curve(pitches, semis=2), p)
    assert r["verdict"] == "version" and r["semitones"] == 2
    import numpy as np
    t = np.arange(0, 90, 0.01)
    assert refcheck.judge(ref, t, np.full(t.size, np.nan), p)["verdict"].startswith("unclear")


def test_refcheck_runs_rmvpe_once_per_audio_file_and_keeps_the_curve(tmp_path, monkeypatch):
    import numpy as np

    from evaluation import refcheck
    calls = []

    class Fake:
        def curve(self, audio):
            calls.append(audio)
            return np.arange(0, 10, 0.01), np.full(1000, 60.0)
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    for _ in range(2):
        t, m = refcheck.pitch_curve(str(tmp_path), str(audio), lambda: Fake(), 0.03)
    assert len(calls) == 1 and t.size == 1000 and float(m[0]) == 60.0


def test_offsets_take_a_refcheck_offset_for_a_song_without_runs(tmp_path, monkeypatch):
    import time

    import pandas as pd

    from evaluation import labels, offsets, steps_report, usdx
    from evaluation.songs import Song
    d = tmp_path / "A - Hold"
    d.mkdir()
    (d / "s.txt").write_text("#TITLE:x\n#ARTIST:A\n#BPM:300\n#GAP:1000\n: 0 4 0 la\nE\n", encoding="utf-8")
    song = Song("A - Hold", str(d / "s.txt"))
    monkeypatch.setattr(labels, "current", lambda plan: (type("C", (), {"songs": [(song, "E")], "hard": [], "excluded": []})(),
                                                         {"songs": {song.name: {"split": "holdout"}}}))
    monkeypatch.setattr(steps_report, "_table", lambda root, t, cols: pd.DataFrame(columns=cols))
    rc = tmp_path / "results" / "refcheck"
    rc.mkdir(parents=True)
    time.sleep(0.01)
    ok = [{"song": f"B - {k}", "split": "train", "verdict": "ok", "fit": 0.8, "fit_here": 0.8, "offset_s": 0.05,
           "drift_s": 0.05} for k in range(3)]                          # the tracker's own lag: +50 ms
    pd.DataFrame([{"song": song.name, "split": "holdout", "verdict": "offset", "fit": 0.8, "fit_here": 0.3,
                   "offset_s": 0.64, "drift_s": 0.05}] + ok).to_csv(rc / "20261215-090000.csv", index=False)
    _, rows = offsets.run({"evaluation": {"results": str(tmp_path / "results")}, "audit": {}}, apply=True)
    assert rows[0]["move"] and rows[0]["source"].startswith("refcheck") and usdx.read(song.txt).headers["GAP"] == "1590"
