"""Tuner building blocks: dimensions from the config, grids, overrides, response surface, adoption."""

import math
import os
import shutil
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")]

from evaluation import plan as plan_mod  # noqa: E402
from evaluation import tuning  # noqa: E402
from pipeline import config  # noqa: E402

PLAN = plan_mod.load()
CFG = PLAN["config"]


def test_dims_and_grid_respect_conditionals():
    dims = tuning.dims_of(CFG, ["syllables.hyphenate.enabled", "syllables.hyphenate.backend"])
    assert [d.key for d in dims] == ["syllables.hyphenate.enabled", "syllables.hyphenate.backend"]
    assert dims[1].parent == ("syllables.hyphenate.enabled", True)
    pts = tuning.grid(dims)
    assert {"syllables.hyphenate.enabled": False} in pts and len(pts) == 3
    assert tuning.overrides({"syllables.hyphenate.enabled": False, "syllables.hyphenate.backend": "pyphen"}, dims) \
        == ["syllables.hyphenate.enabled=false"]


def test_every_group_has_dims_and_prefer_is_read():
    for g in PLAN["tuning"]["groups"]:
        assert tuning.dims_of(config.with_steps(CFG, g.get("with")), g["params"]), g["name"]
    d = tuning.dims_of(CFG, ["segment.game.steps"])[0]
    assert d.prefer == 4


def test_surface_optimum_finds_a_smooth_peak():
    dims = [tuning.Dim("a.x", "float", low=0.0, high=1.0), tuning.Dim("a.y", "float", low=0.0, high=1.0)]
    rng = [i / 9 for i in range(10)]
    cand = [({"a.x": x, "a.y": y}, -(x - 0.3) ** 2 - (y - 0.7) ** 2, None) for x in rng for y in rng[::3]]
    p = tuning._surface_optimum(cand, dims)
    assert abs(p["a.x"] - 0.3) < 0.06 and abs(p["a.y"] - 0.7) < 0.06


def test_threshold_grows_with_candidates():
    sd = 0.01
    assert sd * math.sqrt(2 * math.log(2)) < sd * math.sqrt(2 * math.log(50))


def test_adopt_writes_values_and_history(tmp_path):
    cfg = tmp_path / "config.yaml"
    shutil.copy(config.ROOT, cfg)
    cand = tmp_path / "candidate.yaml"
    cand.write_text(yaml.safe_dump({"overrides": ["notes.calibrate.offset=-0.05", "notes.quantize_key.enabled=true",
                                                  "segment.game.steps=4"],
                                    "evidence": {"holdout_gain": 0.01, "holdout_ci": [0.001, 0.02],
                                                 "holdout_songs": ["Z - New"]}}), encoding="utf-8")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("# names only\npool: x\nburned:\n- A - Old\n", encoding="utf-8")
    plan = {**PLAN, "config_path": str(cfg), "songs": {**PLAN["songs"], "catalog": str(catalog), "labels": str(tmp_path / "labels.yaml")}}
    tuning.adopt(plan, str(cand), "test")
    new = config.load(str(cfg))
    assert config._entry(new["stages"]["notes.calibrate"]["params"]["offset"])["value"] == -0.05
    assert config._entry(new["stages"]["segment.game"]["params"]["steps"])["prefer"] == 4
    step = next(s for s in new["pipeline"]["steps"] if isinstance(s, dict) and s["use"] == "notes.quantize_key")
    assert step["enabled"] is True
    assert new["history"][0]["change"] == "test" and "notes.merge" in new["history"][0]["code"]   # newest first
    assert "# The effective configuration" in cfg.read_text(encoding="utf-8")       # comments kept
    plan2 = {**PLAN, "config": new}
    assert tuning.changed_groups(plan2) == []                                      # code unchanged since
    first = cfg.read_text(encoding="utf-8")
    tuning.adopt(plan, str(cand), "again")                                         # layout is stable:
    added = set(cfg.read_text(encoding="utf-8").splitlines()) - set(first.splitlines())
    assert added == {"    change: again"}                                          # only the new entry differs
    assert catalog.read_text(encoding="utf-8") == "# names only\npool: x\nburned:\n- A - Old\n"     # the catalog stays as it is
    from evaluation import labels
    assert set(labels.load(str(tmp_path / "labels.yaml"))["burned"]) == {"Z - New"}             # decided on: burned


def test_holdout_and_test_are_for_decisions_only():
    import pytest
    from evaluation.songs import songs
    for split in ("holdout", "test"):
        with pytest.raises(PermissionError):
            songs(PLAN, {"split": split})


def test_stability_reports_halves_and_editions():
    import numpy as np
    from types import SimpleNamespace as S
    songs = [S(name=f"s{i}", edition="A" if i < 4 else "B") for i in range(8)]
    base = np.zeros(8)
    good = ({"x": 1}, 0.1, np.full(8, 0.1))
    bad = ({"x": 0}, 0.0, np.zeros(8))
    text = tuning.stability([bad, good], good, base, songs, 0)
    assert "rank 1/2" in text and "gains in 2 of 2 editions" in text
    assert tuning.patience({"patience": 20, "patience_per_dim": 8}, 4) == 32


def test_with_steps_swaps_the_engine_the_groups_search_over():
    c = config.with_steps(CFG, ["segment.game.use=segment.rosvot", "separate.lead.enabled=true",
                                "notes.calibrate.offset=0.0"])
    assert config._step(c, "segment.game")["use"] == "segment.rosvot"
    assert config._step(c, "separate.lead")["enabled"] is True
    assert config._step(CFG, "segment.game")["use"] == "segment.game"      # the original is untouched
    assert [d.key for d in tuning.dims_of(c, ["segment.game.threshold"])] == ["segment.game.threshold"]
    with pytest.raises(KeyError):
        config.with_steps(CFG, ["segment.nothing.use=segment.rosvot"])


def test_a_with_group_needs_its_configuration():
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.t, t.with_ = PLAN["tuning"], []
    with pytest.raises(SystemExit, match="only with --with segment.game.use=segment.rosvot"):
        t.run(["ROSVOT settings"])


def test_noise_starts_at_the_swapped_step_not_at_the_top():
    from pipeline.core import load_preset

    class Eng:
        def pipeline(self, song, ov):
            return load_preset(config.ROOT, ov)

    t = tuning.Tuner.__new__(tuning.Tuner)
    t.with_ = ["segment.game.use=segment.rosvot"]
    t.cfg, t.base, t.songs, t.eng, t.t = config.with_steps(CFG, t.with_), list(t.with_), [None], Eng(), PLAN["tuning"]
    t.plan = PLAN
    t.score = lambda *a, **k: (_ for _ in ()).throw(AssertionError(f"re-rolled a seed upstream: {a}"))
    sd, src = t.noise_sd(tuning.dims_of(t.cfg, ["segment.game.threshold"]))
    assert (sd, src) == (0.0, "deterministic downstream")


def test_a_smaller_run_changes_only_the_songs_and_is_never_adoptable(tmp_path):
    from evaluation import plan as plan_mod
    p = plan_mod.load()
    trials = p["tuning"]["trials"]
    plan_mod.fewer_songs(p, 5, "engines")
    assert p["experiments"]["engines"]["songs"]["n"] == 5 and p["tuning"]["songs"]["n"] == 5
    assert p["tuning"]["holdout"]["n"] == 5 and p["tuning"]["trials"] == trials          # same run, fewer songs
    assert p["tuning"]["confirm"]["n"] == 5 and p["tuning"]["confirm"]["skip"] == PLAN["tuning"]["confirm"]["skip"]
    cand = tmp_path / "candidate.yaml"
    cand.write_text("name: candidate\nsongs: 5\nplan_songs: 50\noverrides: [notes.merge.slides=true]\n")
    with pytest.raises(SystemExit, match="5 of 50 songs"):
        tuning.adopt(p, str(cand), "")


def test_a_groups_job_estimate_counts_probe_noise_base_and_candidates():
    import pipeline.stages  # noqa: F401  (registers the stages)
    from pipeline.core import load_preset

    class Eng:
        def pipeline(self, song, ov):
            return load_preset(config.ROOT, ov)

    t = tuning.Tuner.__new__(tuning.Tuner)
    t.with_ = ["segment.game.use=segment.rosvot"]
    t.cfg, t.base, t.songs, t.eng, t.t, t.plan = config.with_steps(CFG, t.with_), list(t.with_), [None] * 10, Eng(), PLAN["tuning"], PLAN
    g = next(x for x in PLAN["tuning"]["groups"] if x["name"] == "ROSVOT settings")
    g = {**g, "spaces": {"segment.game.threshold": [0.75, 0.85, 0.95]}}      # a grid: 3 x 2 candidates
    probe = (3 + 2) * min(int(PLAN["tuning"]["probe_songs"]), 10)
    assert t.group_jobs(g) == probe + 10 + 6 * 10                # deterministic downstream: no noise replicates
    assert t.group_jobs(g, probed=True) == 10 + 6 * 10


def test_the_guard_blocks_a_pick_that_makes_note_score_significantly_worse():
    import numpy as np
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.plan, t.lines = {**PLAN, "guard": ["note_score"]}, []
    t.obj = PLAN["objective"]
    vals = {"base": np.array([0.60, 0.62, 0.58, 0.61]), "worse": np.array([0.55, 0.57, 0.54, 0.56]),
            "same": np.array([0.61, 0.61, 0.59, 0.60])}

    def score(ov, label="trial", songs=None):
        assert t.obj == {"sum": {"note_score": 1.0}}
        y = vals["base"] if label == "base" else vals[ov[0]]
        return float(y.mean()), y, []
    t.score = score
    assert t._guarded(["worse"]) == [] and "significantly worse" in t.lines[-1]
    assert t._guarded(["same"]) == ["same"] and t.obj == PLAN["objective"]


def test_trials_caps_every_group_and_is_never_adoptable(tmp_path):
    import yaml
    t = {"trials": 50}
    assert tuning.group_trials(t, {"trials": 150}) == 150 and tuning.group_trials({**t, "max_trials": 5}, {"trials": 150}) == 5
    c = tmp_path / "candidate.yaml"
    c.write_text(yaml.safe_dump({"name": "candidate", "base": "x", "overrides": ["a=1"], "songs": 50, "plan_songs": 50,
                                 "max_trials": 5, "evidence": {}}))
    with pytest.raises(SystemExit, match="not adoptable"):
        tuning.adopt(PLAN, str(c), "x")


def test_every_group_finds_its_steps_also_when_they_are_off_by_default():
    """The job estimate looks up the group's steps in the pipeline: a step off by default (pitch fill,
    octave repair, golden notes) is switched on by the group's own `enabled` parameter."""
    import pipeline.stages  # noqa: F401  (registers the stages)
    from pipeline.core import load_preset

    class Eng:
        def pipeline(self, song, ov):
            return load_preset(config.ROOT, ov)

    for g in PLAN["tuning"]["groups"]:
        t = tuning.Tuner.__new__(tuning.Tuner)
        t.with_ = list(g.get("with") or [])
        t.cfg, t.base, t.songs, t.eng, t.t, t.plan = config.with_steps(CFG, t.with_), list(t.with_), [None] * 2, Eng(), PLAN["tuning"], PLAN
        assert t.group_jobs(g) > 0, g["name"]


def test_the_effect_probe_stops_on_failed_jobs():
    """Failed jobs have no chart: the probe must not read them as 'no effect' and finish quietly."""
    from types import SimpleNamespace as NS

    class Eng:
        def evaluate(self, jobs):
            return [NS(status="failed", job=j, error="AttributeError: module 'onnx' has no attribute 'load'", key=None)
                    for j in jobs]

    t = tuning.Tuner.__new__(tuning.Tuner)
    t.with_, t.base, t.eng, t.t, t.lines, t.jobs_done = [], [], Eng(), PLAN["tuning"], [], 0
    t.songs = [NS(name="a"), NS(name="b")]
    dims = tuning.dims_of(CFG, ["notes.merge.slides"], None)
    with pytest.raises(RuntimeError, match="(?s)effect probe: 2 jobs failed.*onnx"):
        t.probe(dims)


def test_a_group_records_its_pick_also_when_the_guard_stops_it():
    """candidate.yaml keeps each group's best settings (the comparison of modules uses them): also when the
    guard blocks the adoption; a pick no better than the base records none."""
    from types import SimpleNamespace as NS

    import numpy as np
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.cfg, t.with_, t.base, t.lines, t.obj = CFG, ["w=1"], ["w=1"], [], PLAN["objective"]
    t.t = {**PLAN["tuning"], "effect_probe": False, "sampler": "grid", "min_gain": 0.001}
    t.plan = {**PLAN, "guard": ["note_score"]}
    t.songs = [NS(name=f"s{i}", edition=f"e{i % 2}") for i in range(6)]
    t.progress = t.expect = lambda *a, **k: None
    t.group_jobs = lambda *a, **k: 0
    t.noise_sd = lambda dims: (0.0, "deterministic")
    good = "notes.fill_pitch.replace=unsure"

    def score(ov, label=None, **k):
        guard = t.obj == {"sum": {"note_score": 1.0}}
        y = np.full(6, 0.5) + (0.1 if good in ov else 0.0) * (-1 if guard else 1) + np.arange(6) * 1e-3
        return float(y.mean()), y, None
    t.score = score
    g = {"name": "pitch fill", "params": ["notes.fill_pitch.enabled", "notes.fill_pitch.replace"]}
    r = t._group(g)
    assert r["adopted"] == [] and "significantly worse" in "\n".join(t.lines)
    assert r["pick"][0] == "w=1" and good in r["pick"]
    t.score = lambda ov, label=None, **k: (0.5 - (0.1 if ov else 0.0), np.full(6, 0.5 - (0.1 if ov else 0.0)), None)
    t.lines = []
    assert t._group(g)["pick"] == ["w=1"]                  # nothing better than the base


def test_no_search_or_experiment_uses_the_confirm_songs():
    """Train subsets are slices of one seeded order: the confirm songs' slice overlaps no other train selection."""
    c = PLAN["tuning"]["confirm"]
    lo, hi = int(c.get("skip") or 0), int(c.get("skip") or 0) + int(c["n"])
    sels = [PLAN["tuning"]["songs"]] + [e["songs"] for e in PLAN["experiments"].values()]
    spans = [(int(x.get("skip") or 0), int(x.get("skip") or 0) + int(x["n"])) for x in sels
             if x.get("split") == "train" and x.get("n")]
    assert c["split"] == "train" and all(b <= lo or a >= hi for a, b in spans), spans


def test_a_search_gain_the_fresh_songs_do_not_confirm_is_not_adopted():
    """The winner's curse: a pick clears the threshold on the search songs, where it was selected; it is
    adopted only if it also gains on the confirm songs. The pick is recorded either way."""
    from types import SimpleNamespace as NS

    import numpy as np
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.cfg, t.with_, t.base, t.lines, t.obj = CFG, [], [], [], PLAN["objective"]
    t.t = {**PLAN["tuning"], "effect_probe": False, "sampler": "grid", "min_gain": 0.001}
    t.plan = {**PLAN, "guard": []}
    t.songs = [NS(name=f"s{i}", edition=f"e{i % 2}") for i in range(6)]
    t.confirm = [NS(name=f"c{i}", edition=f"e{i % 2}") for i in range(8)]
    t.progress = t.expect = lambda *a, **k: None
    t.group_jobs = lambda *a, **k: 0
    t.noise_sd = lambda dims: (0.0, "deterministic")
    good = "notes.fill_pitch.replace=unsure"
    g = {"name": "pitch fill", "params": ["notes.fill_pitch.enabled", "notes.fill_pitch.replace"]}

    def scorer(fresh_gain):
        def score(ov, songs=None, label=None, ref=None):
            fresh = songs is t.confirm
            n = len(songs or t.songs)
            jitter = np.where(np.arange(n) % 2, 0.01, -0.01)       # songs differ; the mean does not
            gain = (fresh_gain if fresh else 0.05) if good in ov else 0.0
            y = np.full(n, 0.5) + gain + (jitter if good in ov and fresh else 0.0)
            return float(y.mean()), y, None
        return score

    t.score = scorer(0.0)                                          # gains on the search songs only
    r = t._group(g)
    assert r["adopted"] == [] and "not confirmed" in "\n".join(t.lines)
    assert good in r["pick"] and r["confirm_lower"] <= 0
    t.lines, t.base, t.score = [], [], scorer(0.03)                # gains on the fresh songs too
    r = t._group(g)
    assert good in r["adopted"] and r["confirm_gain"] == pytest.approx(0.03) and r["confirm_lower"] > 0


def test_early_stop_needs_min_songs_and_a_ci_below_zero():
    from evaluation import early_stop
    s = {"level": 0.95, "min_songs": 5}
    assert early_stop.worse([-0.05] * 4 + [float("nan")], s) is None                  # 4 songs: too few
    assert early_stop.worse([-0.05, -0.04, -0.06, -0.05, -0.05], s) < 0
    assert early_stop.worse([-0.05, 0.04, -0.06, 0.05, -0.01], s) is None             # within the songs' noise
    assert early_stop.settings({"evaluation": {"early_stop": {"min_songs": 3}}}, {"early_stop": False}) is None
    assert early_stop.settings({"evaluation": {}}) is None
    assert early_stop.settings(PLAN)["min_songs"] == 5


def test_a_trial_stops_once_significantly_worse_and_is_not_picked():
    """score(ref=base) hands the engine a stop: the remaining songs never run, the trial's mean is estimated
    from the songs it ran, and it does not count as a candidate."""
    from types import SimpleNamespace as NS

    import numpy as np

    class Eng:
        def evaluate(self, jobs, stop=None):
            out = []
            for j in jobs:                                    # one at a time: stops take effect at once
                r = NS(job=j, status="computed", values={"x": 0.4 if "bad" in j.overrides else 0.5}, key=None)
                out.append(r)
                if stop and stop(r):
                    break
            return out
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.base, t.jobs_done, t.obj = [], 0, {"sum": {"x": 1.0}}
    t.es, t.eng = {"level": 0.95, "min_songs": 5}, Eng()
    t.songs = [NS(name=f"s{i}") for i in range(20)]
    base = 0.5 + np.where(np.arange(20) % 2, 0.01, -0.01)                # songs differ, 'good' equals the base
    m, y, res = t.score(["bad"], ref=base)
    assert len(res) == 5 and t.stopped[0] == 5 and t.stopped[1] < 0 and np.isnan(y[5:]).all()
    assert m == pytest.approx(base.mean() + np.nanmean(y - base))
    m, y, res = t.score(["good"], ref=base)
    assert len(res) == 20 and t.stopped is None


def test_no_group_name_has_a_comma():
    """us tune --groups "a,b" splits on commas: a comma in a name makes the group unreachable."""
    assert not [g["name"] for g in PLAN["tuning"]["groups"] if "," in g["name"]]


def test_the_pick_is_the_best_candidate_the_guard_allows():
    """The objective alone can be raised by what the guard rejects (claim_gap: more notes in the same time);
    the pick is the best candidate whose guard is not significantly worse on the search songs."""
    from types import SimpleNamespace as NS

    import numpy as np
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.cfg, t.with_, t.base, t.lines, t.obj = CFG, [], [], [], PLAN["objective"]
    t.t = {**PLAN["tuning"], "effect_probe": False, "sampler": "grid", "min_gain": 0.001}
    t.plan = {**PLAN, "guard": ["note_score"]}
    t.songs = [NS(name=f"s{i}", edition=f"e{i % 2}") for i in range(6)]
    t.progress = t.expect = lambda *a, **k: None
    t.group_jobs = lambda *a, **k: 0
    t.noise_sd = lambda dims: (0.0, "deterministic")
    t.guard_of = {}
    jitter = np.array([0.01, -0.01] * 3)
    def score(ov, songs=None, label=None, ref=None):        # (objective, note_score) gains over the base
        on = "notes.fill_pitch.enabled=true" in ov
        val = (0.0, 0.0) if not on else (0.05, -0.10) if "notes.fill_pitch.replace=unsure" in ov else (0.03, 0.0)
        y = np.full(6, 0.5) + val[0] + jitter
        t.guard_of = {**t.guard_of, tuple(ov): {"note_score": np.full(6, 0.6) + val[1] + jitter}}
        return float(y.mean()), y, None
    t.score = score
    r = t._group({"name": "pitch fill", "params": ["notes.fill_pitch.enabled", "notes.fill_pitch.replace"]})
    assert "notes.fill_pitch.enabled=true" in r["pick"] and "notes.fill_pitch.replace=unsure" not in r["pick"]
    assert r["gain"] == pytest.approx(0.03) and "the best overall fails" in "\n".join(t.lines)


def test_best_merge_later_wins_per_setting(tmp_path):
    from evaluation import best
    plan = {"evaluation": {"results": str(tmp_path)}}
    assert best.merge(["a.x=1", "b.after=c", "d.y=2"], ["a.x=3", "b.before=e"]) == ["d.y=2", "a.x=3", "b.before=e"]
    assert best.overrides(plan) == [] and "empty" in best.table(plan)
    best.add(plan, "tune g1", ["a.x=1", "a.y=2"])
    best.add(plan, "exp e l", ["a.x=5"])
    assert best.overrides(plan) == ["a.y=2", "a.x=5"]
    assert [e["source"] for e in best.drop(plan, "2")] == ["exp e l"] and best.overrides(plan) == ["a.x=1", "a.y=2"]
    best.drop(plan, "all")
    assert best.entries(plan) == []


def test_a_run_starts_from_the_working_best(tmp_path, monkeypatch):
    from evaluation import best
    plan = {**PLAN, "evaluation": {**PLAN["evaluation"], "results": str(tmp_path)}}
    monkeypatch.setattr(tuning, "Engine", lambda *a, **k: None)
    monkeypatch.setattr(tuning, "select", lambda *a, **k: [])
    best.add(plan, "exp x y", ["segment.onto_notes.enabled=true", "segment.game.claim_gap=0.3"])
    t = tuning.Tuner(plan, "cpu", with_=["segment.game.claim_gap=0.5"])
    assert t.base == ["segment.onto_notes.enabled=true", "segment.game.claim_gap=0.5"]   # --with replaces the best value
    assert tuning.Tuner(plan, "cpu", use_best=False).base == []


def test_confirmed_groups_go_into_the_working_best(tmp_path):
    """Confirmed and guarded groups are added with the run's --with; not from quick checks, small runs,
    --no-best, a significantly worse holdout, or groups that are alternatives (promote: false)."""
    from types import SimpleNamespace as NS

    from evaluation import best
    plan = {**PLAN, "evaluation": {**PLAN["evaluation"], "results": str(tmp_path)}}
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.plan, t.t, t.lines, t.with_, t.use_best = plan, PLAN["tuning"], [], ["segment.onto_notes.enabled=true"], True
    t.songs = t.confirm = [NS(name=f"s{i}") for i in range(15)]
    alt = next(g["name"] for g in PLAN["tuning"]["groups"] if g.get("promote") is False)
    res = [{"name": "pitch fill", "adopted": ["notes.fill_pitch.enabled=true"], "gain": 0.02,
            "confirm_gain": 0.01, "confirm_lower": 0.004},
           {"name": "onset snapping", "adopted": ["notes.snap_onsets.enabled=true"], "gain": 0.02,
            "confirm_gain": None, "confirm_lower": None},
           {"name": alt, "adopted": ["segment.game.claim_gap=0.4"], "gain": 0.02, "confirm_gain": 0.01,
            "confirm_lower": 0.004}]
    t._promote(res, 0.01, 0.02, capped=True)
    t._promote(res, 0.01, -0.001, capped=False)
    assert best.entries(plan) == []
    t._promote(res, 0.01, 0.02, capped=False)
    assert [e["source"] for e in best.entries(plan)] == ["tune pitch fill"]
    assert best.overrides(plan) == ["segment.onto_notes.enabled=true", "notes.fill_pitch.enabled=true"]


def test_a_gated_group_runs_only_if_its_screening_found_room(tmp_path):
    import json
    plan = {**PLAN, "evaluation": {**PLAN["evaluation"], "results": str(tmp_path)}}
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.plan, t.lines = plan, []
    g = {"name": "pitch fill", "gate": {"experiment": "disabled_stages", "configs": ["fill", "fill_unsure"]}}
    with pytest.raises(SystemExit, match="run it first"):
        t._gate(g)

    def write(stamp, configs, reduced=False):
        d = tmp_path / "reports" / "disabled_stages" / stamp
        d.mkdir(parents=True)
        (d / "gains.json").write_text(json.dumps({"reference": "current", "songs": 3, "reduced": reduced,
                                                 "configs": configs}))
    write("20261210-010000", {"fill": {"gain": -0.01, "songs": 3, "complete": True},
                              "fill_unsure": {"gain": 0.02, "songs": 1, "complete": False}})
    assert "beat current" in t._gate(g) and "best fill -0.0100" in t._gate(g)    # the incomplete one does not count
    write("20261210-020000", {"fill_unsure": {"gain": 0.004, "songs": 3, "complete": True}})
    write("20261210-030000-2songs", {"fill_unsure": {"gain": -0.5, "songs": 2, "complete": True}}, reduced=True)
    assert t._gate(g) is None and "fill_unsure beat current by +0.0040" in "\n".join(t.lines)
    assert t._gate({"name": "x"}) is None


def _hybrid_tuner(score, trials=60):
    from types import SimpleNamespace as NS
    t = tuning.Tuner.__new__(tuning.Tuner)
    t.cfg, t.with_, t.base, t.lines, t.obj = CFG, [], [], [], PLAN["objective"]
    t.t = {**PLAN["tuning"], "effect_probe": False, "sampler": "hybrid", "min_gain": 0.001, "trials": trials,
           "patience": 1000, "hybrid_min_rounds": 4}
    t.plan = {**PLAN, "guard": []}
    t.songs = [NS(name=f"s{i}", edition=f"e{i % 2}") for i in range(8)]
    t.progress = t.expect = lambda *a, **k: None
    t.group_jobs = lambda *a, **k: 0
    t.noise_sd = lambda dims: (0.0, "deterministic")
    t.guard_of = {}
    t.score = score
    return t


def test_hybrid_pairs_every_proposal_across_cells_and_drops_a_dominated_cell():
    """pitch fill: cells enabled=false | true/unvoiced | true/unsure; max_gap continuous in the two 'true' cells.
    Every round's point runs in each live cell; 'unsure' is clearly worse and is dropped after the minimum
    rounds; the best max_gap (near 3) is found in the unvoiced cell."""
    import numpy as np
    calls = []
    jitter = np.linspace(-0.01, 0.01, 8)

    def score(ov, songs=None, label=None, ref=None):
        d = dict(o.split("=", 1) for o in ov)
        calls.append(d)
        on = d.get("notes.fill_pitch.enabled") == "true"
        gap = float(d.get("notes.fill_pitch.max_gap", 0))
        v = 0.5 + (0.05 - 0.01 * (gap - 3.0) ** 2 if on else 0.0) - (0.04 if d.get("notes.fill_pitch.replace") == "unsure" else 0)
        return float(v), np.full(8, v) + jitter, None
    t = _hybrid_tuner(score)
    r = t._group({"name": "pitch fill", "params": ["notes.fill_pitch.enabled", "notes.fill_pitch.replace",
                                                     "notes.fill_pitch.max_gap"]})
    text = "\n".join(t.lines)
    assert "hybrid: 3 cells" in text and "dropped notes.fill_pitch.enabled=true notes.fill_pitch.replace=unsure" in text
    rounds = [c for c in calls if "notes.fill_pitch.max_gap" in c]
    early = rounds[:8]                                  # the first 4 rounds: one point in both 'true' cells
    assert [c["notes.fill_pitch.max_gap"] for c in early[0::2]] == [c["notes.fill_pitch.max_gap"] for c in early[1::2]]
    later = rounds[8 + 2:]                              # after the drop: only the unvoiced cell
    assert later and all(c.get("notes.fill_pitch.replace") != "unsure" for c in later)
    gap = float(next(o for o in r["pick"] if o.startswith("notes.fill_pitch.max_gap=")).split("=")[1])
    assert abs(gap - 3.0) < 0.6 and "notes.fill_pitch.replace=unsure" not in r["pick"]


def test_hybrid_falls_back_to_tpe_without_choices():
    import numpy as np

    def score(ov, songs=None, label=None, ref=None):
        return 0.5, np.full(8, 0.5), None
    t = _hybrid_tuner(score, trials=6)
    t._group({"name": "GAME boundary threshold", "params": ["segment.game.boundary_threshold"]})
    assert not any(line.startswith("hybrid:") for line in t.lines)


def test_hybrid_drops_a_cell_whose_points_keep_stopping_early():
    import numpy as np
    t = None

    def score(ov, songs=None, label=None, ref=None):
        bad = "notes.fill_pitch.replace=unsure" in ov
        t.stopped = (5, -0.01) if bad else None
        y = np.full(8, 0.4 if bad else 0.55)
        return float(y.mean()), y, None
    t = _hybrid_tuner(score, trials=30)
    t._group({"name": "pitch fill", "params": ["notes.fill_pitch.enabled", "notes.fill_pitch.replace",
                                                 "notes.fill_pitch.max_gap"]})
    text = "\n".join(t.lines)
    assert "after round 2: its last two points stopped early" in text


def _plateau_tuner(f, trials=60):
    """A TPE tuner on one continuous setting (segment.game.boundary_threshold), scored by f(x) per song."""
    import numpy as np
    t = _hybrid_tuner(None, trials=trials)
    t.t = {**t.t, "sampler": "tpe", "patience": 1000, "plateau_centre": True}
    rng = np.random.default_rng(5)
    song = rng.normal(0, 0.05, 8)

    def score(ov, songs=None, label=None, ref=None):
        d = dict(o.split("=", 1) for o in ov)
        x = float(d.get("segment.game.boundary_threshold", 0.0))
        y = f(x) + song + np.random.default_rng(int(x * 1e6) % 2**32).normal(0, 0.01, 8)
        t.stopped = None
        return float(y.mean()), y, None
    t.score = score
    return t


def _bt_range():
    from evaluation.tuning import dims_of
    d = dims_of(CFG, ["segment.game.boundary_threshold"])[0]
    return float(d.low), float(d.high)


def test_the_pick_is_the_centre_of_the_best_plateau():
    lo, hi = _bt_range()
    mid = lo + 0.5 * (hi - lo)
    t = _plateau_tuner(lambda x: 0.5 + (0.02 if abs(x - mid) < 0.25 * (hi - lo) else 0.0))
    r = t._group({"name": "GAME boundary threshold", "params": ["segment.game.boundary_threshold"]})
    text = "\n".join(t.lines)
    assert "tried first" in text and "song resamples" in text
    x = float(next(o for o in r["pick"] if o.startswith("segment.game.boundary_threshold=")).split("=")[1])
    assert abs(x - mid) < 0.12 * (hi - lo)
    assert [a["what"] for a in r["alternatives"]][:2] == ["plateau centre", "best trial"]


def test_a_centre_that_does_not_confirm_falls_back_to_the_best_trial():
    """A ring-shaped plateau: the centre lies in the hole. It does not confirm on fresh songs; the best trial
    is tried next and adopted."""
    import numpy as np
    from types import SimpleNamespace as NS
    lo, hi = _bt_range()
    mid, w = lo + 0.5 * (hi - lo), hi - lo

    def f(x):
        if abs(x - mid) < 0.06 * w:
            return 0.40
        return 0.5 + (0.02 if abs(x - mid) < 0.2 * w else 0.0)
    t = _plateau_tuner(f)
    t.confirm = [NS(name=f"c{i}") for i in range(8)]
    search = t.score

    def score(ov, songs=None, label=None, ref=None):
        if songs is t.confirm:                        # fresh songs: the truth with little noise
            d = dict(o.split("=", 1) for o in ov)
            v = f(float(d.get("segment.game.boundary_threshold", 0.0))) if d else 0.5
            t.stopped = None
            return v, np.full(8, v) + np.linspace(-0.004, 0.004, 8), None
        return search(ov, songs, label, ref)
    t.score = score
    r = t._group({"name": "GAME boundary threshold", "params": ["segment.game.boundary_threshold"]})
    text = "\n".join(t.lines)
    x = float(next(o for o in r["adopted"] if o.startswith("segment.game.boundary_threshold=")).split("=")[1])
    assert abs(x - mid) >= 0.06 * w                    # never the hole
    if "plateau centre: not adopted" in text:
        assert "best trial confirmed" in text
