"""Tests generated from config.yaml: every stage, every declared value, every tuning group.
A new stage or parameter is covered as soon as it is in the config."""

import dataclasses
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "eval")]

import pipeline.stages  # noqa: E402,F401  (registers the stages)
import tune  # noqa: E402
from pipeline import config  # noqa: E402
from pipeline.core import REGISTRY, load_preset  # noqa: E402

CFG = config.load(config.ROOT)
INITIAL = {"audio.mix", "media", "chart", "lyrics.text"}


def test_every_stage_has_a_config_entry_with_exactly_its_parameters():
    for name, cls in REGISTRY.items():
        if name.startswith("test."):
            continue
        assert name in CFG["stages"], f"config.yaml: no entry for stage {name}"
        fields = {f.name for f in dataclasses.fields(cls.Params)}
        declared = set((CFG["stages"][name].get("params") or {}))
        assert declared == fields, f"{name}: config has {sorted(declared - fields)} extra, {sorted(fields - declared)} missing"


def test_config_names_only_registered_stages_and_valid_resources():
    for name, d in CFG["stages"].items():
        assert name in REGISTRY, f"config.yaml: unknown stage {name}"
        assert (d.get("resources") or {}).get("device", "cpu") in ("cpu", "gpu"), name
        assert isinstance(d.get("cache"), bool), f"{name}: cache true|false missing"
        assert d.get("cache_code", "modules") in ("modules", "stage"), name
        seed = config.chaos_param(CFG, name)
        assert seed is None or seed in (d.get("params") or {}), f"{name}: chaos seed {seed} is no parameter"


def test_gpu_stages_run_isolated():
    p = load_preset(config.ROOT)
    for st in p.stages:
        assert st.gpu_model == (config.resources(CFG)[st.name]["device"] == "gpu"), st.id
        assert st.cache == CFG["stages"][st.name]["cache"], st.id


@pytest.mark.parametrize("key,value,overrides", config.space_values(CFG),
                         ids=lambda x: str(x) if not isinstance(x, list) else "")
def test_every_declared_value_builds_a_valid_pipeline(key, value, overrides):
    load_preset(config.ROOT, overrides).validate(INITIAL)


def test_tuning_spec_is_complete():
    spec = config.tune_spec(CFG)
    tune.validate_spec(spec)
    assert spec["base"] == "best"


@pytest.mark.parametrize("group", [g["name"] for g in CFG["tuning"]["groups"]])
def test_every_tuning_group_lays_out_on_the_base(group, monkeypatch):
    """Dry run of a group: its dims parse, find their steps (also steps the base disables) and split
    into expensive / cheap without error; every dim value builds a valid pipeline."""
    monkeypatch.setattr(tune, "step_cost", lambda name: 0.01)
    g = next(x for x in config.tune_spec(CFG)["stages"] if x["name"] == group)
    dims = tune.parse_search(g["search"])

    class Ev:
        @staticmethod
        def pipeline(ov, name):
            return load_preset(config.ROOT, list(ov))
    tune.split_dims(tune.layout_pipeline(Ev, "song", dims), dims, 3.0, 1.0)
    for d in dims:
        for v in (d.choices if d.kind == "choice" else [d.low, d.high]):
            parent = [f"{d.parent[0]}={str(d.parent[1]).lower()}"] if d.parent else []
            load_preset(config.ROOT, parent + [d.override(v)]).validate(INITIAL)


def test_overlay_deep_merges(tmp_path):
    over = tmp_path / "o.yaml"
    over.write_text("base: best\nname: o\nstages: {notes.calibrate: {params: {offset: 0.01}}}\n"
                    "pipeline: {steps: [separate]}\n", encoding="utf-8")
    d = config.load(str(over))
    assert d["stages"]["notes.calibrate"]["params"]["offset"] == 0.01
    assert d["stages"]["notes.calibrate"]["params"]["end_extension"] == CFG["stages"]["notes.calibrate"]["params"]["end_extension"]
    assert d["pipeline"]["steps"] == ["separate"]          # lists replace
