"""Tests generated from config.yaml: every stage, every declared value, every tuning group.
A new stage or parameter is covered as soon as it is in the config."""

import dataclasses
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")]

import pipeline.stages  # noqa: E402,F401  (registers the stages)
from evaluation import plan as plan_mod  # noqa: E402
from pipeline import config  # noqa: E402
from pipeline.core import REGISTRY, load_preset  # noqa: E402

CFG = config.load(config.ROOT)
PLAN = plan_mod.load()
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


@pytest.mark.parametrize("group", [g["name"] for g in PLAN["tuning"]["groups"]])
def test_every_tuning_group_resolves_to_valid_values(group):
    """Dry run of a tuning group (experiments.yaml): its parameters have spaces in the config, the
    conditional search builds, and every value (with what it depends on) builds a valid pipeline."""
    g = next(x for x in PLAN["tuning"]["groups"] if x["name"] == group)
    tree = config.search(config.with_steps(CFG, g.get("with")), g["params"])
    assert tree

    def walk(node, pre):
        for key, sp in node.items():
            vals = list(sp) if isinstance(sp, (list, dict)) and not ({"low", "high"} & set(sp)) else [sp["low"], sp["high"]]
            for v in vals:
                ov = pre + [f"{key}={config._fmt(v)}"]
                load_preset(config.ROOT, ov).validate(INITIAL)
                if isinstance(sp, dict) and not ({"low", "high"} & set(sp)) and isinstance(sp[v], dict):
                    walk(sp[v], ov)
    walk(tree, list(g.get("with") or []))


def test_overlay_deep_merges(tmp_path):
    over = tmp_path / "o.yaml"
    over.write_text("base: config\nname: o\nstages: {notes.calibrate: {params: {offset: 0.01}}}\n"
                    "pipeline: {steps: [separate]}\n", encoding="utf-8")
    d = config.load(str(over))
    assert d["stages"]["notes.calibrate"]["params"]["offset"] == 0.01
    assert d["stages"]["notes.calibrate"]["params"]["end_extension"] == CFG["stages"]["notes.calibrate"]["params"]["end_extension"]
    assert d["pipeline"]["steps"] == ["separate"]          # lists replace


def test_override_values_read_back_with_their_type():
    import yaml
    for v in (1e-05, 0.00001, 3.2e-05, 0.5, 1e20, -0.07, 4, True, "pyphen"):
        assert yaml.safe_load(config._fmt(v)) == v, v
    p = load_preset(config.ROOT, [f"notes.line_breaks.prob_floor={config._fmt(1e-05)}"])
    assert next(st for st in p.stages if st.id == "notes.line_breaks").params.prob_floor == 1e-05


def test_every_experiment_configuration_builds_a_valid_pipeline():
    from evaluation import plan as plan_mod
    from evaluation.experiments import configs
    plan = plan_mod.load()
    for name, spec in plan["experiments"].items():
        for label, ov in configs(plan, spec, resolve=False).items():      # candidates: checked by name
            problems = load_preset(plan["config"], list(plan["evaluation"]["overrides"]) + ov).validate(INITIAL)
            assert not problems, (name, label, problems)


@pytest.mark.parametrize("name", ["experiments.yaml", "config.yaml"])
def test_no_duplicate_keys(name):
    """yaml.safe_load lets a later duplicate key win silently (a block pasted twice)."""
    import yaml

    class Strict(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
        dup = sorted({k for k in keys if keys.count(k) > 1}, key=str)
        assert not dup, f"{name}: duplicate keys {dup} (line {node.start_mark.line + 1})"
        return yaml.SafeLoader.construct_mapping(loader, node, deep)
    Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        yaml.load(f, Loader=Strict)
