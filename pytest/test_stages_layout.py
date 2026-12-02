"""The stage packages: every stage in a domain package, every input something can provide."""
import os

import pipeline.stages  # noqa: F401  (registers the stages)
from pipeline.core import REGISTRY
from pipeline.stages import DOMAINS

INITIAL = {"audio.mix", "media"}
ORACLE = {"chart"}                      # the reference chart: oracle runs only (us show --chart)


def _stages():
    return {n: c for n, c in REGISTRY.items() if not n.startswith("test.")}


def test_every_stage_lives_in_a_domain_package_named_after_it():
    for name, cls in _stages().items():
        assert cls.domain() in DOMAINS, f"{name}: module {cls.__module__} is in no domain package"
        assert cls.__module__.rsplit(".", 1)[1] == name.replace(".", "_"), f"{name}: file {cls.__module__}"


def test_every_input_can_be_provided():
    produced = set(INITIAL) | ORACLE
    for cls in _stages().values():
        produced |= {v.lstrip("@") for v in cls.outputs.values()}
    for name, cls in _stages().items():
        for slot, spec in cls.inputs.items():
            if slot in cls.optional_inputs:
                continue
            assert set(spec.split("|")) & produced, f"{name}: input {slot} ({spec}) is written by no stage"


def test_no_stray_modules_outside_the_domain_packages():
    here = os.path.dirname(pipeline.stages.__file__)
    assert sorted(f for f in os.listdir(here) if f.endswith(".py")) == ["__init__.py"]
