"""The experiment plan (experiments.yaml): how we measure and what we ask, on top of the effective
configuration (config.yaml, which it names).

    plan = load("experiments.yaml")   # {"config": <loaded config>, "songs", "evaluation", "objective", ...}
"""

from __future__ import annotations

import os

import yaml

from pipeline import config

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "experiments.yaml")
REQUIRED = ("config", "songs", "evaluation", "objective", "checks", "experiments")


def fewer_songs(plan: dict, n: int, experiment: str | None = None) -> None:
    """The same run on n songs: a changed pipeline runs small, then medium, then at the plan's size.
    Only the number of songs changes (tuning: its songs and its holdout); results are real charts, kept
    in the store, and a tuning candidate below the plan's size is never adoptable."""
    plan["songs_override"] = n
    if experiment and experiment in plan["experiments"]:
        plan["experiments"][experiment]["songs"]["n"] = n
    t = plan["tuning"]
    t["plan_songs"] = int(t["songs"].get("n") or 0)
    t["songs"] = {**t["songs"], "n": n}
    t["holdout"] = {**t["holdout"], "n": n}
    t["probe_songs"] = min(int(t["probe_songs"]), n)


def load(path: str = ROOT, config_path: str | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in plan]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    here = os.path.dirname(os.path.abspath(path))
    cpath = config_path or os.path.join(here, plan["config"])
    plan["config"] = config.load(cpath)
    plan["config_path"] = cpath
    for key in ("catalog",):
        plan["songs"][key] = os.path.join(here, plan["songs"][key])
    for key in ("results", "work"):
        plan["evaluation"][key] = os.path.join(here, plan["evaluation"][key])
    from evaluation import metrics
    plan["metrics"] = metrics.resolve(plan.get("metrics"))     # defaults + overrides; unknown names refused
    from evaluation.rescore import variants
    variants(plan)                                             # metric variants: same check
    return plan
