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


def smoke(plan: dict, n: int, experiment: str | None = None) -> None:
    """A smoke run: the same commands on n songs and few trials, to see that a changed pipeline works
    before the long run. Its results are real charts (kept in the store) but never adoptable."""
    plan["smoke"] = n
    if experiment and experiment in plan["experiments"]:
        plan["experiments"][experiment]["songs"]["n"] = n
    t = plan["tuning"]
    t["songs"] = {**t["songs"], "n": n}
    t["holdout"] = {**t["holdout"], "n": n}
    t["probe_songs"] = min(int(t["probe_songs"]), n)
    t["noise_seeds"] = list(t["noise_seeds"])[:2]
    t["trials"], t["patience"], t["patience_per_dim"] = min(int(t["trials"]), 4), 2, 1
    for g in t["groups"]:
        if "trials" in g:
            g["trials"] = min(int(g["trials"]), 4)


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
