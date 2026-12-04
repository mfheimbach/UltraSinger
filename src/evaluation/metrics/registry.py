"""The metric families and their parameters.

A family is a function (gt, pred, **params) -> {metric: value}, registered with its default
parameters. experiments.yaml can override them per family (`metrics:`); unknown names are refused.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Family:
    name: str
    fn: Callable
    defaults: dict = field(default_factory=dict)
    order: int = 0


FAMILIES: dict[str, Family] = {}


def family(name: str, order: int, **defaults):
    """Register a metric family with its default parameters."""
    def wrap(fn):
        FAMILIES[name] = Family(name, fn, defaults, order)
        return fn
    return wrap


PASSED = ("text", "headline")   # metrics.yaml's text metrics (evaluation.textmetrics, checked there), passed through


def resolve(params: dict | None) -> dict:
    """Defaults with the given overrides ({family: {param: value}}); nested dicts (weights) merge key by key.
    Unknown families, parameters or keys raise ValueError. The text metrics pass through."""
    out = {n: copy.deepcopy(f.defaults) for n, f in FAMILIES.items()}
    for k in PASSED:
        if k in (params or {}):
            out[k] = params[k]
    for fam, over in (params or {}).items():
        if fam in PASSED:
            continue
        if fam not in FAMILIES:
            raise ValueError(f"metrics: no family {fam!r} (families: {sorted(FAMILIES)})")
        for k, v in (over or {}).items():
            if k not in out[fam]:
                raise ValueError(f"metrics.{fam}: no parameter {k!r} (parameters: {sorted(out[fam])})")
            if isinstance(out[fam][k], dict):
                unknown = set(v) - set(out[fam][k])
                if unknown:
                    raise ValueError(f"metrics.{fam}.{k}: unknown keys {sorted(unknown)}")
                out[fam][k] = {**out[fam][k], **v}
            else:
                out[fam][k] = v
    return out
