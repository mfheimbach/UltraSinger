"""The one configuration file (config.yaml): everything except shim code.

    name: best
    base: other.yaml            # optional: deep-merged under this file (mappings merge, lists replace)
    stages:
      <stage>:
        resources: {device: gpu|cpu}      # gpu: runs on CUDA in its own worker process
        cache: true|false                 # keep results on disk, shared between runs and configurations
        cache_code: modules|stage         # what code keys the cache: the shim and every module it uses
                                          # (default), or the shim only (expensive stages; stale warning)
        chaos: {seed: <param>}            # random stage: the noise measurement re-rolls this parameter
        params:
          <param>: <value>                # short form
          <param>: {value: v, doc: "...", space: [a, b] | {low, high, log}, when: {<param>: v}}
    pipeline:
      steps: [<stage> | {use, id?, enabled?, params?, inputs?, outputs?, space: {enabled|use: ...}}]
    evaluation: {sets: {name: folder}, protected, gt_language, overrides, results, work, flush_every}
    checks: {soak: {songs, max_gpu_growth_mb, max_ram_growth_mb}}
    tuning: {name, songs: {train: {set, n, seed}, holdout: {set}}, folds, objective, ...,
             groups: [{name, params: [step.param, ...], sampler?, trials?}]}
    experiments: {<name>: {songs: {set, n?, seed?}, configs?: {label: [overrides]}, sweeps?: {step.param: [values]},
                  replicates?: {engines: [<stage>], seeds: [...]}, reference?: label, report: [summary|paired|noise]}}
    runner: {isolate, recycle_calls, memory_growth, gpu_share, cpu_workers, ram_share, timeout: {factor, min_s, first_call_s}}

Spaces sit at the parameter; tuning groups only name parameters. Inside a group, the parameters of a
step whose `enabled` is in the group are searched only with the step on, and a parameter with
`when: {p: v}` only when its stage's `p` (also in the group) is v.
Pipelines are built from it through pipeline.core.resolve_preset (presets may name it as `base: best`).
"""

from __future__ import annotations

import copy
import os

import yaml

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config.yaml")
NAMES = ("best", "config")      # preset names that mean the root config


def is_config(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("stages"), dict) and "pipeline" in data


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load(path_or_dict, _seen: tuple = ()) -> dict:
    """The config with its `base` chain merged in."""
    if isinstance(path_or_dict, dict):
        data, here = copy.deepcopy(path_or_dict), os.getcwd()
    else:
        with open(path_or_dict, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        here = os.path.dirname(os.path.abspath(path_or_dict))
    if data.get("base"):
        b = data.pop("base")
        bp = ROOT if b in NAMES else (b if os.path.isabs(b) else os.path.join(here, b))
        if not bp.endswith(".yaml"):
            bp += ".yaml"
        if bp in _seen:
            raise ValueError(f"config base chain loops through {bp}")
        data = deep_merge(load(bp, _seen + (bp,)), data)
    return data


def _entry(e) -> dict:
    return e if isinstance(e, dict) and "value" in e else {"value": e}


def _steps(data: dict) -> list[dict]:
    return [{"use": s} if isinstance(s, str) else dict(s) for s in data["pipeline"]["steps"]]


def to_preset(data: dict) -> dict:
    """{name, params, steps, overrides, resources} for pipeline.core (values only)."""
    params = {st: {p: _entry(e)["value"] for p, e in (d.get("params") or {}).items()}
              for st, d in data["stages"].items()}
    steps = [{k: v for k, v in s.items() if k != "space"} for s in _steps(data)]
    return {"name": data.get("name", "config"), "params": params, "steps": steps,
            "overrides": list(data.get("overrides") or []), "resources": resources(data),
            "runner": data.get("runner")}


def resources(data: dict) -> dict:
    """{stage: {device, cache}}: device gpu|cpu; cache: results kept on disk and shared between runs and
    configurations (cheap stages are recomputed instead; None = the shim's own setting)."""
    return {st: {"device": (d.get("resources") or {}).get("device", "cpu"), "cache": d.get("cache"),
                 "cache_code": d.get("cache_code", "modules")} for st, d in data["stages"].items()}


def chaos_param(data: dict, stage: str) -> str | None:
    return ((data["stages"].get(stage) or {}).get("chaos") or {}).get("seed")


def _step(data: dict, step_id: str) -> dict:
    for s in _steps(data):
        if (s.get("id") or s["use"]) == step_id:
            return s
    raise KeyError(f"config: no step '{step_id}' in pipeline.steps")


def space(data: dict, key: str) -> tuple:
    """(space, when) of 'step.attr': the step's own space for enabled/use, else the stage parameter's."""
    step_id, attr = key.rsplit(".", 1)
    s = _step(data, step_id)
    if attr in (s.get("space") or {}):
        return s["space"][attr], None
    entry = (data["stages"].get(s["use"], {}).get("params") or {}).get(attr)
    if entry is None:
        raise KeyError(f"config: stage {s['use']} has no parameter '{attr}' ({key})")
    e = _entry(entry)
    if "space" not in e:
        raise KeyError(f"config: {key} has no space")
    return e["space"], e.get("when")


def search(data: dict, keys: list[str]) -> dict:
    """A tuning group's parameters -> the tuner's nested search dict (conditionals from enabled/when)."""
    keys = list(keys)
    sp = {k: space(data, k) for k in keys}
    parent = {}
    for k in keys:
        step_id, attr = k.rsplit(".", 1)
        on = f"{step_id}.enabled"
        if attr not in ("enabled", "use") and on in sp:
            parent[k] = (on, True)
        elif sp[k][1]:
            (p, v), = sp[k][1].items()
            if f"{step_id}.{p}" in sp:
                parent[k] = (f"{step_id}.{p}", v)

    def node(k):
        s, _ = sp[k]
        kids = [c for c in keys if parent.get(c, (None,))[0] == k]
        if not kids:
            return s
        if not isinstance(s, list):
            raise ValueError(f"config: {k} has dependent parameters, so its space must be a list of values")
        return {v: {c: node(c) for c in kids if parent[c][1] == v} for v in s}

    return {k: node(k) for k in keys if k not in parent}


def tune_spec(data: dict, path: str | None = None) -> dict:
    """The tuner's spec (eval/tune.py, its own format until the tuner runs on the engine) from the
    config's `tuning`, `evaluation` and `checks` sections."""
    t = copy.deepcopy(data["tuning"])
    groups = t.pop("groups")
    ev = data["evaluation"]
    songs, folds = t.pop("songs"), t.pop("folds")
    base = "best" if path is None or os.path.abspath(path) == ROOT else path
    soak = data["checks"]["soak"]
    spec = {**t, "base": base, "stages": [], "overrides": list(ev["overrides"]),
            "data": {"train": ev["sets"][songs["train"]["set"]], "holdout": ev["sets"][songs["holdout"]["set"]],
                     "folds": folds, "gt_language": ev["gt_language"]},
            "train_songs": songs["train"].get("n", "all"), "train_songs_seed": songs["train"].get("seed", 0),
            "preflight": {"soak_songs": soak["songs"], "max_gpu_growth_mb": soak["max_gpu_growth_mb"],
                          "max_ram_growth_mb": soak["max_ram_growth_mb"]},
            "chaos": {st: chaos_param(data, st) for st in data["stages"] if chaos_param(data, st)}}
    for g in groups:
        out = {k: v for k, v in g.items() if k != "params"}
        out["search"] = search(data, g["params"])
        spec["stages"].append(out)
    noise = (data.get("experiments") or {}).get("noise")
    if noise:
        spec["noise"] = dict(noise["replicates"])
    return spec


def space_values(data: dict) -> list[tuple[str, object, list[str]]]:
    """Every declared value to test: (key, value, overrides) for each choice and each range end of every
    space; the overrides switch on what the value depends on (its step, its `when`)."""
    out = []
    for s in _steps(data):
        sid = s.get("id") or s["use"]
        for attr, sp in (s.get("space") or {}).items():
            vals = list(sp) if attr == "use" else sp
            for v in vals:
                extra = []
                if attr == "use" and isinstance(sp, dict):
                    extra = [f"{k}={str(vv[0]).lower() if isinstance(vv[0], bool) else vv[0]}"
                             for k, vv in (sp[v] or {}).items()]
                out.append((f"{sid}.{attr}", v, extra + [f"{sid}.{attr}={_fmt(v)}"]))
        for p, e in ((data["stages"].get(s["use"]) or {}).get("params") or {}).items():
            e = _entry(e)
            if "space" not in e:
                continue
            sp = e["space"]
            vals = [sp["low"], sp["high"]] if isinstance(sp, dict) else sp
            pre = [f"{sid}.enabled=true"] if not s.get("enabled", True) else []
            pre += [f"{sid}.{wp}={_fmt(wv)}" for wp, wv in (e.get("when") or {}).items()]
            for v in vals:
                out.append((f"{sid}.{p}", v, pre + [f"{sid}.{p}={_fmt(v)}"]))
    return out


def _fmt(v) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)
