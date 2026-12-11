"""The effective configuration (config.yaml): every value, the step order, how stages run, history.

    name: config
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

Spaces sit at the parameter; tuning groups (experiments.yaml) only name parameters. Inside a group, the parameters of a
step whose `enabled` is in the group are searched only with the step on, and a parameter with
`when: {p: v}` only when its stage's `p` (also in the group) is v.
Pipelines are built from it through pipeline.core.resolve_preset (presets name it as `base: config`).
"""

from __future__ import annotations

import copy
import os

import yaml

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config.yaml")
NAMES = ("config",)      # preset name that means the root config


def is_config(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("stages"), dict) and "pipeline" in data


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load(path_or_dict, _seen: tuple = ()) -> dict:
    """The config with its `base` chain merged in. `_sources`: stage -> param -> name of the file that
    set the value last (shown by --show-config)."""
    if isinstance(path_or_dict, dict):
        data, here = copy.deepcopy(path_or_dict), os.getcwd()
        label = data.get("name", "config")
    else:
        with open(path_or_dict, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        here = os.path.dirname(os.path.abspath(path_or_dict))
        label = data.get("name") or os.path.splitext(os.path.basename(path_or_dict))[0]
    own = {st: {p: label for p in (d or {}).get("params") or {}} for st, d in (data.get("stages") or {}).items()}
    if data.get("base"):
        b = data.pop("base")
        bp = ROOT if b in NAMES else (b if os.path.isabs(b) else os.path.join(here, b))
        if not bp.endswith(".yaml"):
            bp += ".yaml"
        if bp in _seen:
            raise ValueError(f"config base chain loops through {bp}")
        base = load(bp, _seen + (bp,))
        sources = base.pop("_sources")
        data = deep_merge(base, data)
        for st, ps in own.items():
            sources.setdefault(st, {}).update(ps)
        own = sources
    if not is_config(data):
        raise ValueError(f"{path_or_dict if isinstance(path_or_dict, str) else 'config'}: not a configuration "
                         "(needs stages and pipeline, or a base that has them)")
    data["_sources"] = own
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


def with_steps(data: dict, overrides: list[str] | None) -> dict:
    """A copy of the configuration with the step swaps and switches among the overrides applied
    (step.use=stage, step.enabled=bool): what a tuning run in that configuration searches over."""
    out = copy.deepcopy(data)
    steps = out["pipeline"]["steps"]
    for ov in overrides or []:
        key, _, value = ov.partition("=")
        step_id, attr = key.rsplit(".", 1) if "." in key else (key, "")
        if attr not in ("use", "enabled"):
            continue
        for i, s in enumerate(steps):
            s = {"use": s} if isinstance(s, str) else s
            if (s.get("id") or s["use"]) == step_id:
                if attr == "use" and "id" not in s:
                    s["id"] = step_id
                s[attr] = value if attr == "use" else yaml.safe_load(value)
                if attr == "enabled" and not isinstance(s[attr], bool):
                    raise ValueError(f"config: {ov}: enabled takes true or false")
                steps[i] = s
                break
        else:
            raise KeyError(f"config: no step '{step_id}' in pipeline.steps ({ov})")
    return out


def chaos_param(data: dict, stage: str) -> str | None:
    return ((data["stages"].get(stage) or {}).get("chaos") or {}).get("seed")


def declared_engines(data: dict) -> dict[str, list[str]]:
    """{step id: [stage, ...]}: the engines a step's search space names (space: use:)."""
    out = {}
    for s in _steps(data):
        use = (s.get("space") or {}).get("use")
        if use:
            out[s.get("id") or s["use"]] = [s["use"], *[u for u in use if u != s["use"]]]
    return out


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


def check_spaces(keys: list[str], spaces: dict | None) -> None:
    """A tuning group's own spaces (over the configuration's): for its parameters only, each a
    non-empty list of values or {low, high[, log]} with low < high (and low > 0 for log)."""
    for k, sp in (spaces or {}).items():
        if k not in keys:
            raise ValueError(f"space for {k}: not one of the group's parameters {list(keys)}")
        if isinstance(sp, list):
            if not sp:
                raise ValueError(f"space for {k}: an empty list")
        elif isinstance(sp, dict) and {"low", "high"} <= set(sp) and set(sp) <= {"low", "high", "log"}:
            lo, hi = sp["low"], sp["high"]
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lo, hi)) or not lo < hi:
                raise ValueError(f"space for {k}: needs numbers with low < high, got {lo}..{hi}")
            if sp.get("log") and lo <= 0:
                raise ValueError(f"space for {k}: a log range needs low > 0")
        else:
            raise ValueError(f"space for {k}: a list of values or {{low, high[, log]}}, got {sp!r}")


def search(data: dict, keys: list[str], spaces: dict | None = None) -> dict:
    """A tuning group's parameters -> the tuner's nested search dict (conditionals from enabled/when).
    spaces: the group's own spaces for some parameters (in place of the configuration's)."""
    keys = list(keys)
    check_spaces(keys, spaces)
    sp = {k: ((spaces[k], space(data, k)[1]) if k in (spaces or {}) else space(data, k)) for k in keys}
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
    """A value as an override reads it back (YAML): str(1e-05) is '1e-05', which YAML reads as text."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return yaml.safe_dump(v).split("\n")[0]
    return str(v)
