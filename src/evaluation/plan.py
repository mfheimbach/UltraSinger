"""The experiment plan (experiments.yaml): how we measure and what we ask, on top of the effective
configuration (config.yaml, which it names).

    plan = load("experiments.yaml")   # {"config": <loaded config>, "songs", "evaluation", "objective", ...}
    verify(plan)                      # every experiment configuration and tuning group builds and type-checks

The workbench edits the file as text: check_text() before save_text() (which keeps the old file),
add_config() writes a configuration into an experiment with the file's comments kept.
"""

from __future__ import annotations

import hashlib
import io
import os
import time

import yaml

from pipeline import config

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "experiments.yaml")
REQUIRED = ("config", "songs", "evaluation", "objective", "checks", "experiments")


def fewer_songs(plan: dict, n: int, experiment: str | None = None) -> None:
    """The same run on n songs: a changed pipeline runs small, then medium, then at the plan's size.
    Only the number of songs changes (tuning: its songs, confirm songs and holdout); results are real charts, kept
    in the store, and a tuning candidate below the plan's size is never adoptable."""
    plan["songs_override"] = n
    if experiment and experiment in plan["experiments"]:
        plan["experiments"][experiment]["songs"]["n"] = n
    t = plan["tuning"]
    t["plan_songs"] = int(t["songs"].get("n") or 0)
    t["songs"] = {**t["songs"], "n": n}
    t["holdout"] = {**t["holdout"], "n": n}
    if t.get("confirm"):
        t["confirm"] = {**t["confirm"], "n": min(n, int(t["confirm"].get("n") or n))}
    t["probe_songs"] = min(int(t["probe_songs"]), n)


def pick_songs(plan: dict, names: list[str], experiment: str | None = None) -> None:
    """The same run on these train songs (picked in the workbench): like fewer songs, never adoptable."""
    plan["songs_override"] = len(names)
    if experiment and experiment in plan["experiments"]:
        sel = plan["experiments"][experiment]["songs"]
        sel.pop("n", None)
        sel["names"] = list(names)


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
    plan["plan_path"] = os.path.abspath(path)
    for key in ("catalog", "labels"):
        if plan["songs"].get(key):
            plan["songs"][key] = os.path.join(here, os.path.expanduser(plan["songs"][key]))
    for key in ("results", "work"):
        plan["evaluation"][key] = os.path.join(here, plan["evaluation"][key])
    from evaluation import metrics, textmetrics
    plan["metrics_path"] = os.path.join(here, "metrics", "text")
    try:                                                       # text metrics (metrics/text)
        text = textmetrics.params_for(plan["metrics_path"])
    except textmetrics.MetricsError as e:                      # loudly, but the workbench still opens to fix it
        import logging
        plan["metrics_error"] = f"metrics/text/{e.where()}: {e}" if e.file else f"metrics/text: {e}"
        logging.getLogger("ultrasinger.plan").warning(f"{plan['metrics_error']} (text metrics left out)")
        text = {}
    plan["metrics"] = {**(plan.get("metrics") or {}), **text}
    plan["metrics"] = metrics.resolve(plan.get("metrics"))     # defaults + overrides; unknown names refused
    from evaluation.rescore import variants
    variants(plan)                                             # metric variants: same check
    return plan


INITIAL = {"audio.mix", "media"}


def verify(plan: dict) -> None:
    """Raise ValueError naming the first experiment configuration or tuning group that does not build
    or type-check (unknown step or parameter, a step without its inputs, a search space missing)."""
    import pipeline.stages  # noqa: F401  (registers the stages)
    from evaluation.experiments import configs
    from evaluation.tuning import dims_of
    from pipeline.core import load_preset
    base = list(plan["evaluation"].get("overrides") or [])
    cfg = plan["config"]

    def check(where: str, overrides: list[str]) -> None:
        try:
            problems = load_preset(cfg, base + list(overrides)).validate(INITIAL)
        except (KeyError, ValueError) as e:
            raise ValueError(f"{where}: {e}") from None
        if problems:
            raise ValueError(f"{where}: " + "; ".join(problems))

    check("configuration", [])
    for name, spec in plan["experiments"].items():
        try:
            labelled = configs(plan, spec, resolve=False)
        except (KeyError, ValueError) as e:
            raise ValueError(f"experiment {name}: {e}") from None
        for label, overrides in labelled.items():
            check(f"experiment {name}, {label}", overrides)
    for g in plan.get("tuning", {}).get("groups") or []:
        check(f"tuning group {g.get('name')}", g.get("with") or [])
        try:
            dims_of(config.with_steps(cfg, g.get("with")), g["params"], g.get("spaces"))
            for k in ("trials", "patience"):
                if g.get(k) is not None and (not isinstance(g[k], int) or isinstance(g[k], bool) or g[k] < 1):
                    raise ValueError(f"{k}: a whole number above 0, got {g[k]!r}")
        except (KeyError, ValueError) as e:
            raise ValueError(f"tuning group {g.get('name')}: {e}") from None


def version(text: str) -> str:
    """What a save must name: the file as it was read (refuses to overwrite edits made elsewhere)."""
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def check_text(text: str, path: str = ROOT) -> dict:
    """The plan this text would load as (resolved next to path, so its relative paths hold), verified.
    Raises ValueError with what is wrong (a YAML error names its line)."""
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"YAML: {e}") from None
    here = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(here, f".{os.path.basename(path)}.check-{os.getpid()}-{time.time_ns()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            p = load(tmp)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(str(e).replace(tmp, os.path.basename(path))) from None
        p["plan_path"] = os.path.abspath(path)
        verify(p)
        return p
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def save_text(text: str, expected: str, path: str = ROOT, keep: str | None = None) -> dict:
    """Check, keep the current file (keep/<name>-<time>.yaml), write the new one; the loaded plan.
    expected: version() of the text the edit started from."""
    with open(path, encoding="utf-8") as f:
        current = f.read()
    if version(current) != expected:
        raise ValueError(f"{os.path.basename(path)} changed on disk since it was opened: reload it first")
    p = check_text(text, path)
    if text == current:
        return p
    if keep:
        os.makedirs(keep, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        name, n = f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}", 1
        while os.path.exists(os.path.join(keep, f"{name}{'' if n == 1 else f'-{n}'}.yaml")):    # two saves in a second
            n += 1
        with open(os.path.join(keep, f"{name}{'' if n == 1 else f'-{n}'}.yaml"), "w", encoding="utf-8") as f:
            f.write(current)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return p


def add_config(text: str, experiment: str, name: str, overrides: list[str]) -> str:
    """The text with configuration `name: [overrides]` in experiment's configs (comments kept)."""
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    ry, doc = _ruamel(text)
    exps = doc.get("experiments") or {}
    if experiment not in exps:
        raise ValueError(f"no experiment {experiment!r}")
    if not name or not all(c.isalnum() or c in "_-." for c in name):
        raise ValueError("configuration name: letters, digits, _ - .")
    if exps[experiment].get("configs") is None:
        exps[experiment]["configs"] = CommentedMap()
    if name in exps[experiment]["configs"]:
        raise ValueError(f"experiment {experiment} has a configuration {name!r} already")
    seq = CommentedSeq(list(overrides))
    seq.fa.set_flow_style()
    exps[experiment]["configs"][name] = seq
    return _dump(ry, doc)


def set_group(text: str, name: str, spaces: dict | None, trials: int | None, patience: int | None) -> str:
    """The text with tuning group `name`'s own spaces, trials and patience set (None: the plan's
    defaults, the key removed); comments kept."""
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    ry, doc = _ruamel(text)
    groups = (doc.get("tuning") or {}).get("groups") or []
    g = next((x for x in groups if x.get("name") == name), None)
    if g is None:
        raise ValueError(f"no tuning group {name!r}")
    for key, value in (("trials", trials), ("patience", patience)):
        if value is None:
            g.pop(key, None)
        else:
            g[key] = int(value)
    if spaces:
        m = CommentedMap()
        for k, sp in spaces.items():
            if isinstance(sp, list):
                v = CommentedSeq(sp)
            else:
                v = CommentedMap((kk, sp[kk]) for kk in ("low", "high", "log") if kk in sp)
            v.fa.set_flow_style()
            m[k] = v
        g["spaces"] = m
    else:
        g.pop("spaces", None)
    return _dump(ry, doc)


def _ruamel(text: str):
    from ruamel.yaml import YAML
    ry = YAML()
    ry.preserve_quotes = True
    ry.width = 4096                         # no re-wrapping of long lines
    ry.indent(mapping=2, sequence=2, offset=0)
    return ry, ry.load(text)


def _dump(ry, doc) -> str:
    out = io.StringIO()
    ry.dump(doc, out)
    return out.getvalue()
