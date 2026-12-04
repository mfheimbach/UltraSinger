"""The metric lab: a text metric (evaluation.textmetrics) tried on the stored measurements of a step,
before it is saved: per song the built-in value and the new one, per line the loss of both, and for
one line every parse step on both sides and the alignment with its costs. Nothing runs the pipeline.
"""
from __future__ import annotations

import yaml

from evaluation import lines, textmetrics as tm, usdx

CUSTOM_TEMPLATE = '''"""Your own parse steps for the text metrics (local: data/text_steps.py, not in git).

A step gets the tokens (Tok: text, t0, t1, line, src) and returns new ones; its keyword parameters with
defaults are the parameters metrics.yaml can set. The docstring is its help in the workbench. Saved
from the workbench, used at once.
"""
from evaluation.textmetrics import step


@step(min_len=2)
def drop_short(toks, min_len=2):
    """Leave out words shorter than min_len letters."""
    return [t for t in toks if len(t.text) >= min_len]
'''

BUILTIN = {"words": ("word_acc", "word accuracy"), "lyrics": ("lyrics_acc", "lyrics accuracy"),
           "syllables": ("syllable_wer", "1 - syllable word error rate")}


def steps_help() -> list[dict]:
    tm.load_custom()
    return [{"name": s.name, "params": s.defaults, "doc": s.doc, "custom": s.custom} for s in sorted(tm.STEPS.values(), key=lambda s: (s.custom, s.name))]


def _builtin(kind: str, gt, data) -> float | None:
    from evaluation.metrics import steps as sm
    from evaluation.restep import from_view
    v = sm.measure(kind, from_view(kind, data), gt, {})
    if kind == "syllables":
        return None if "syllable_wer" not in v else max(0.0, 1.0 - v["syllable_wer"])
    return v.get(BUILTIN[kind][0])


def _toks(ts) -> list:
    return [[t.text, None if t.t0 is None else round(t.t0, 2)] for t in ts]


def preview(plan: dict, text: str, metric: str, overrides: list[str], position: int, step: str,
            song: str | None = None, line: int | None = None) -> dict:
    from evaluation.songs import songs as select
    from evaluation.store import read_views
    try:
        defs = tm.check(yaml.safe_load(text) or {})
    except (ValueError, yaml.YAMLError) as e:
        return {"error": str(e)}
    if metric not in defs["text"]:
        return {"error": f"no text metric {metric!r} in the file", "metrics": sorted(defs["text"])}
    d = defs["text"][metric]
    root = plan["evaluation"]["results"]
    train = {s.name: s for s in select(plan, {"split": "train"})}
    out, kind, focus = [], None, None
    for name, sha, key in lines.runs(plan, overrides):
        s = train.get(name)
        views = read_views(root, name, sha, key) if s is not None and s.gt_sha() == sha else None
        e = next((v for v in views or [] if v["position"] == position and v["step"] == step), None)
        if e is None or e["artifact"] not in tm.KINDS:
            continue
        kind = e["artifact"]
        if kind not in d["on"]:
            return {"error": f"{metric} does not score {kind} (checkpoints: {d['on']})"}
        gt = usdx.read(s.txt)
        trace: dict = {}
        r = tm.evaluate(d, gt, kind, e["data"], trace)
        n_lines = len(lines._chart_lines(gt)[0])
        new = tm.line_losses(r, n_lines)
        old = lines.words_data(gt, e["data"]) if kind == "words" else lines.words_data(gt, [], plain=e["data"].get("plain", "")) \
            if kind == "lyrics" else None
        texts = [ln["words"] for ln in lines.words_data(gt, [], plain="")["lines"]]
        row = {"song": name, "builtin": _builtin(kind, gt, e["data"]), "score": r.score, "counts": r.counts,
               "chart_words": r.denom, "lines": [{"k": k, "words": texts[k] if k < len(texts) else "", "loss": new[k],
                                                  "old": round(sum(old["lines"][k]["loss"].values()), 3) if old else None}
                                                 for k in range(n_lines)]}
        out.append(row)
        if (song or out[0]["song"]) == name:
            focus = (row, gt, r, trace, new)
    if not out:
        return {"error": f"no stored measurement of {step} for this configuration: Measure it first"}
    row, gt, r, trace, new = focus or (out[0], None, None, None, None)
    if r is None:
        return {"kind": kind, "songs": out, "builtin_name": BUILTIN[kind][1]}
    k = line if line is not None else max(range(len(new)), key=lambda i: sum(new[i].values())) if new else 0
    t0 = min((t.t0 for t in r.chart if t.line == k and t.t0 is not None), default=None)
    t1 = max((t.t1 for t in r.chart if t.line == k and t.t1 is not None), default=None)

    def ours_in_line(ts):                       # timed: the tokens in the line's time span; untimed: none per stage
        if t0 is None:
            return []
        return [t for t in ts if t.t0 is not None and t0 - 0.3 <= t.t0 <= t1 + 0.3]
    stages = [{"step": n, "chart": _toks([t for t in cts if t.line == k]), "ours": _toks(ours_in_line(ots))}
              for (n, cts), (_, ots) in zip(trace["chart"], trace["ours"])]
    rows, last = [], 0
    for op, ri, hi, c in r.ops:
        if ri:
            last = r.chart[ri[0]].line
        if last != k:
            continue
        rows.append({"op": op, "chart": " ".join(r.chart[i].text for i in ri), "ours": " ".join(r.ours[j].text for j in hi),
                     "cost": round(c, 3)})
    return {"kind": kind, "songs": out, "builtin_name": BUILTIN[kind][1], "focus": {"song": row["song"], "line": k,
            "words": row["lines"][k]["words"] if k < len(row["lines"]) else "", "stages": stages, "align": rows,
            "timed": t0 is not None and any(t.t0 is not None for t in r.ours)}}


def save(plan: dict, text: str, version: str) -> dict:
    """metrics.yaml written after a check (backup of the old one under results/plans/); the plan's metrics updated."""
    import os
    import shutil
    import time

    from evaluation import metrics
    path = plan["metrics_path"]
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    if version and version != file_version(old):
        raise ValueError("metrics.yaml changed since it was opened: reload it first")
    defs = tm.check(yaml.safe_load(text) or {})
    if old:
        d = os.path.join(plan["evaluation"]["results"], "plans")
        os.makedirs(d, exist_ok=True)
        shutil.copy(path, os.path.join(d, f"metrics-{time.strftime('%Y%m%d-%H%M%S')}.yaml"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    plan["metrics"] = metrics.resolve({**{k: v for k, v in plan["metrics"].items() if k not in ("text", "headline")}, **defs})
    return {"version": file_version(text), "metrics_version": metrics.version(plan["metrics"])}


def file_version(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def custom_save(text: str) -> str | None:
    """data/text_steps.py written and loaded; the error or None."""
    import os
    os.makedirs(os.path.dirname(tm.CUSTOM_PATH), exist_ok=True)
    tmp = tm.CUSTOM_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, tm.CUSTOM_PATH)
    return tm.load_custom()
