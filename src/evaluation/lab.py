"""The metric lab: text_metrics.py (evaluation.textmetrics) tried on the stored measurements of a step
before it is saved: per song the built-in value and yours with your categories, per line both losses,
and for one line your judgements, the tokens your function got and what it printed. No pipeline run.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import os
import shutil
import time

from evaluation import lines, textmetrics as tm, usdx

BUILTIN = {"words": ("word_acc", "word accuracy"), "lyrics": ("lyrics_acc", "lyrics accuracy"),
           "syllables": ("syllable_wer", "1 - syllable word error rate")}


def helpers() -> list[dict]:
    """The helpers text_metrics.py can use, with their signatures and docs (the editor's reference)."""
    out = []
    for name in tm.__all__:
        obj = getattr(tm, name)
        try:
            sig = str(inspect.signature(obj)) if callable(obj) and not inspect.isclass(obj) else ""
        except (TypeError, ValueError):
            sig = ""
        out.append({"name": name, "sig": sig, "doc": inspect.getdoc(obj) or ""})
    return out


def file_version(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _builtin(kind: str, gt, data) -> float | None:
    from evaluation.metrics import steps as sm
    from evaluation.restep import from_view
    v = sm.measure(kind, from_view(kind, data), gt, {})
    if kind == "syllables":
        return None if "syllable_wer" not in v else max(0.0, 1.0 - v["syllable_wer"])
    return v.get(BUILTIN[kind][0])


def _err(e: tm.MetricsError) -> dict:
    return {"error": str(e), "line": e.line}


def preview(plan: dict, code: str, metric: str, overrides: list[str], position: int, step: str,
            song: str | None = None, line: int | None = None) -> dict:
    from evaluation.songs import songs as select
    from evaluation.store import read_views
    try:
        found, _head = tm.compile_text(code)
    except tm.MetricsError as e:
        return _err(e)
    if metric not in found:
        return {"error": f"no @metric named {metric!r} in the file", "metrics": sorted(found)}
    m = found[metric]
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
        if kind not in m.checkpoints:
            return {"error": f"{metric} scores {list(m.checkpoints)}, not {kind} (@metric(checkpoints=...))"}
        gt = usdx.read(s.txt)
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                r = tm.evaluate(m, gt, kind, e["data"])
        except tm.MetricsError as err:
            return {**_err(err), "song": name, "printed": printed.getvalue()[-4000:]}
        n_lines = len(lines._chart_lines(gt)[0])
        new = tm.line_losses(r, n_lines)
        old = lines.words_data(gt, e["data"]) if kind == "words" else lines.words_data(gt, [], plain=e["data"].get("plain", "")) \
            if kind == "lyrics" else None
        texts = ["".join(gt.notes[i].text for i in ix).strip() for ix in lines._chart_lines(gt)[0]]
        row = {"song": name, "builtin": _builtin(kind, gt, e["data"]), "score": r.score, "denom": r.denom,
               "categories": {c: [n, round(100 * cost / r.denom, 2) if r.denom else 0.0] for c, (n, cost) in r.categories.items()},
               "lines": [{"k": k, "words": texts[k], "loss": new[k],
                          "old": round(sum(old["lines"][k]["loss"].values()), 3) if old else None} for k in range(n_lines)]}
        out.append(row)
        if (song or out[0]["song"]) == name:
            focus = (row, gt, r, kind, e["data"], printed.getvalue())
    if not out:
        return {"error": f"no stored measurement of {step} for this configuration: Measure it first"}
    if focus is None:
        return {"kind": kind, "songs": out, "builtin_name": BUILTIN[kind][1]}
    row, gt, r, kind, data, printed = focus
    tot = [sum(x.values()) for x in tm.line_losses(r, len(row["lines"]))]
    k = line if line is not None else (max(range(len(tot)), key=lambda i: tot[i]) if tot else 0)
    js, last = [], 0
    for j in r.judgements:
        if j.chart:
            last = j.chart[0].line
        if last == k:
            js.append({"category": j.category, "cost": round(j.cost, 4), "points": round(100 * j.cost / r.denom, 3) if r.denom else 0,
                       "chart": " ".join(t.text for t in j.chart), "ours": " ".join(t.text for t in j.ours), "note": j.note})
    ct = [t for t in tm.chart_tokens(gt) if t.line == k]
    t0 = min((t.t0 for t in ct if t.t0 is not None), default=None)
    t1 = max((t.t1 for t in ct if t.t1 is not None), default=None)
    ot = [t for t in tm.our_tokens(kind, data) if t0 is not None and t.t0 is not None and t0 - 0.5 <= t.t0 <= t1 + 0.5]
    return {"kind": kind, "songs": out, "builtin_name": BUILTIN[kind][1], "printed": printed[-4000:],
            "focus": {"song": row["song"], "line": k, "words": row["lines"][k]["words"] if k < len(row["lines"]) else "",
                      "judgements": js, "chart_in": [[t.text, round(t.t0, 2)] for t in ct],
                      "ours_in": [[t.text, round(t.t0, 2)] for t in ot], "timed": t0 is not None}}


def save(plan: dict, code: str, version: str) -> dict:
    """text_metrics.py written after it compiles (backup of the old one under results/plans/); the plan's
    metrics (and so the metric version) updated; measured steps follow from the stored views."""
    from evaluation import metrics
    path = plan["metrics_path"]
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    if version and old and version != file_version(old):
        raise ValueError("text_metrics.py changed since it was opened: reload it first")
    tm.compile_text(code)                             # MetricsError with the line
    if old:
        d = os.path.join(plan["evaluation"]["results"], "plans")
        os.makedirs(d, exist_ok=True)
        shutil.copy(path, os.path.join(d, f"text_metrics-{time.strftime('%Y%m%d-%H%M%S')}.py"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(code)
    os.replace(tmp, path)
    plan.pop("metrics_error", None)
    base = {k: v for k, v in plan["metrics"].items() if k not in ("text", "headline")}
    plan["metrics"] = metrics.resolve({**base, **tm.params_for(path)})
    return {"version": file_version(code), "metrics_version": metrics.version(plan["metrics"])}
