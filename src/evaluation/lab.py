"""The metric lab: the workspace metrics/text (your parse, pair and grade steps) tried on the stored
measurements of a step before it is saved: per song the built-in value and yours with your categories,
per line both losses, and for one line the table after every stage. No pipeline run.
"""
from __future__ import annotations

import io
import math
import os
import shutil
import time
from contextlib import redirect_stdout

from evaluation import lines, textmetrics as tm, usdx

BUILTIN = {"words": ("word_acc", "word accuracy: 1 - word error rate; every differing word costs 1, over the chart's words"),
           "lyrics": ("lyrics_acc", "lyrics accuracy: 1 - word error rate of the found lyrics against the chart's words"),
           "syllables": ("syllable_wer", "1 - word error rate of the syllables joined into words")}
PER = {"chart": "100 x (1 - sum of cost / chart words): only the chart's side counts",
       "both": "100 x (1 - sum of cost x weight), both directions: a pair weighs 1/2 per chart word if it has "
               "chart words plus 1/2 per word of ours if it has ours; missing costs the chart's side, extra ours",
       "longer": "100 x (1 - sum of cost / the longer side's words)"}
SKIP_COLS = ("syl", "newline")


def _builtin(kind: str, gt, data) -> float | None:
    from evaluation.metrics import steps as sm
    from evaluation.restep import from_view
    v = sm.measure(kind, from_view(kind, data), gt, {})
    if kind == "syllables":
        return None if "syllable_wer" not in v else max(0.0, 1.0 - v["syllable_wer"])
    return v.get(BUILTIN[kind][0])


def _err(e: tm.MetricsError) -> dict:
    return {"error": str(e), "file": e.file, "line": e.line}


def _cell(v):
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 3)
    if isinstance(v, (list, tuple)):
        return list(v)
    return v if isinstance(v, (int, str, bool)) or v is None else str(v)


def _table(df, cols=None) -> dict:
    cols = [c for c in (cols or df.columns) if c not in SKIP_COLS]
    return {"columns": cols, "rows": [[_cell(r[c]) for c in cols] for r in df.to_dict("records")]}


def state(root: str = tm.WORKSPACE) -> dict:
    """The workspace for the editor: its files, version, metrics, checks, or the error."""
    files = tm.sources(root)
    out = {"dir": root, "files": files, "order": [f for f in tm.FILES if f in files] + sorted(set(files) - set(tm.FILES)),
           "version": tm.digest(files)}
    try:
        ws = tm.load(root, files)
        out.update(metrics=sorted(ws.metrics), headline=ws.headline, checks=tm.run_checks(ws), error=None,
                   about={n: m.about for n, m in ws.metrics.items()})
    except tm.MetricsError as e:
        out.update(metrics=[], headline={}, checks=[], error=_err(e))
    return out


_RUNS: dict = {}        # (workspace, metric, song, chart, run, step) -> (row, Result with trace, printed)
_CHECKS: dict = {}      # workspace -> its checks


def preview(plan: dict, files: dict, metric: str, overrides: list[str], position: int, step: str,
            song: str | None = None, line: int | None = None, only: list[str] | None = None) -> dict:
    """The metric on the stored step: every song (or only these, for a page that fills in song by song;
    names lists them all), one song's lines, and one line's table after every stage."""
    from evaluation.songs import songs as select
    from evaluation.store import read_views
    try:
        ws = tm.load(plan["metrics_path"], files)
    except tm.MetricsError as e:
        return _err(e)
    if ws.sha not in _CHECKS:
        _CHECKS.clear()
        _CHECKS[ws.sha] = tm.run_checks(ws)
    checks = _CHECKS[ws.sha]
    if metric not in ws.metrics:
        return {"error": f"no metric {metric!r} in METRICS (metrics.py)", "file": "metrics.py", "metrics": sorted(ws.metrics),
                "checks": checks}
    m = ws.metrics[metric]
    root = plan["evaluation"]["results"]
    train = {s.name: s for s in select(plan, {"split": "train"})}
    out, kind, focus, names = [], None, None, []
    for name, sha, key in lines.runs(plan, overrides):
        s = train.get(name)
        views = read_views(root, name, sha, key) if s is not None and s.gt_sha() == sha else None
        e = next((v for v in views or [] if v["position"] == position and v["step"] == step), None)
        if e is None or e["artifact"] not in tm.KINDS:
            continue
        kind = e["artifact"]
        if kind not in m.checkpoints:
            return {"error": f"{metric} scores {list(m.checkpoints)}, not {kind} (Metric(checkpoints=...))", "file": "metrics.py",
                    "checks": checks}
        names.append(name)
        if only is not None and name not in only:
            continue
        want = (song or (out[0]["song"] if out else name)) == name
        ck = (ws.sha, metric, name, sha, key, position, step)
        if ck in _RUNS:                                 # the same code on the same measurement: no rerun
            row, r, said = _RUNS[ck]
            out.append(row)
            if want:
                focus = (row, r, said)
            continue
        gt = usdx.read(s.txt)
        printed = io.StringIO()
        try:
            with redirect_stdout(printed):
                r = tm.run(m, gt, kind, e["data"], trace=True, root=ws.root)
        except tm.MetricsError as err:
            return {**_err(err), "song": name, "printed": printed.getvalue()[-4000:], "checks": checks}
        n_lines = len(lines._chart_lines(gt)[0])
        new = tm.line_losses(r, n_lines)
        old = lines.words_data(gt, e["data"]) if kind == "words" else \
            lines.words_data(gt, [], plain=e["data"].get("plain", "")) if kind == "lyrics" else None
        texts = ["".join(gt.notes[i].text for i in ix).strip() for ix in lines._chart_lines(gt)[0]]
        lost = r.pairs.assign(points=r.pairs["cost"] * r.pairs["weight"] * 100) if len(r.pairs) else None
        cats = lost.groupby("category")["points"].agg(["count", "sum"]) if lost is not None else None
        row = {"song": name, "builtin": _builtin(kind, gt, e["data"]), "score": r.score, "denom": r.denom,
               "categories": {c: [int(v["count"]), round(float(v["sum"]), 2)]
                              for c, v in (cats.iterrows() if cats is not None else [])},
               "lines": [{"k": k, "words": texts[k], "loss": new[k],
                          "old": round(sum(old["lines"][k]["loss"].values()), 3) if old else None} for k in range(n_lines)]}
        out.append(row)
        if len(_RUNS) > 400:
            _RUNS.clear()
        _RUNS[ck] = (row, r, printed.getvalue())
        if want:
            focus = (row, r, printed.getvalue())
    if not names:
        return {"error": f"no stored measurement of {step} for this configuration: Measure it first", "checks": checks}
    if focus is None:
        return {"kind": kind, "songs": out, "names": names, "builtin_name": BUILTIN[kind][1], "checks": checks,
                "metrics": sorted(ws.metrics), "about": m.about, "explain": ws.explain,
                "per": PER.get(m.per, "") if isinstance(m.per, str) else "your own denominator (Metric(per=...))"}
    row, r, printed = focus
    tot = [sum(x.values()) for x in tm.line_losses(r, len(row["lines"]))]
    k = line if line is not None else (max(range(len(tot)), key=lambda i: tot[i]) if tot else 0)
    pl = tm.pair_lines(r)
    tok = r.tokens.set_index("id")
    ours_src = {s for ids, kk in zip(r.pairs["ours"], pl) if kk == k for i in ids for s in tok.at[i, "src"]}
    stages = []
    for stage, what, df in r.trace:
        if what == "tokens":
            keep = ((df["side"] == "chart") & (df["line"] == k)) | \
                   ((df["side"] == "ours") & df["src"].map(lambda s: bool(set(s) & ours_src)))
            stages.append({"stage": stage, "kind": "tokens", **_table(df[keep])})
        else:
            sel = [kk == k for kk in tm.pair_lines(tm.Result(None, 0, 0, r.tokens, df, []))]
            stages.append({"stage": stage, "kind": "pairs", **_table(df[sel])})
    return {"kind": kind, "songs": out, "names": names, "builtin_name": BUILTIN[kind][1], "printed": printed[-4000:], "checks": checks,
            "metrics": sorted(ws.metrics), "about": m.about, "explain": ws.explain,
            "per": PER.get(m.per, "") if isinstance(m.per, str) else "your own denominator (Metric(per=...))",
            "focus": {"song": row["song"], "line": k, "words": row["lines"][k]["words"] if k < len(row["lines"]) else "",
                      "stages": stages}}


def save(plan: dict, files: dict, version: str) -> dict:
    """The workspace written after it loads (a copy of the old one under results/plans/); the plan's metrics
    (and so the metric version) updated; measured steps follow from the stored views."""
    from evaluation import metrics
    root = plan["metrics_path"]
    old = tm.sources(root)
    if version and old and version != tm.digest(old):
        raise ValueError("metrics/text changed since it was opened: reload it first")
    bad = [n for n in files if not n.endswith(".py") or "/" in n or "\\" in n or n.startswith(".")]
    if bad:
        raise ValueError(f"only .py files in metrics/text: {bad}")
    tm.load(root, files)                              # MetricsError with the file and line
    if old:
        d = os.path.join(plan["evaluation"]["results"], "plans", f"metrics-text-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copytree(root, d)
    os.makedirs(root, exist_ok=True)
    for name, text in files.items():
        tmp = os.path.join(root, name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, os.path.join(root, name))
    plan.pop("metrics_error", None)
    base = {k: v for k, v in plan["metrics"].items() if k not in ("text", "headline")}
    plan["metrics"] = metrics.resolve({**base, **tm.params_for(root)})
    return {"version": tm.digest(tm.sources(root)), "metrics_version": metrics.version(plan["metrics"])}
