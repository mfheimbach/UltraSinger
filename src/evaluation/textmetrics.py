"""Text metrics: the runner. The metrics themselves live in metrics/text/ (your code: parse.py, pair.py,
grade.py, metrics.py, checks.py); this module only feeds them, runs their stages in order, records what
each stage made, and turns the judged pairs into a score. Nothing else happens in between.

    tokens  a table (pandas) of both sides as written: side (chart | ours), id, text, t0, t1, line, src, syl
            -> every parse step: tokens in, tokens out (any columns you add travel along)
    pairs   the pair step: tokens in, a table of pairs out: pair, chart (token ids), ours (token ids), ...
            -> every grade step: (pairs, tokens) in, pairs out; the last must have category and cost
    score   1 - sum(cost x weight); weight = 1 / chart tokens judged (Metric(per="chart")), or for per="both"
            the mean of both directions: a pair's cost counts 1/2 / chart tokens if it has chart tokens plus
            1/2 / our tokens if it has ours (missing costs only the chart side, extra only ours)

    from evaluation import textmetrics as tm
    ws = tm.load()                                  # metrics/text: METRICS, HEADLINE, the check_ functions
    r = tm.run(ws.metrics["words_text"], gt, "words", view_data, trace=True)
    r.score, r.pairs, r.trace                       # trace: [(stage, "tokens" | "pairs", table)]
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import traceback
from dataclasses import dataclass, field

import pandas as pd

KINDS = ("words", "lyrics", "syllables")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKSPACE = os.path.join(ROOT, "metrics", "text")
FILES = ("parse.py", "pair.py", "grade.py", "sounds.py", "metrics.py", "checks.py")


@dataclass
class Metric:
    """A text metric: parse steps (tokens -> tokens), one pair step (tokens -> pairs), grade steps
    ((pairs, tokens) -> pairs), the checkpoints it scores, and how costs count (per): "chart" (over the
    chart tokens judged), "both" (the mean of both directions: chart judged by ours, ours by the chart),
    "longer" (over the larger side) or a function (pairs, tokens) -> number (the denominator)."""
    parse: list
    pair: object
    grade: list
    checkpoints: tuple = KINDS
    per: object = "chart"
    about: str = ""


class MetricsError(Exception):
    """An error in your metric files, with the file and line it is on."""

    def __init__(self, message: str, file: str | None = None, line: int | None = None):
        super().__init__(message)
        self.file, self.line = file, line

    def where(self) -> str:
        return f"{self.file}:{self.line}" if self.file and self.line else (self.file or "")


def _locate(e: BaseException, root: str) -> tuple[str | None, int | None]:
    if isinstance(e, SyntaxError) and e.filename and os.path.abspath(e.filename).startswith(root):
        return os.path.basename(e.filename), e.lineno
    for fr in reversed(traceback.extract_tb(e.__traceback__)):
        if os.path.abspath(fr.filename).startswith(root):
            return os.path.basename(fr.filename), fr.lineno
    return None, None


def _where(e: BaseException, n: int = 4) -> str:
    """The innermost frames as ' [at file:line func < ...]', so a failure that can't be rerun still says where."""
    tb = traceback.extract_tb(e.__traceback__)[-n:]
    return " [at " + " < ".join(f"{os.path.basename(fr.filename)}:{fr.lineno} {fr.name}" for fr in reversed(tb)) + "]" if tb else ""


def _fail(e: BaseException, root: str, prefix: str = "") -> MetricsError:
    f, ln = _locate(e, root)
    return MetricsError(f"{prefix}{type(e).__name__}: {e}", f, ln)


# ----------------------------------------------------------------------------- the workspace

@dataclass
class Workspace:
    root: str
    sha: str
    metrics: dict
    headline: dict
    checks: list = field(default_factory=list)      # (name, function)
    module: object = None
    explain: dict = field(default_factory=dict)     # category -> what it means (CATEGORIES in any file)


_CACHE: dict = {}
_MEMO: dict = {}        # memo's stores: they outlive the workspace's reloads


def memo(fn=None, *, disk: bool = False, depends: tuple = ()):
    """Remembers fn's results (by its arguments, which must be hashable) across reloads of the workspace,
    for as long as the file fn is written in stays as it is: any edit of that file starts afresh. For slow
    helpers that give the same answer for the same arguments (sounds.ipa, sounds.similarity).

        @memo                                     # in memory, this process
        @memo(disk=True, depends=("gruut",))      # also on disk (~/.cache/ultrasinger/textmetrics), across
                                                  # runs; a new version of a `depends` package starts afresh
    On disk, results must be JSON (str, numbers, lists)."""
    if fn is None:
        return lambda f: memo(f, disk=disk, depends=depends)
    import functools
    import inspect
    try:
        path = inspect.getsourcefile(fn)
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except (TypeError, OSError):
        path, text = "", ""
    key = (os.path.basename(path or ""), fn.__qualname__, hashlib.sha1(text.encode()).hexdigest())
    if key not in _MEMO and len(_MEMO) >= 64:
        _MEMO.pop(next(iter(_MEMO)))
    store = _MEMO.setdefault(key, {})
    db = _Disk(key, depends) if disk else None

    @functools.wraps(fn)
    def remembered(*args):
        try:
            return store[args]
        except KeyError:
            pass
        v = db.get(args) if db else _MISS
        if v is _MISS:
            v = fn(*args)
            if db:
                db.put(args, v)
        if len(store) < 1_000_000:
            store[args] = v
        return v
    return remembered


_MISS = object()


class _Disk:
    """A memo's results in SQLite: one file per (source file, function, its source hash, package versions);
    writes are committed in batches and at exit. Any failure turns the disk off (memory still works)."""

    def __init__(self, key: tuple, depends: tuple):
        from importlib import metadata
        vers = []
        for d in depends:
            try:
                vers.append(f"{d}={metadata.version(d)}")
            except metadata.PackageNotFoundError:
                vers.append(f"{d}=?")
        tag = hashlib.sha1(repr((key, vers)).encode()).hexdigest()[:12]
        root = os.environ.get("ULTRASINGER_MEMO_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "textmetrics")
        self.path = os.path.join(root, f"{key[0].removesuffix('.py')}.{key[1]}.{tag}.sqlite")
        self.con, self.pending = None, 0

    def _open(self):
        if self.con is None:
            import atexit
            import sqlite3
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.con = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            self.con.execute("CREATE TABLE IF NOT EXISTS m (k TEXT PRIMARY KEY, v TEXT)")
            atexit.register(self.flush)
        return self.con

    def get(self, args):
        import json
        try:
            row = self._open().execute("SELECT v FROM m WHERE k = ?", (json.dumps(args),)).fetchone()
            return json.loads(row[0]) if row else _MISS
        except Exception:
            self.get = self.put = lambda *a: _MISS
            return _MISS

    def put(self, args, v):
        import json
        try:
            self._open().execute("INSERT OR IGNORE INTO m VALUES (?, ?)", (json.dumps(args), json.dumps(v)))
            self.pending += 1
            if self.pending >= 500:
                self.flush()
        except Exception:
            self.get = self.put = lambda *a: _MISS

    def flush(self):
        try:
            if self.con is not None and self.pending:
                self.con.commit()
                self.pending = 0
        except Exception:
            pass


def sources(root: str = WORKSPACE) -> dict:
    """The workspace's files: {name: text}."""
    out = {}
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if name.endswith(".py"):
            with open(os.path.join(root, name), encoding="utf-8") as f:
                out[name] = f.read()
    return out


def digest(files: dict) -> str:
    h = hashlib.sha1()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + files[name].encode() + b"\0")
    return h.hexdigest()[:12]


def load(root: str = WORKSPACE, files: dict | None = None) -> Workspace:
    """The workspace as a package (metrics/text, or these unsaved files in its place): METRICS, HEADLINE
    and every check_ function; MetricsError with the file and line."""
    files = sources(root) if files is None else files
    sha = digest(files)
    if files is not None and sha in _CACHE:
        return _CACHE[sha]
    import tempfile
    tmp = tempfile.mkdtemp(prefix="text_metrics_")
    pkg = os.path.join(tmp, "text_metrics_" + sha)
    os.makedirs(pkg)
    for name, text in files.items():
        with open(os.path.join(pkg, name), "w", encoding="utf-8") as f:
            f.write(text)
    if "__init__.py" not in files:
        open(os.path.join(pkg, "__init__.py"), "w").close()
    name = os.path.basename(pkg)
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(pkg, "__init__.py"), submodule_search_locations=[pkg])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        metrics_mod = importlib.import_module(name + ".metrics")
        checks, explain = [], {}
        for fname in sorted(files):
            if fname.endswith(".py") and fname != "__init__.py":
                m = importlib.import_module(name + "." + fname[:-3])
                checks += [(f"{fname[:-3]}.{k}", v) for k, v in vars(m).items() if k.startswith("check_") and callable(v)]
                if isinstance(getattr(m, "CATEGORIES", None), dict):
                    explain.update({str(k): str(v) for k, v in m.CATEGORIES.items()})
    except Exception as e:  # noqa: BLE001
        raise _fail(e, pkg) from None
    found = getattr(metrics_mod, "METRICS", None)
    if not isinstance(found, dict) or not all(isinstance(v, Metric) for v in found.values()):
        raise MetricsError("metrics.py: METRICS must be a dict {name: Metric(...)}", "metrics.py")
    head = dict(getattr(metrics_mod, "HEADLINE", {}) or {})
    for kind, n in head.items():
        if kind not in KINDS or n not in found or kind not in found[n].checkpoints:
            raise MetricsError(f"HEADLINE[{kind!r}] = {n!r}: no metric of that name scoring {kind}", "metrics.py")
    ws = Workspace(pkg, sha, found, head, checks, mod, explain)
    _CACHE.clear()
    _CACHE[sha] = ws
    return ws


def run_checks(ws: Workspace) -> list[dict]:
    """Every check_ function: passed, or the error with its file and line."""
    out = []
    for name, fn in ws.checks:
        try:
            fn()
            out.append({"name": name, "ok": True})
        except Exception as e:  # noqa: BLE001
            f, ln = _locate(e, ws.root)
            out.append({"name": name, "ok": False, "error": f"{type(e).__name__}: {e}" if str(e) else type(e).__name__,
                        "file": f, "line": ln})
    return out


def params_for(root: str = WORKSPACE) -> dict:
    """What the plan's metric parameters carry of the text metrics (so the metric version follows them)."""
    ws = load(root)
    return {"text": {"dir": root, "sha": ws.sha, "names": sorted(ws.metrics)}, "headline": ws.headline}


# ----------------------------------------------------------------------------- inputs, running

def inputs(gt, kind: str, data) -> pd.DataFrame:
    """Both sides as written: the chart's note texts (syllables, with their spaces and ~) and what the step
    wrote (words, found lyrics, or syllables with a space after a word's last one)."""
    from evaluation.review import _lines
    idx = _lines(gt.notes)
    line_of = {i: k for k, ix in enumerate(idx) for i in ix}
    first = {ix[0] for ix in idx if ix}
    rows = [{"side": "chart", "text": n.text, "t0": n.start, "t1": n.end, "line": line_of.get(i, 0), "src": [i],
             "syl": True, "newline": i in first} for i, n in enumerate(gt.notes) if n.text != ""]
    if kind == "words":
        rows += [{"side": "ours", "text": str(w), "t0": s, "t1": e, "line": -1, "src": [j], "syl": False, "newline": False}
                 for j, (s, e, w) in enumerate(data or [])]
    elif kind == "lyrics":
        rows += [{"side": "ours", "text": w, "t0": None, "t1": None, "line": -1, "src": [j], "syl": False, "newline": False}
                 for j, w in enumerate(((data or {}).get("plain") or "").split())]
    elif kind == "chart":                       # a whole chart (ours, final): note texts and lines as written
        pidx = _lines(data.notes)
        pline = {i: k for k, ix in enumerate(pidx) for i in ix}
        pfirst = {ix[0] for ix in pidx if ix}
        rows += [{"side": "ours", "text": n.text, "t0": n.start, "t1": n.end, "line": pline.get(j, 0), "src": [j],
                  "syl": True, "newline": j in pfirst} for j, n in enumerate(data.notes) if n.text != ""]
    elif kind == "syllables":
        rows += [{"side": "ours", "text": str(w) + (" " if end else ""), "t0": s, "t1": e, "line": -1, "src": [j],
                  "syl": True, "newline": False} for j, (s, e, w, end, *_) in enumerate(data or [])]   # 5th: placement
    else:
        raise ValueError(f"no text in {kind}")
    t = pd.DataFrame(rows, columns=["side", "text", "t0", "t1", "line", "src", "syl", "newline"])
    t.insert(1, "id", range(len(t)))
    return t


@dataclass
class Result:
    score: float | None
    total: float
    denom: float
    tokens: pd.DataFrame
    pairs: pd.DataFrame
    trace: list            # (stage, "tokens" | "pairs", table)


def _name(fn) -> str:
    f = getattr(fn, "func", fn)                 # functools.partial
    n = getattr(f, "__name__", type(f).__name__)
    kw = getattr(fn, "keywords", None)
    return f"{n}({', '.join(f'{k}={v!r}' for k, v in kw.items())})" if kw else n


def run(m: Metric, gt, kind: str, data, trace: bool = False, root: str | None = None) -> Result:
    """The metric's stages on one step's stored view; MetricsError (file, line, stage) when your code fails."""
    from evaluation.metrics.common import use_text
    root = root or ""
    t = inputs(gt, kind, data)
    language = getattr(gt, "language", "") or ""
    t.attrs["language"] = language              # for parse steps that need it (parse.phonemes)
    tr = [("inputs", "tokens", t.copy())] if trace else []
    stage = "?"
    try:
        for fn in m.parse:
            stage = _name(fn)
            t = fn(t)
            if not isinstance(t, pd.DataFrame) or not {"side", "text", "id"} <= set(t.columns):
                raise TypeError(f"a parse step returns the tokens table (side, id, text, ...), not {type(t).__name__}")
            t.attrs.setdefault("language", language)   # a new table loses pandas attrs
            if trace:
                tr.append((stage, "tokens", t.copy()))
        stage = _name(m.pair)
        p = m.pair(t)
        if not isinstance(p, pd.DataFrame) or not {"chart", "ours"} <= set(p.columns):
            raise TypeError("the pair step returns a pairs table with chart and ours (lists of token ids)")
        if trace:
            tr.append((stage, "pairs", p.copy()))
        for fn in m.grade:
            stage = _name(fn)
            p = fn(p, t)
            if not isinstance(p, pd.DataFrame) or not {"chart", "ours"} <= set(p.columns):
                raise TypeError("a grade step returns the pairs table")
            if trace:
                tr.append((stage, "pairs", p.copy()))
        stage = "score"
        if not {"category", "cost"} <= set(p.columns):
            raise TypeError("after the grade steps the pairs need category and cost columns")
        nc = len({i for ids in p["chart"] for i in ids})
        no = len({i for ids in p["ours"] for i in ids})
        if m.per == "both":
            wc, wo = (0.5 / nc if nc else 0.0), (0.5 / no if no else 0.0)
            w = [(wc if len(c) else 0.0) + (wo if len(o) else 0.0) for c, o in zip(p["chart"], p["ours"])]
            denom = 2.0 / (1.0 / nc + 1.0 / no) if nc and no else float(nc or no)   # for display only
        else:
            denom = float(m.per(p, t)) if callable(m.per) else float(max(nc, no) if m.per == "longer" else nc)
            w = [1.0 / denom if denom > 0 else 0.0] * len(p)
        p = p.assign(weight=w)
        if trace:
            tr.append(("score", "pairs", p.copy()))
    except MetricsError:
        raise
    except Exception as e:  # noqa: BLE001
        if os.environ.get("ULTRASINGER_METRICS_TRACE"):           # scripts/why_metrics.py: the full traceback
            raise
        f, ln = _locate(e, root) if root else (None, None)
        raise MetricsError(f"{stage}: {type(e).__name__}: {e}{_where(e)}", f, ln) from None
    total = float(p["cost"].sum()) if len(p) else 0.0
    lost = float((p["cost"] * p["weight"]).sum()) if len(p) else 0.0
    score = max(0.0, 1.0 - lost) if denom > 0 and use_text(gt) else None
    return Result(score, total, denom, t, p, tr)


def pair_lines(r: Result) -> list[int]:
    """The chart line of every pair: its chart tokens' line, else (an extra) the line before it."""
    line = r.tokens.set_index("id")["line"].to_dict()
    out, last = [], 0
    for ids in r.pairs["chart"]:
        if len(ids):
            last = int(line.get(ids[0], last))
        out.append(last)
    return out


def line_losses(r: Result, n_lines: int) -> list[dict]:
    """Per chart line: cost by category in points (100 x cost x weight)."""
    out = [{} for _ in range(n_lines)]
    for k, cat, cost, w in zip(pair_lines(r), r.pairs["category"], r.pairs["cost"], r.pairs["weight"]):
        if cost and 0 <= k < n_lines:
            out[k][cat] = out[k].get(cat, 0.0) + 100.0 * float(cost) * float(w)
    return out


def chart_values(text: dict | None, gt, pred) -> dict:
    """The workspace's metrics that score syllables, on a whole chart of ours (the final result): what the
    objective can name (e.g. words_sound). Failures raise: an objective term must never quietly go missing."""
    if not text or not text.get("dir"):
        return {}
    ws = load(text["dir"])
    out = {}
    for name, m in ws.metrics.items():
        if "syllables" in m.checkpoints:
            r = run(m, gt, "chart", pred, root=ws.root)
            if r.score is not None:
                out[name] = r.score
    return out


def values(text: dict | None, kind: str, gt, data) -> dict:
    """Every text metric of the workspace that scores this checkpoint: {name: score}."""
    if not text or not text.get("dir"):
        return {}
    ws = load(text["dir"])
    out = {}
    for name, m in ws.metrics.items():
        if kind in m.checkpoints:
            r = run(m, gt, kind, data, root=ws.root)
            if r.score is not None:
                out[name] = r.score
    return out
