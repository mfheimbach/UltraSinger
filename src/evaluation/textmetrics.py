"""Text metrics written in Python: you decide what counts as changed, missing, extra, or any category
you name, and what each costs.

text_metrics.py (repository root) holds them; the workbench's Metrics edits it next to live results.
A metric is a function of the chart's tokens and ours that returns judgements:

    from evaluation.textmetrics import *

    @metric(checkpoints=("words", "lyrics", "syllables"))
    def words_by_time(chart, ours):
        chart, ours = normalize(words(chart)), normalize(words(ours))
        out = []
        for p in pair_by_time(chart, ours, within=0.5):
            if not p.ours:
                out.append(judge("missing", 1, chart=p.chart))
            elif not p.chart:
                out.append(judge("extra", 1, ours=p.ours))
            elif same(p):
                out.append(judge("right", 0, p.chart, p.ours))
            else:
                out.append(judge("changed", 1 - similarity(p), p.chart, p.ours))
        return out

    score = 1 - (sum of costs) / (chart tokens judged)        per="chart" (default)
                                / (the larger side judged)      per="longer"
                                / per(judgements)               a function of your own

Tokens (Tok): text, t0, t1 (seconds; None for found lyrics), line (the chart line), src. The chart
starts as its syllables (note texts with their spaces and ~), ours as what the step wrote (words,
found lyrics, syllables): `words()` joins syllables into words. Helpers: words, normalize, lowercase,
strip_punctuation, unicode_fold, split_on, regex, replace, drop_words; similarity, same, gap, overlap;
pair_in_order (alignment with your costs, optional 2:1 joins), pair_by_time (one-to-one by start or
overlap); judge. HEADLINE = {checkpoint: metric} names a checkpoint's main value.
"""
from __future__ import annotations

import hashlib
import os
import re
import traceback
import unicodedata
from dataclasses import dataclass, field

KINDS = ("words", "lyrics", "syllables")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(ROOT, "text_metrics.py")
FILENAME = "text_metrics.py"

__all__ = ["Tok", "Pair", "Judgement", "metric", "judge", "words", "normalize", "join_syllables", "unicode_fold",
           "lowercase", "strip_punctuation", "drop_apostrophes", "split_on", "replace", "drop_words", "regex",
           "similarity", "same", "gap", "overlap", "pair_in_order", "pair_by_time"]


@dataclass
class Tok:
    """A token: its text, times (None for found lyrics), the chart line, where it came from."""
    text: str
    t0: float | None = None
    t1: float | None = None
    line: int = 0
    src: list = field(default_factory=list)      # chart note indices, or indices into ours
    syl: bool = False                            # still a syllable (words() makes words)
    newline: bool = False                        # a chart line starts here

    def like(self, text: str) -> "Tok":
        return Tok(text, self.t0, self.t1, self.line, list(self.src), self.syl, self.newline)

    def __repr__(self):
        return f"Tok({self.text!r}, {self.t0}, line {self.line})"


# ----------------------------------------------------------------------------- tokens: helpers

def join_syllables(toks, tilde="join", hyphen="join"):
    """Syllables into words, as UltraStar writes them: a space starts or ends a word, a line starts a word.
    tilde: join (a syllable starting with ~ is a hold: it continues the word before, even after a space,
    and keeps that word's end; the ~ goes) | split (~ is just removed, spaces decide) | keep (~ stays).
    hyphen: join (a trailing - joins the next syllable) | split (it ends the word) | keep."""
    out, cur, closed = [], None, True
    for t in toks:
        if not t.syl:
            out.append(t)
            cur, closed = None, True
            continue
        raw = t.text
        hold = raw.strip().startswith("~")
        txt = raw if tilde == "keep" else raw.replace("~", "")
        new = cur is None or t.newline or ((raw.startswith(" ") or closed) and not (hold and tilde == "join"))
        word = txt.strip()
        if new:
            cur = Tok(word, t.t0, t.t1, t.line, list(t.src), False, t.newline)
            out.append(cur)
        else:
            cur.text += word
            cur.t1 = t.t1 if t.t1 is not None else cur.t1
            cur.src += t.src
        closed = raw.endswith(" ") or (hold and tilde == "join" and closed)
        if cur.text.endswith("-") and hyphen != "keep":
            if hyphen == "join":
                cur.text, closed = cur.text[:-1], False
            else:
                closed = True
    return [t for t in out if t.text]


words = join_syllables


def unicode_fold(toks, accents=False, map=None):
    """One way to write the same character: typographic quotes and apostrophes as ', dashes as -,
    ellipsis as ...; accents=True also drops accents and umlauts (ä -> a); map: your own replacements."""
    out = []
    for t in toks:
        s = unicodedata.normalize("NFC", t.text)
        s = re.sub(r"[’‘´`]", "'", s)
        s = re.sub(r"[“”„]", '"', s)
        s = re.sub(r"[–—]", "-", s).replace("…", "...")
        for a, b in (map or {}).items():
            s = s.replace(str(a), str(b))
        if accents:
            s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
        out.append(t.like(s))
    return out


def lowercase(toks):
    """Lower case."""
    return [t.like(t.text.lower()) for t in toks]


def strip_punctuation(toks, keep="'"):
    """Remove everything that is not a letter or digit (keep: these stay inside a word, not at its ends);
    empty tokens go."""
    keep = keep or ""
    pat = re.compile(r"[^\w" + re.escape(keep) + "]") if keep else re.compile(r"[^\w]")
    out = []
    for t in toks:
        s = pat.sub("", t.text).replace("_", "")
        s = s.strip(keep) if keep else s
        if s:
            out.append(t.like(s))
    return out


def drop_apostrophes(toks):
    """Remove apostrophes inside words: don't = dont."""
    return [t.like(t.text.replace("'", "")) for t in toks if t.text.replace("'", "")]


def split_on(toks, chars="-/"):
    """Split words at these characters."""
    out = []
    for t in toks:
        out += [t.like(p) for p in re.split("[" + re.escape(chars) + "]", t.text) if p]
    return out


def replace(toks, map=None):
    """Whole words replaced by your map ({word: replacement}); a replacement with spaces becomes several words."""
    table = {str(k): v for k, v in (map or {}).items()}
    out = []
    for t in toks:
        rep = table.get(t.text)
        out += [t.like(p) for p in str(rep).split()] if rep is not None else [t]
    return out


def drop_words(toks, words=()):
    """Leave these words out (your list)."""
    drop = {str(w).lower() for w in words or ()}
    return [t for t in toks if t.text.lower() not in drop]


def regex(toks, pattern="", repl=""):
    """A regular expression replaced in every word; empty results go."""
    if not pattern:
        return toks
    p = re.compile(pattern)
    return [t.like(s) for t in toks for s in [p.sub(repl, t.text)] if s]


def normalize(toks, lower=True, punctuation=True, keep="'", quotes=True, accents=False):
    """The usual cleaning in one call: quotes (and accents), lower case, punctuation."""
    if quotes or accents:
        toks = unicode_fold(toks, accents=accents)
    if lower:
        toks = lowercase(toks)
    if punctuation:
        toks = strip_punctuation(toks, keep=keep)
    return toks


# ----------------------------------------------------------------------------- comparing

@dataclass
class Pair:
    """Chart tokens and ours that belong together (one side empty: nothing on the other side)."""
    chart: list
    ours: list
    cost: float = 0.0             # what the pairing paid for it (pair_in_order)

    def __repr__(self):
        return f"Pair({[t.text for t in self.chart]} ~ {[t.text for t in self.ours]})"


def _text(x) -> str:
    if isinstance(x, Tok):
        return x.text
    if isinstance(x, (list, tuple)):
        return "".join(_text(t) for t in x)
    return str(x or "")


def _sides(a, b):
    return (a.chart, a.ours) if b is None and isinstance(a, Pair) else (a, b)


def similarity(a, b=None) -> float:
    """Edit similarity 0..1 (1 - normalised Levenshtein distance) of two texts, tokens or token lists;
    similarity(pair) compares a pair's two sides (several tokens joined without spaces)."""
    from rapidfuzz.distance import Levenshtein
    a, b = _sides(a, b)
    return Levenshtein.normalized_similarity(_text(a), _text(b))


def same(a, b=None) -> bool:
    """The same text (a pair's sides, several tokens joined without spaces)."""
    a, b = _sides(a, b)
    return _text(a) == _text(b)


def _t0(x):
    v = [t.t0 for t in (x if isinstance(x, (list, tuple)) else [x]) if t.t0 is not None]
    return min(v) if v else None


def _t1(x):
    v = [t.t1 for t in (x if isinstance(x, (list, tuple)) else [x]) if t.t1 is not None]
    return max(v) if v else None


def gap(a, b=None) -> float | None:
    """Seconds between the starts (ours - chart; None without times)."""
    a, b = _sides(a, b)
    s0, s1 = _t0(a), _t0(b)
    return None if s0 is None or s1 is None else s1 - s0


def overlap(a, b=None) -> float:
    """Seconds both are sung at once (0 without times)."""
    a, b = _sides(a, b)
    a0, a1, b0, b1 = _t0(a), _t1(a), _t0(b), _t1(b)
    if None in (a0, a1, b0, b1):
        return 0.0
    return max(0.0, min(a1, b1) - max(a0, b0))


def pair_in_order(chart, ours, cost=None, missing=1.0, extra=1.0, join=None):
    """Pairs in order (the alignment with the least total cost, like the word error rate):
    cost(c, o) -> what pairing chart token c with our token o costs (None: never); default 0 if the
    same text, else 1. missing / extra: what leaving one out costs. join(chart_tokens, our_tokens) ->
    the cost of pairing two tokens with one (None: never; default: off), for words split differently."""
    n, m = len(chart), len(ours)
    sub = cost or (lambda c, o: 0.0 if c.text == o.text else 1.0)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[0] * (m + 1) for _ in range(n + 1)]
    C: dict = {}
    D[0][0] = 0.0
    for i in range(1, n + 1):
        D[i][0], B[i][0] = D[i - 1][0] + missing, 2
    for j in range(1, m + 1):
        D[0][j], B[0][j] = D[0][j - 1] + extra, 3
    for i in range(1, n + 1):
        Di, Dp, Bi, ci = D[i], D[i - 1], B[i], chart[i - 1]
        for j in range(1, m + 1):
            best, how = INF, 0
            c = sub(ci, ours[j - 1])
            if c is not None:
                best, how = Dp[j - 1] + c, 1
            v = Dp[j] + missing
            if v < best:
                best, how = v, 2
            v = Di[j - 1] + extra
            if v < best:
                best, how = v, 3
            if join is not None:
                if j >= 2:
                    c = join([ci], ours[j - 2:j])
                    if c is not None and Dp[j - 2] + c < best:
                        best, how = Dp[j - 2] + c, 4
                        C[(i, j)] = c
                if i >= 2:
                    c = join(chart[i - 2:i], [ours[j - 1]])
                    if c is not None and D[i - 2][j - 1] + c < best:
                        best, how = D[i - 2][j - 1] + c, 5
                        C[(i, j)] = c
            Di[j], Bi[j] = best, how
    out, i, j = [], n, m
    while i or j:
        how = B[i][j]
        if how == 1:
            out.append(Pair([chart[i - 1]], [ours[j - 1]], D[i][j] - D[i - 1][j - 1]))
            i, j = i - 1, j - 1
        elif how == 2:
            out.append(Pair([chart[i - 1]], [], missing))
            i -= 1
        elif how == 3:
            out.append(Pair([], [ours[j - 1]], extra))
            j -= 1
        elif how == 4:
            out.append(Pair([chart[i - 1]], ours[j - 2:j], C[(i, j)]))
            i, j = i - 1, j - 2
        else:
            out.append(Pair(chart[i - 2:i], [ours[j - 1]], C[(i, j)]))
            i, j = i - 2, j - 1
    return out[::-1]


def pair_by_time(chart, ours, within=0.5, by="start"):
    """One-to-one pairs by time: by="start": starts at most `within` seconds apart (as many pairs as
    possible, then the closest); by="overlap": sung at the same time (most overlap). Unpaired tokens come
    as pairs with one side empty, everything in time order. Needs times on both sides."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if any(t.t0 is None for t in ours) or any(t.t0 is None for t in chart):
        raise ValueError("pair_by_time needs times on both sides (found lyrics have none): use pair_in_order")
    n, m = len(chart), len(ours)
    pairs = []
    if n and m:
        a0 = np.array([t.t0 for t in chart])
        b0 = np.array([t.t0 for t in ours])
        if by == "start":
            d = np.abs(a0[:, None] - b0[None, :])
            ok = d <= within
            w = np.where(ok, d - 2 * (within + 1), 0.0)
        elif by == "overlap":
            a1 = np.array([t.t1 if t.t1 is not None else t.t0 for t in chart])
            b1 = np.array([t.t1 if t.t1 is not None else t.t0 for t in ours])
            ov = np.minimum(a1[:, None], b1[None, :]) - np.maximum(a0[:, None], b0[None, :])
            ok = ov > 0
            w = np.where(ok, -1.0 - ov, 0.0)
        else:
            raise ValueError('by: "start" or "overlap"')
        rows, cols = linear_sum_assignment(w)
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if ok[i, j]]
    pc, po = {i for i, _ in pairs}, {j for _, j in pairs}
    out = [Pair([chart[i]], [ours[j]]) for i, j in pairs]
    out += [Pair([chart[i]], []) for i in range(n) if i not in pc]
    out += [Pair([], [ours[j]]) for j in range(m) if j not in po]
    return sorted(out, key=lambda p: _t0(p.chart or p.ours) or 0.0)


# ----------------------------------------------------------------------------- judgements and metrics

@dataclass
class Judgement:
    """What happened to some chart tokens and some of ours: your category and its cost."""
    category: str
    cost: float
    chart: list
    ours: list
    note: str = ""


def _toks(x) -> list:
    if x is None:
        return []
    if isinstance(x, Tok):
        return [x]
    return list(x)


def judge(category: str, cost: float = 0.0, chart=None, ours=None, note: str = "") -> Judgement:
    """A judgement: chart / ours a token, a list of them or None."""
    return Judgement(str(category), float(cost), _toks(chart), _toks(ours), str(note))


@dataclass
class Metric:
    name: str
    fn: object
    checkpoints: tuple
    per: object
    doc: str


_REGISTRY: list = []


def metric(checkpoints=KINDS, per="chart", name: str | None = None):
    """A text metric: fn(chart, ours) -> [judge(...)]. checkpoints: what it scores (words, lyrics,
    syllables); per: the score's denominator ("chart" tokens judged, the "longer" side, or a function
    of the judgements)."""
    def wrap(fn):
        cps = (checkpoints,) if isinstance(checkpoints, str) else tuple(checkpoints)
        bad = set(cps) - set(KINDS)
        if bad:
            raise ValueError(f"{fn.__name__}: checkpoints are {KINDS}, not {sorted(bad)}")
        _REGISTRY.append(Metric(name or fn.__name__, fn, cps, per, (fn.__doc__ or "").strip()))
        return fn
    return wrap


class MetricsError(Exception):
    """An error in text_metrics.py, with the line it is on."""

    def __init__(self, message: str, line: int | None = None):
        super().__init__(message)
        self.line = line


def _line_of(e: BaseException) -> int | None:
    if isinstance(e, SyntaxError) and e.filename == FILENAME:
        return e.lineno
    for fr in reversed(traceback.extract_tb(e.__traceback__)):
        if fr.filename == FILENAME:
            return fr.lineno
    return None


def compile_text(text: str) -> tuple[dict, dict]:
    """The metrics of a text_metrics.py text: ({name: Metric}, HEADLINE); MetricsError with the line."""
    _REGISTRY.clear()
    env: dict = {"__name__": "text_metrics"}
    try:
        exec(compile(text, FILENAME, "exec"), env)  # noqa: S102  (your own metrics file, local)
    except Exception as e:  # noqa: BLE001
        _REGISTRY.clear()
        raise MetricsError(f"{type(e).__name__}: {e}", _line_of(e)) from None
    found = {m.name: m for m in _REGISTRY}
    _REGISTRY.clear()
    head = env.get("HEADLINE") or {}
    if not isinstance(head, dict):
        raise MetricsError("HEADLINE: a dict {checkpoint: metric name}")
    for kind, n in head.items():
        if kind not in KINDS or n not in found or kind not in found[n].checkpoints:
            raise MetricsError(f"HEADLINE[{kind!r}] = {n!r}: no metric of that name scoring {kind}")
    return found, dict(head)


_CACHE: dict = {}


def load_file(path: str = DEFAULT_PATH) -> tuple[dict, dict, str]:
    """The metrics of the file (cached by its content): ({name: Metric}, HEADLINE, text)."""
    if not os.path.exists(path):
        return {}, {}, ""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    key = (path, hashlib.sha1(text.encode()).hexdigest())
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = compile_text(text)
    found, head = _CACHE[key]
    return found, head, text


def params_for(path: str = DEFAULT_PATH) -> dict:
    """What the plan's metric parameters carry of the text metrics (in the metric version): the file,
    its content's hash, the names, the headline."""
    found, head, text = load_file(path)
    return {"text": {"file": path, "sha": hashlib.sha1(text.encode()).hexdigest()[:12], "names": sorted(found)},
            "headline": head}


# ----------------------------------------------------------------------------- both sides, scoring

def chart_tokens(gt) -> list[Tok]:
    """The chart's syllables: every note with text, its spaces and ~ as written, its line."""
    from evaluation.review import _lines
    idx = _lines(gt.notes)
    line_of = {i: k for k, ix in enumerate(idx) for i in ix}
    first = {ix[0] for ix in idx if ix}
    return [Tok(n.text, n.start, n.end, line_of.get(i, 0), [i], True, i in first) for i, n in enumerate(gt.notes) if n.text != ""]


def our_tokens(kind: str, data) -> list[Tok]:
    """What a step wrote (its stored view, evaluation.lines.view) as tokens."""
    if kind == "words":
        return [Tok(str(w), s, e, 0, [j]) for j, (s, e, w) in enumerate(data or [])]
    if kind == "lyrics":
        return [Tok(w, None, None, 0, [j]) for j, w in enumerate(((data or {}).get("plain") or "").split())]
    if kind == "syllables":
        return [Tok(str(w) + (" " if end else ""), s, e, 0, [j], True) for j, (s, e, w, end) in enumerate(data or [])]
    raise ValueError(f"no text in {kind}")


@dataclass
class Result:
    score: float | None
    total: float
    denom: float
    judgements: list
    categories: dict             # category -> [count, cost]


def evaluate(m: Metric, gt, kind: str, data) -> Result:
    """One metric on one step's stored view; MetricsError (with the line) when your code fails."""
    from evaluation.metrics.common import use_text
    ct, ot = chart_tokens(gt), our_tokens(kind, data)
    try:
        js = list(m.fn(ct, ot) or [])
        bad = [j for j in js if not isinstance(j, Judgement)]
        if bad:
            raise TypeError(f"return judge(...) items, not {type(bad[0]).__name__}")
        if callable(m.per):
            denom = float(m.per(js))
        else:
            nc = len({id(t) for j in js for t in j.chart})
            no = len({id(t) for j in js for t in j.ours})
            denom = float(max(nc, no) if m.per == "longer" else nc)
    except Exception as e:  # noqa: BLE001
        raise MetricsError(f"{m.name}: {type(e).__name__}: {e}", _line_of(e)) from None
    total = sum(j.cost for j in js)
    cats: dict = {}
    for j in js:
        c = cats.setdefault(j.category, [0, 0.0])
        c[0] += 1
        c[1] += j.cost
    score = max(0.0, 1.0 - total / denom) if denom > 0 and use_text(gt) else None
    return Result(score, total, denom, js, cats)


def values(text: dict | None, kind: str, gt, data) -> dict:
    """Every text metric of the plan's file that scores this checkpoint: {name: score}."""
    if not text or not text.get("file"):
        return {}
    found, _, _ = load_file(text["file"])
    out = {}
    for name, m in found.items():
        if kind in m.checkpoints:
            r = evaluate(m, gt, kind, data)
            if r.score is not None:
                out[name] = r.score
    return out


def line_losses(r: Result, n_lines: int) -> list[dict]:
    """Per chart line: cost by category in points (100 x cost / denominator); a judgement without chart
    tokens (an extra word) counts on the line before it."""
    out = [{} for _ in range(n_lines)]
    last = 0
    for j in r.judgements:
        if j.chart:
            last = j.chart[0].line
        if j.cost and r.denom and 0 <= last < n_lines:
            out[last][j.category] = out[last].get(j.category, 0.0) + 100.0 * j.cost / r.denom
    return out


TEMPLATE = '''"""Text metrics: what counts as changed, missing, extra (or any category you name) and what it costs.

Each @metric function gets the chart's tokens and ours (Tok: text, t0, t1, line) and returns judgements:
judge(category, cost, chart=..., ours=...). score = 1 - sum of costs / chart tokens judged.
Helpers: words, normalize, similarity, same, gap, overlap, pair_in_order, pair_by_time (docs in
src/evaluation/textmetrics.py and in the workbench). Edited in the workbench (Metrics) next to live
results; measured steps are scored again when this file changes, without a run.
"""
from evaluation.textmetrics import *  # noqa: F403

HEADLINE = {}   # e.g. {"words": "words_by_time"}: a checkpoint's main value (else the built-in)


@metric(checkpoints=("words", "lyrics", "syllables"))
def words_wer(chart, ours):
    """The built-in word accuracy (1 - word error rate), for comparison: words in order, every
    difference costs 1."""
    chart = normalize(words(chart, tilde="split"))
    ours = normalize(words(ours, tilde="split"))
    out = []
    for p in pair_in_order(chart, ours):
        if not p.ours:
            out.append(judge("missing", 1, chart=p.chart))
        elif not p.chart:
            out.append(judge("extra", 1, ours=p.ours))
        elif same(p):
            out.append(judge("right", 0, p.chart, p.ours))
        else:
            out.append(judge("changed", 1, p.chart, p.ours))
    return out


@metric(checkpoints=("words", "syllables"))
def words_by_time(chart, ours):
    """An example to rewrite: words paired by when they are sung (starts within 0.5 s), so a missing
    word is one nobody sings near its time; a paired word costs by how different its text is."""
    chart = normalize(words(chart))
    ours = normalize(words(ours))
    out = []
    for p in pair_by_time(chart, ours, within=0.5):
        if not p.ours:
            out.append(judge("missing", 1, chart=p.chart))
        elif not p.chart:
            out.append(judge("extra", 1, ours=p.ours))
        elif same(p):
            out.append(judge("right", 0, p.chart, p.ours))
        else:
            out.append(judge("changed", 1 - similarity(p), p.chart, p.ours))
    return out
'''
