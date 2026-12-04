"""Text metrics: the chart's words against ours, parsed and scored as metrics.yaml says.

A text metric has two halves:

  parse   steps that turn both sides into comparable tokens, in order (STEPS; your own in
          data/text_steps.py with @step). The chart starts as its syllables (note texts, with their
          spaces and ~), ours as what the step wrote: words, found lyrics or syllables.
  score   an alignment of the two token lists with a cost table instead of the word error rate's
          "every difference costs 1": a spelling variant (edit similarity >= near_at) costs
          near x (1 - similarity), a word split or merged differently (two tokens = one) costs
          split_merge, a changed, missing or extra word its own cost.
          score = 1 - total cost / chart tokens (per: chart) or / the longer side (per: longer), in 0..1.

    metrics.yaml
      headline: {words: words_lenient}        # the workbench's main value of a checkpoint (else the built-in)
      text:
        words_lenient:
          checkpoints: [words, syllables]     # what it scores (words, lyrics, syllables)
          parse: [join_syllables, lowercase, {strip_punctuation: {keep: "'"}}]
          score: {cost: {changed: 1, missing: 1, extra: 1, near: 1, split_merge: 0.25}, near_at: 0.75, per: chart}

    from evaluation import textmetrics as tm
    tm.evaluate(defn, gt, "words", view_data)   # score, the aligned tokens, the cost of each
"""
from __future__ import annotations

import copy
import importlib.util
import os
import re
import unicodedata
from dataclasses import dataclass, field

import yaml

KINDS = ("words", "lyrics", "syllables")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(ROOT, "metrics.yaml")
CUSTOM_PATH = os.path.join(ROOT, "data", "text_steps.py")


@dataclass
class Tok:
    """A token: its text, times (None for found lyrics), the chart line, where it came from."""
    text: str
    t0: float | None = None
    t1: float | None = None
    line: int = 0
    src: list = field(default_factory=list)      # chart note indices, or indices into ours
    syl: bool = False                            # still a syllable (join_syllables makes words)
    newline: bool = False                        # a chart line starts here

    def like(self, text: str) -> "Tok":
        return Tok(text, self.t0, self.t1, self.line, list(self.src), self.syl, self.newline)


# ----------------------------------------------------------------------------- parse steps

@dataclass
class Step:
    name: str
    fn: object
    defaults: dict
    doc: str
    custom: bool = False


STEPS: dict[str, Step] = {}
_CUSTOM: dict = {"mtime": None, "error": None, "names": []}


def step(name: str | None = None, **defaults):
    """Register a parse step: fn(tokens, **params) -> tokens. The docstring is its help in the workbench."""
    def wrap(fn):
        n = name or fn.__name__
        STEPS[n] = Step(n, fn, defaults, (fn.__doc__ or "").strip(), custom=_CUSTOM.get("loading", False))
        return fn
    return wrap


@step(tilde="join", hyphen="join")
def join_syllables(toks, tilde="join", hyphen="join"):
    """Syllables into words, as UltraStar writes them: a space starts or ends a word, a line starts a word.
    tilde: join (a syllable starting with ~ is a hold: it continues the word before, even after a space,
    and keeps that word's end; the ~ goes) | split (~ is just removed, spaces decide) | keep (~ stays in the text).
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
        closed = raw.endswith(" ") or (hold and tilde == "join" and closed)   # a hold keeps the word's end
        if cur.text.endswith("-") and hyphen != "keep":
            if hyphen == "join":
                cur.text, closed = cur.text[:-1], False
            else:
                closed = True
    return [t for t in out if t.text]


@step(accents=False, map={})
def unicode_fold(toks, accents=False, map={}):  # noqa: B006  (read only)
    """One way to write the same character: typographic quotes and apostrophes as ', dashes as -,
    ellipsis as ...; accents=true also drops accents and umlauts (ä -> a); map: your own
    replacements, e.g. {ß: ss}."""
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


@step()
def lowercase(toks):
    """Lower case."""
    return [t.like(t.text.lower()) for t in toks]


@step(keep="'")
def strip_punctuation(toks, keep="'"):
    """Remove everything that is not a letter or digit (keep: these characters stay inside a word,
    but not at its ends); empty tokens go."""
    keep = keep or ""
    pat = re.compile(r"[^\w" + re.escape(keep) + "]") if keep else re.compile(r"[^\w]")
    out = []
    for t in toks:
        s = pat.sub("", t.text).strip(keep) if keep else pat.sub("", t.text)
        s = s.replace("_", "")
        if s:
            out.append(t.like(s))
    return out


@step()
def drop_apostrophes(toks):
    """Remove apostrophes inside words: don't = dont, geht's = gehts."""
    return [t.like(t.text.replace("'", "")) for t in toks if t.text.replace("'", "")]


@step(chars="-/")
def split_on(toks, chars="-/"):
    """Split words at these characters (rock-n-roll -> rock n roll)."""
    out = []
    for t in toks:
        out += [t.like(p) for p in re.split("[" + re.escape(chars) + "]", t.text) if p]
    return out


def _replace(toks, table):
    out = []
    for t in toks:
        rep = table.get(t.text)
        out += [t.like(p) for p in str(rep).split()] if rep is not None else [t]
    return out


@step(map={})
def replace(toks, map={}):  # noqa: B006
    """Whole words replaced: {gonna: going to, ok: okay}; a replacement with spaces becomes several words."""
    return _replace(toks, {str(k): v for k, v in (map or {}).items()})


CONTRACTIONS = {
    "en": {"gonna": "going to", "wanna": "want to", "gotta": "got to", "gimme": "give me", "lemme": "let me",
           "kinda": "kind of", "outta": "out of", "cause": "because", "'cause": "because", "cuz": "because",
           "'til": "till", "til": "till", "ya": "you", "yeah": "yeah", "ok": "okay", "o.k.": "okay",
           "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are", "it's": "it is",
           "that's": "that is", "don't": "do not", "can't": "can not", "won't": "will not", "i'll": "i will",
           "you'll": "you will", "i've": "i have", "i'd": "i would", "isn't": "is not", "ain't": "is not",
           "nothin'": "nothing", "lovin'": "loving", "goin'": "going", "somethin'": "something"},
    "de": {"geht's": "geht es", "gibt's": "gibt es", "hab'": "habe", "hab": "habe", "is'": "ist", "nich": "nicht",
           "nix": "nichts", "'s": "es", "s'": "es", "wär'": "wäre", "würd'": "würde", "find'": "finde",
           "ich's": "ich es", "wie's": "wie es", "auf'm": "auf dem", "in'n": "in den", "'ne": "eine", "ne": "eine",
           "'nen": "einen", "nen": "einen", "'n": "ein", "mal": "mal"},
}


@step(lang=["en", "de"])
def contractions(toks, lang=("en", "de")):
    """Spoken short forms written out, the same on both sides: gonna = going to, I'm = I am, geht's =
    geht es, 'ne = eine. Run it after lowercase, before drop_apostrophes."""
    table = {}
    for code in lang or ():
        table.update(CONTRACTIONS.get(code, {}))
    return _replace(toks, table)


VOCABLES = ["oh", "ohh", "ooh", "oooh", "ah", "ahh", "aah", "uh", "uhh", "hm", "hmm", "mm", "mmm", "la", "na",
            "da", "hey", "yeah", "whoa", "wo", "woah", "ho", "huh", "eh", "ey", "ha"]


@step(words=VOCABLES)
def drop_words(toks, words=VOCABLES):  # noqa: B006
    """Leave these words out on both sides (by default sung vocables: oh, ah, la, na, yeah, hey ...)."""
    drop = {str(w).lower() for w in words or ()}
    return [t for t in toks if t.text.lower() not in drop]


@step(pattern="", repl="")
def regex(toks, pattern="", repl=""):
    """A regular expression replaced in every word (Python re); empty results go."""
    if not pattern:
        return toks
    p = re.compile(pattern)
    return [t.like(s) for t in toks for s in [p.sub(repl, t.text)] if s]


def load_custom(path: str | None = None) -> str | None:
    """Your own parse steps (data/text_steps.py, @step), reloaded when the file changed; the error or None."""
    path = path or _CUSTOM.get("path") or CUSTOM_PATH
    if path != _CUSTOM.get("path"):
        _CUSTOM.update(path=path, mtime=-1.0)
    try:
        mtime = os.path.getmtime(path) if os.path.exists(path) else None
    except OSError:
        mtime = None
    if mtime == _CUSTOM["mtime"]:
        return _CUSTOM["error"]
    for n in _CUSTOM["names"]:
        STEPS.pop(n, None)
    _CUSTOM.update(mtime=mtime, error=None, names=[])
    if mtime is None:
        return None
    before = set(STEPS)
    _CUSTOM["loading"] = True
    try:
        spec = importlib.util.spec_from_file_location("ultrasinger_text_steps", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001  (a broken custom file never breaks the built-in steps)
        _CUSTOM["error"] = f"{type(e).__name__}: {e}"
    finally:
        _CUSTOM["loading"] = False
    _CUSTOM["names"] = sorted(set(STEPS) - before)
    return _CUSTOM["error"]


# ----------------------------------------------------------------------------- definitions

def load(path: str = DEFAULT_PATH) -> dict:
    """metrics.yaml, checked: {headline: {kind: name}, text: {name: definition}}."""
    if not os.path.exists(path):
        return {"headline": {}, "text": {}}
    with open(path, encoding="utf-8") as f:
        return check(yaml.safe_load(f) or {})


def _steps_of(parse) -> list[tuple[str, dict]]:
    out = []
    for s in parse or []:
        if isinstance(s, str):
            out.append((s, {}))
        elif isinstance(s, dict) and len(s) == 1:
            (n, p), = s.items()
            out.append((str(n), dict(p or {})))
        else:
            raise ValueError(f"a parse step is a name or {{name: {{params}}}}, not {s!r}")
    return out


SCORE_DEFAULTS = {"cost": {"changed": 1.0, "missing": 1.0, "extra": 1.0, "near": 1.0, "split_merge": 0.25},
                  "near_at": 0.75, "split_at": 0.9, "per": "chart"}


def check(doc: dict) -> dict:
    """The definitions with defaults filled in; unknown steps, parameters, kinds or keys raise ValueError."""
    load_custom()
    if not isinstance(doc, dict):
        raise ValueError("metrics.yaml: a mapping with text: (and headline:)")
    unknown = set(doc) - {"text", "headline"}
    if unknown:
        raise ValueError(f"metrics.yaml: unknown keys {sorted(map(str, unknown))} (text, headline)")
    out = {"headline": dict(doc.get("headline") or {}), "text": {}}
    for name, d in (doc.get("text") or {}).items():
        where = f"text.{name}"
        if not re.fullmatch(r"[a-z][a-z0-9_]*", str(name)):
            raise ValueError(f"{where}: a metric name is lower case letters, digits and _")
        if not isinstance(d, dict):
            raise ValueError(f"{where}: a mapping with checkpoints, parse, score")
        bad = set(d) - {"checkpoints", "parse", "score", "about"}
        if bad:
            raise ValueError(f"{where}: unknown keys {sorted(map(str, bad))} (checkpoints, parse, score, about)")
        on = d.get("checkpoints") or list(KINDS)
        on = [on] if isinstance(on, str) else list(on)
        if set(on) - set(KINDS):
            raise ValueError(f"{where}.checkpoints: {list(KINDS)}")
        steps = []
        for sname, params in _steps_of(d.get("parse")):
            if sname not in STEPS:
                raise ValueError(f"{where}.parse: no step {sname!r} (steps: {sorted(STEPS)})")
            extra = set(params) - set(STEPS[sname].defaults)
            if extra:
                raise ValueError(f"{where}.parse.{sname}: no parameter {sorted(extra)} (parameters: {sorted(STEPS[sname].defaults)})")
            steps.append((sname, {**copy.deepcopy(STEPS[sname].defaults), **params}))
        if not steps or steps[0][0] != "join_syllables":
            steps.insert(0, ("join_syllables", dict(STEPS["join_syllables"].defaults)))
        sc = d.get("score") or {}
        bad = set(sc) - set(SCORE_DEFAULTS)
        if bad:
            raise ValueError(f"{where}.score: unknown keys {sorted(bad)} ({sorted(SCORE_DEFAULTS)})")
        cost = {**SCORE_DEFAULTS["cost"], **(sc.get("cost") or {})}
        bad = set(cost) - set(SCORE_DEFAULTS["cost"])
        if bad:
            raise ValueError(f"{where}.score.cost: unknown costs {sorted(bad)} ({sorted(SCORE_DEFAULTS['cost'])})")
        for k, v in cost.items():
            if v is not None and (not isinstance(v, (int, float)) or v < 0):
                raise ValueError(f"{where}.score.cost.{k}: a number >= 0 (split_merge: null = off)")
        near_at = float(sc.get("near_at", SCORE_DEFAULTS["near_at"]))
        split_at = float(sc.get("split_at", SCORE_DEFAULTS["split_at"]))
        per = sc.get("per", "chart")
        if per not in ("chart", "longer"):
            raise ValueError(f"{where}.score.per: chart | longer")
        out["text"][name] = {"on": on, "parse": steps, "cost": {k: None if v is None else float(v) for k, v in cost.items()},
                             "near_at": near_at, "split_at": split_at, "per": per, "about": str(d.get("about") or "")}
    for kind, name in out["headline"].items():
        if kind not in KINDS:
            raise ValueError(f"headline: checkpoints are {list(KINDS)}, not {kind!r}")
        if name not in out["text"] or kind not in out["text"][name]["on"]:
            raise ValueError(f"headline.{kind}: no text metric {name!r} that scores {kind}")
    return out


# ----------------------------------------------------------------------------- tokens of both sides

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


def parse(steps: list, toks: list[Tok], trace: list | None = None) -> list[Tok]:
    for name, params in steps:
        toks = STEPS[name].fn(toks, **params)
        if trace is not None:
            trace.append((name, toks))
    return toks


# ----------------------------------------------------------------------------- the alignment

def align(ref: list[str], hyp: list[str], cost: dict, near_at: float, split_at: float = 0.9):
    """Minimal-cost alignment: [(op, ref indices, hyp indices, cost)] in order.
    ops: ok, near (a spelling variant), changed, missing, extra, merge (two of ours = one chart
    word), split (one of ours = two chart words); a split or merge needs the two joined to be at
    least split_at alike (and costs split_merge plus near x the rest)."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist
    n, m = len(ref), len(hyp)
    near, chg, miss, ext, sm = cost["near"], cost["changed"], cost["missing"], cost["extra"], cost["split_merge"]

    def sub_cost(s):
        return 0.0 if s >= 1.0 else near * (1.0 - s) if s >= near_at else chg
    S = cdist(ref, hyp, scorer=Levenshtein.normalized_similarity).tolist() if n and m else []
    use_sm = sm is not None and n and m
    SM = cdist(ref, [hyp[j] + hyp[j + 1] for j in range(m - 1)], scorer=Levenshtein.normalized_similarity).tolist() if use_sm and m > 1 else None
    SS = cdist([ref[i] + ref[i + 1] for i in range(n - 1)], hyp, scorer=Levenshtein.normalized_similarity).tolist() if use_sm and n > 1 else None
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        D[i][0], B[i][0] = D[i - 1][0] + miss, 2
    for j in range(1, m + 1):
        D[0][j], B[0][j] = D[0][j - 1] + ext, 3
    for i in range(1, n + 1):
        Di, Dp, Si = D[i], D[i - 1], S[i - 1]
        Bi = B[i]
        for j in range(1, m + 1):
            best, how = Dp[j - 1] + sub_cost(Si[j - 1]), 1
            v = Dp[j] + miss
            if v < best:
                best, how = v, 2
            v = Di[j - 1] + ext
            if v < best:
                best, how = v, 3
            if SM is not None and j >= 2:                 # chart word i = ours j-1 + j
                s = SM[i - 1][j - 2]
                if s >= split_at:
                    v = Dp[j - 2] + sm + (near * (1.0 - s) if s < 1.0 else 0.0)
                    if v < best:
                        best, how = v, 4
            if SS is not None and i >= 2:                 # chart words i-1 + i = ours j
                s = SS[i - 2][j - 1]
                if s >= split_at:
                    v = D[i - 2][j - 1] + sm + (near * (1.0 - s) if s < 1.0 else 0.0)
                    if v < best:
                        best, how = v, 5
            Di[j], Bi[j] = best, how
    ops, i, j = [], n, m
    while i or j:
        how = B[i][j]
        if how == 1:
            s = S[i - 1][j - 1]
            c = sub_cost(s)
            ops.append(("ok" if c == 0 else "near" if s >= near_at else "changed", [i - 1], [j - 1], c))
            i, j = i - 1, j - 1
        elif how == 2:
            ops.append(("missing", [i - 1], [], miss))
            i -= 1
        elif how == 3:
            ops.append(("extra", [], [j - 1], ext))
            j -= 1
        elif how == 4:
            ops.append(("merge", [i - 1], [j - 2, j - 1], D[i][j] - D[i - 1][j - 2]))
            i, j = i - 1, j - 2
        else:
            ops.append(("split", [i - 2, i - 1], [j - 1], D[i][j] - D[i - 2][j - 1]))
            i, j = i - 2, j - 1
    return ops[::-1], D[n][m]


@dataclass
class Result:
    score: float | None
    total: float
    denom: int
    ops: list                 # (op, ref indices, hyp indices, cost)
    chart: list[Tok]
    ours: list[Tok]
    counts: dict


def evaluate(defn: dict, gt, kind: str, data, trace: dict | None = None) -> Result:
    """One text metric on one step's stored view; trace: filled with each side's tokens after every step."""
    from evaluation.metrics.common import use_text
    ct = parse(defn["parse"], chart_tokens(gt), trace.setdefault("chart", []) if trace is not None else None)
    ot = parse(defn["parse"], our_tokens(kind, data), trace.setdefault("ours", []) if trace is not None else None)
    ops, total = align([t.text for t in ct], [t.text for t in ot], defn["cost"], defn["near_at"], defn.get("split_at", 0.9))
    denom = max(len(ct), len(ot)) if defn["per"] == "longer" else len(ct)
    counts = {k: 0 for k in ("ok", "near", "changed", "missing", "extra", "merge", "split")}
    for op, *_ in ops:
        counts[op] += 1
    score = max(0.0, 1.0 - total / denom) if denom and use_text(gt) else None
    return Result(score, total, denom, ops, ct, ot, counts)


def values(text_defs: dict, kind: str, gt, data) -> dict:
    """Every text metric that scores this checkpoint: {name: score} (for the step metrics)."""
    out = {}
    for name, d in (text_defs or {}).items():
        if kind in d["on"]:
            r = evaluate(d, gt, kind, data)
            if r.score is not None:
                out[name] = r.score
    return out


def line_losses(r: Result, n_lines: int) -> list[dict]:
    """Per chart line: the cost by op in points (100 x cost / denominator), extras with the word before."""
    out = [dict.fromkeys(("changed", "near", "missing", "extra", "split"), 0.0) for _ in range(n_lines)]
    last = 0
    for op, ri, _hi, c in r.ops:
        if ri:
            last = r.chart[ri[0]].line
        if op == "ok" or not r.denom:
            continue
        key = "split" if op in ("merge", "split") else op
        if 0 <= last < n_lines:
            out[last][key] += 100.0 * c / r.denom
    return out
