"""Parse steps: tokens table in, tokens table out. Each works on both sides unless told otherwise."""
import re
import unicodedata

import pandas as pd


def words(t, tilde="join", hyphen="join"):
    """Syllables into words, as UltraStar writes them: a space starts or ends a word, a chart line starts a
    word. tilde: join (a syllable starting with ~ is a hold: it continues the word before, even after a
    space, and keeps that word's end; the ~ goes) | split (~ removed, spaces decide) | keep.
    hyphen: join (a trailing - joins the next syllable) | split (it ends the word) | keep.
    Rows that are already words (syl False) pass through."""
    out = []
    for _side, part in t.groupby("side", sort=False):
        cur, closed = None, True
        for r in part.itertuples(index=False):
            if not r.syl:
                out.append(r._asdict())
                cur, closed = None, True
                continue
            raw = r.text
            hold = raw.strip().startswith("~")
            txt = raw if tilde == "keep" else raw.replace("~", "")
            new = cur is None or r.newline or ((raw.startswith(" ") or closed) and not (hold and tilde == "join"))
            # a space inside one syllable ("up that" on one note) ends a word there too
            first, *more = txt.strip().split() or [""]
            if new:
                cur = {**r._asdict(), "text": first, "src": list(r.src), "syl": False}
                out.append(cur)
            else:
                cur["text"] += first
                cur["t1"] = r.t1 if r.t1 is not None else cur["t1"]
                cur["src"] = cur["src"] + list(r.src)
            for w in more:
                cur = {**r._asdict(), "text": w, "src": list(r.src), "syl": False, "newline": False}
                out.append(cur)
            closed = raw.endswith(" ") or (hold and tilde == "join" and closed)
            if cur["text"].endswith("-") and hyphen != "keep":
                if hyphen == "join":
                    cur["text"], closed = cur["text"][:-1], False
                else:
                    closed = True
    w = pd.DataFrame(out, columns=t.columns)
    w = w[w["text"] != ""].reset_index(drop=True)
    w["id"] = range(len(w))
    return w


def clean(t, lower=True, punctuation=True, keep="'", quotes=True, accents=False):
    """The usual cleaning: one way to write quotes and dashes, lower case, punctuation out (keep: these stay
    inside a word, not at its ends), accents out (ä -> a) if asked. Empty tokens go."""
    def one(s):
        s = unicodedata.normalize("NFC", s)
        if quotes:
            s = re.sub(r"[’‘´`]", "'", s)
            s = re.sub(r"[–—]", "-", s)
        if accents:
            s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
        if lower:
            s = s.lower()
        if punctuation:
            s = re.sub(r"[^\w" + re.escape(keep or "") + "]", "", s).replace("_", "")
            s = s.strip(keep or "")
        return s
    t = t.assign(text=t["text"].map(one))
    return t[t["text"] != ""].reset_index(drop=True)


def replace(t, table=None, side=None):
    """Whole words replaced by your table {word: replacement} (a replacement with spaces becomes several
    tokens); side: only "chart" or only "ours"."""
    table = table or {}
    out = []
    for r in t.to_dict("records"):
        rep = table.get(r["text"]) if side in (None, r["side"]) else None
        out += [{**r, "text": w} for w in str(rep).split()] if rep is not None else [r]
    return pd.DataFrame(out, columns=t.columns)


def drop(t, words=(), side=None):
    """Leave these words out (your list); side: only "chart" or only "ours"."""
    gone = {w.lower() for w in words}
    keep = ~(t["text"].str.lower().isin(gone) & ((t["side"] == side) if side else True))
    return t[keep].reset_index(drop=True)


def phonemes(t, language=None):
    """Adds ipa: how each token sounds (sounds.ipa), in the chart's language (t.attrs["language"], or
    `language` to force one, e.g. "en"). Languages gruut does not know get ipa None: letters only."""
    from . import sounds
    lang = sounds.gruut_language(language or t.attrs.get("language"))
    if lang is None:
        return t.assign(ipa=None)
    return t.assign(ipa=[sounds.ipa(w, lang) or None for w in t["text"]])


def repeats(t, min_run=2, gap=1.0, squeeze=True):
    """Runs of the same word in a row ("oh oh oh", "la la la", "no no no") become one token, found by
    repetition alone (no word list): adds repeat (how many in a row; 1 for everything else). A run: at least
    min_run of the same text one after another on one side, within one chart line, no pause longer than gap
    seconds. squeeze: compare with letter runs collapsed ("ooh" = "oh"; the run is then written that way)."""
    def norm(s):
        return re.sub(r"(.)\1+", r"\1", s) if squeeze else s
    rows = t.to_dict("records")
    keys = [norm(r["text"]) for r in rows]

    def same_run(a, b):
        ra, rb = rows[a], rows[b]
        return (keys[a] == keys[b] and ra["side"] == rb["side"] and ra["line"] == rb["line"]
                and not (pd.notna(ra["t1"]) and pd.notna(rb["t0"]) and rb["t0"] - ra["t1"] > gap))
    out, k = [], 0
    while k < len(rows):
        e = k
        while e + 1 < len(rows) and same_run(e, e + 1):
            e += 1
        n = e - k + 1
        if n >= min_run:
            r = dict(rows[k], text=keys[k], repeat=n, t1=rows[e]["t1"] if pd.notna(rows[e]["t1"]) else rows[k]["t1"],
                     src=[i for x in rows[k:e + 1] for i in x["src"]])
        else:
            r = dict(rows[k], repeat=1)
            e = k
        out.append(r)
        k = e + 1
    w = pd.DataFrame(out, columns=list(t.columns) + ([] if "repeat" in t.columns else ["repeat"]))
    w["id"] = range(len(w))
    return w
