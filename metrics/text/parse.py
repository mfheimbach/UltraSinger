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
            if new:
                cur = {**r._asdict(), "text": txt.strip(), "src": list(r.src), "syl": False}
                out.append(cur)
            else:
                cur["text"] += txt.strip()
                cur["t1"] = r.t1 if r.t1 is not None else cur["t1"]
                cur["src"] = cur["src"] + list(r.src)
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


# vocables: sung sounds rather than words, matched after clean() and with letter runs collapsed
# ("ooooh" -> "oh", "whoaaa" -> "whoa"); a word may chain them ("ohoh", "nanana"). VOCABLE always counts;
# REPEATED only next to another REPEATED (so "la" the article stays a word, "na na la" does not). Edit
# both to your songs.
VOCABLE = r"o+h*|a+h+|u+h+|e+h+|h*m{2,}|h+m+|w+h*o+a*h*|y+e+a+h*|y+e+h+|h+e+y+|e+y+|a+y+|h+a+|o+u+h*"
REPEATED = r"l+a+|n+a+|d+a+|d+o+|b+a+|s+h+a+|w+o+|y+a+|h+e+"


def vocables(t, vocable=VOCABLE, repeated=REPEATED, runs="merge", gap=1.0):
    """Marks vocables (oh, ooh, whoa, yeah, la la, ...): adds vocable (True / False) and repeat (how many in a
    row), and writes each with its letter runs collapsed (ooooh -> oh), so spelling variants meet.
    runs: merge (a run of the same vocable in a row on one side and line becomes one token: repeat = its
    length, times and sources joined; "oh oh oh oh" and "oh oh" then pair as one; a pause longer than gap
    seconds ends a run) | keep (one token each)."""
    def squeeze(s):
        return re.sub(r"(.)\1+", r"\1", s)
    alone, twice, rep = (re.compile(f"(?:{vocable})+"), re.compile(f"(?:{vocable}|{repeated})+"),
                         re.compile(f"(?:{repeated})+"))
    rows = t.to_dict("records")
    sq = [squeeze(r["text"]) for r in rows]
    is_v = [bool(alone.fullmatch(s)) for s in sq]
    for k, s in enumerate(sq):                    # REPEATED: only next to another vocable on the same side
        if not is_v[k] and twice.fullmatch(s):
            near = [k2 for k2 in (k - 1, k + 1) if 0 <= k2 < len(rows) and rows[k2]["side"] == rows[k]["side"]]
            is_v[k] = any(rep.fullmatch(sq[k2]) for k2 in near)
    out = []
    for r, s, v in zip(rows, sq, is_v):
        last = out[-1] if out else None
        if (runs == "merge" and v and last is not None and last["vocable"] and last["text"] == s
                and last["side"] == r["side"] and last["line"] == r["line"]
                and not (pd.notna(last["t1"]) and pd.notna(r["t0"]) and r["t0"] - last["t1"] > gap)):
            last["repeat"] += 1
            last["t1"] = r["t1"] if r["t1"] is not None else last["t1"]
            last["src"] = list(last["src"]) + list(r["src"])
            continue
        out.append({**r, "text": s if v else r["text"], "vocable": v, "repeat": 1})
    w = pd.DataFrame(out, columns=list(t.columns) + [c for c in ("vocable", "repeat") if c not in t.columns])
    w["id"] = range(len(w))
    return w
