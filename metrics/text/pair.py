"""Pair steps: tokens table in, pairs table out (pair, chart, ours: lists of token ids), with the texts,
times and chart line of both sides added by describe() so the grade steps and the workbench can read them."""
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from . import sounds as _sounds


def similarity(a, b):
    """Edit similarity 0..1 of two texts (1 - normalised Levenshtein distance)."""
    return Levenshtein.normalized_similarity(a, b)


def word_cost(a, b, a_ipa=None, b_ipa=None):
    """The cost of pairing two words: 1 - letter similarity, or 1 - sound similarity where that is
    smaller (both IPA given, see parse.phonemes). in_order(sounds=True) computes this for all pairs."""
    if a == b:
        return 0.0
    c = 1.0 - similarity(a, b)
    s = _sounds.similarity(a_ipa, b_ipa)
    return c if s is None else min(c, 1.0 - s)


def describe(pairs, t):
    """Adds chart_text, ours_text (several tokens joined by spaces), chart_t0, ours_t0, line; and
    chart_ipa, ours_ipa (joined without spaces) when the tokens have ipa."""
    col = {c: dict(zip(t["id"], t[c])) for c in ("text", "t0", "line", "ipa") if c in t.columns}
    def text(ids):
        return " ".join(col["text"][i] for i in ids)
    def t0(ids):
        v = [col["t0"][i] for i in ids if pd.notna(col["t0"][i])]
        return min(v) if v else None
    lines, last = [], 0
    for ids in pairs["chart"]:
        if len(ids):
            last = int(col["line"][ids[0]])
        lines.append(last)
    pairs = pairs.assign(chart_text=pairs["chart"].map(text), ours_text=pairs["ours"].map(text),
                         chart_t0=pairs["chart"].map(t0), ours_t0=pairs["ours"].map(t0), line=lines)
    if "ipa" in col:
        def ipa(ids):
            v = [col["ipa"][i] for i in ids]
            return "".join(v) if v and all(isinstance(x, str) for x in v) else None
        pairs = pairs.assign(chart_ipa=pairs["chart"].map(ipa), ours_ipa=pairs["ours"].map(ipa))
    return pairs


def in_order(t, cost=None, missing=1.0, extra=1.0, join=None, sounds=False):
    """Pairs by text alone, in order, ignoring all times (the alignment with the least total cost, as the
    word error rate does). cost(chart_text, ours_text) -> the cost of pairing two words (default: 0 if
    equal, else 1 - similarity); sounds: the default cost is word_cost with the tokens' ipa (needs
    parse.phonemes first); missing / extra: the cost of leaving one out; join(chart_text, ours_text)
    -> the cost of pairing two tokens with one, joined without a space (default: off)."""
    c = t[t["side"] == "chart"].reset_index(drop=True)
    o = t[t["side"] == "ours"].reset_index(drop=True)
    ct, ot = list(c["text"]), list(o["text"])
    if cost is None and ct and ot:
        # every chart word against every word of ours at once: 1 - letter similarity (0 if equal)
        S = 1.0 - cdist(ct, ot, scorer=Levenshtein.normalized_similarity)
        if sounds:
            if "ipa" not in t.columns:
                raise ValueError("in_order(sounds=True) needs the ipa column: add parse.phonemes to the parse steps")
            # word_cost for all pairs at once: compare sounds only where they could cost less than the
            # letters (every sound one word has more than the other costs at least 1/2 to leave out)
            ci, oi = list(c["ipa"]), list(o["ipa"])
            la = np.array([len(_sounds.features(x)) if isinstance(x, str) and x else 0 for x in ci])[:, None]
            lb = np.array([len(_sounds.features(x)) if isinstance(x, str) and x else 0 for x in oi])[None, :]
            bound = 0.5 * np.abs(la - lb) / np.maximum(np.maximum(la, lb), 1)
            for i, j in zip(*((S > 0) & (la > 0) & (lb > 0) & (bound < S)).nonzero()):
                v = _sounds.similarity(ci[i], oi[j])
                if v is not None and 1.0 - v < S[i, j]:
                    S[i, j] = 1.0 - v
        S = S.tolist()
        def sub_ij(i, j):
            return S[i][j]
    else:
        sub = cost or (lambda a, b: 0.0 if a == b else 1.0 - similarity(a, b))
        def sub_ij(i, j):
            return sub(ct[i], ot[j])
    n, m = len(ct), len(ot)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        D[i][0], B[i][0] = D[i - 1][0] + missing, 2
    for j in range(1, m + 1):
        D[0][j], B[0][j] = D[0][j - 1] + extra, 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, how = D[i - 1][j - 1] + sub_ij(i - 1, j - 1), 1
            if D[i - 1][j] + missing < best:
                best, how = D[i - 1][j] + missing, 2
            if D[i][j - 1] + extra < best:
                best, how = D[i][j - 1] + extra, 3
            if join is not None and j >= 2:
                v = join(ct[i - 1], ot[j - 2] + ot[j - 1])
                if v is not None and D[i - 1][j - 2] + v < best:
                    best, how = D[i - 1][j - 2] + v, 4
            if join is not None and i >= 2:
                v = join(ct[i - 2] + ct[i - 1], ot[j - 1])
                if v is not None and D[i - 2][j - 1] + v < best:
                    best, how = D[i - 2][j - 1] + v, 5
            D[i][j], B[i][j] = best, how
    rows, i, j = [], n, m
    while i or j:
        how = B[i][j]
        if how == 1:
            rows.append(([i - 1], [j - 1])); i, j = i - 1, j - 1
        elif how == 2:
            rows.append(([i - 1], [])); i -= 1
        elif how == 3:
            rows.append(([], [j - 1])); j -= 1
        elif how == 4:
            rows.append(([i - 1], [j - 2, j - 1])); i, j = i - 1, j - 2
        else:
            rows.append(([i - 2, i - 1], [j - 1])); i, j = i - 2, j - 1
    rows.reverse()
    cid, oid = list(c["id"]), list(o["id"])
    pairs = pd.DataFrame({"pair": range(len(rows)),
                          "chart": [[int(cid[k]) for k in a] for a, _ in rows],
                          "ours": [[int(oid[k]) for k in b] for _, b in rows]})
    return describe(pairs, t)


def by_time(t, within=0.5):
    """Pairs by when they are sung: one-to-one, starts at most `within` seconds apart (as many pairs as
    possible, then the closest). Unpaired tokens come as pairs with one side empty, in time order."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    c = t[t["side"] == "chart"].reset_index(drop=True)
    o = t[t["side"] == "ours"].reset_index(drop=True)
    if o["t0"].isna().any():
        raise ValueError("by_time needs times on our side (found lyrics have none): use in_order")
    pairs = []
    if len(c) and len(o):
        d = np.abs(c["t0"].to_numpy(float)[:, None] - o["t0"].to_numpy(float)[None, :])
        ok = d <= within
        rows, cols = linear_sum_assignment(np.where(ok, d - 2 * (within + 1), 0.0))
        pairs = [(i, j) for i, j in zip(rows, cols) if ok[i, j]]
    pc, po = {i for i, _ in pairs}, {j for _, j in pairs}
    items = [([i], [j], c.at[i, "t0"]) for i, j in pairs] + [([i], [], c.at[i, "t0"]) for i in range(len(c)) if i not in pc] \
        + [([], [j], o.at[j, "t0"]) for j in range(len(o)) if j not in po]
    items.sort(key=lambda x: x[2])
    p = pd.DataFrame({"pair": range(len(items)), "chart": [[int(c.at[i, "id"]) for i in a] for a, _, _ in items],
                      "ours": [[int(o.at[j, "id"]) for j in b] for _, b, _ in items]})
    return describe(p, t)
