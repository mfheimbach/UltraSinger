"""Lines: a checkpoint artifact against the chart, line by line, on one zoomable timeline per song.

Every checkpoint the workbench measures (evaluation.checkpoints) gets the same view as the written chart:
the chart's lines, each with what it loses on the step's headline metric, split into terms that add up
exactly to 100 - headline (points). The artifact itself comes from the step views the engine stores while
it measures (`view`, results/steps/views), so the page is drawn from stored data, without a run.

  words      word_acc = 1 - word error rate: changed, missing and extra words (jiwer alignment)
  lyrics     lyrics_acc: the same, for the found lyrics (no times: a text comparison per line)
  syllables  syllable_start_score: onsets paired one-to-one within tau: start cost, missing, extra
  pitch      pitch_both: chart and curve judge each other: off pitch, not voiced, voiced off the chart
  notes      note_score and its terms (evaluation.review): start, end, pitch, text, missing, extra
  file.txt   the same, for the written chart

    from evaluation import lines
    lines.build(plan, overrides, position, step)   # the page (HTML) for a step of a measured configuration
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from evaluation import usdx
from evaluation.metrics.common import _norm_words, use_text
from evaluation.metrics.steps import ULTRASTAR_C4_MIDI, VOICED_CONF

DOMINANT = 0.15     # a pair whose largest cost is below this is drawn as close to the chart (no colour)

# what each kind's page shows: terms (add up to the loss), their colours (review.css --t-*), the chips
NOTE_CHIPS = [("overview", "All terms", ["start", "end", "pitch", "text", "missing", "extra"]),
              ("start", "Start", ["start"]), ("end", "End", ["end"]), ("pitch", "Pitch", ["pitch"]),
              ("text", "Text", ["text"]), ("missing", "Missing & extra", ["missing", "extra"])]
WORD_TERMS = ["changed", "missing", "extra"]
KINDS = {
    "notes": {"head": "note score", "terms": ["start", "end", "pitch", "text", "missing", "extra"], "chips": NOTE_CHIPS,
              "labels": {"missing": "missing (a chart note, none of ours)", "extra": "extra (a note of ours, none in the chart)"},
              "explain": {
                  "overview": "Every chart note is paired with at most one of our notes (their starts within 1 s; the pairing "
                              "maximises the total similarity). A pair loses up to four equal parts: start, end, pitch and "
                              "text. A note without a partner loses everything. Loss = 100 − note score, and the terms add "
                              "up to it exactly. Chart notes are outlined boxes; our note is the bar inside, in the colour of "
                              "its largest error, dark when it is close to the chart.",
                  "start": "How far our note starts from the chart's: cost = |difference| ÷ 1 s, capped at 1. The coloured "
                           "line joins the two starts.",
                  "end": "The same for the end of the note: notes that are too long or too short show here.",
                  "pitch": "Distance in semitones, folded into one octave (an octave off counts as 0), cost = distance ÷ 6, "
                           "capped at 1. Our notes are drawn in the chart's octave.",
                  "text": "How alike the syllables are: cost = 1 − similarity (edit distance). The chart's syllable is "
                          "written above its note, ours below.",
                  "missing": "Notes without a partner cost 1 each: a chart note we didn't sing (pink outline) or a note "
                             "of ours the chart doesn't have (violet)."}},
    "syllables": {"head": "syllable start score", "terms": ["start", "missing", "extra"],
                  "chips": [("overview", "All terms", ["start", "missing", "extra"]), ("start", "Start", ["start"]),
                            ("missing", "Missing & extra", ["missing", "extra"])],
                  "labels": {"start": "start (paired, off)", "missing": "missing (a chart syllable, none of ours)",
                             "extra": "extra (a syllable of ours, none in the chart)"},
                  "explain": {
                      "overview": "Chart syllables (its notes) against our syllables, by their starts: paired one-to-one "
                                  "within the tolerance tau; a pair costs (difference ÷ tau)², an unpaired start costs 1. "
                                  "Loss = 100 − syllable start score. Syllables have no pitch: ours are drawn at the pitch "
                                  "of the chart note they are paired with.",
                      "start": "Paired starts: the coloured line joins the chart's start and ours.",
                      "missing": "Chart syllables without one of ours (pink outline), syllables of ours without a chart "
                                 "syllable (violet)."}},
    "words": {"head": "word accuracy", "terms": WORD_TERMS,
              "chips": [("overview", "All terms", WORD_TERMS), ("changed", "Changed", ["changed"]),
                        ("missing", "Missing & extra", ["missing", "extra"])],
              "labels": {"changed": "changed (another word in its place)", "missing": "missing (a chart word, none of ours)",
                         "extra": "extra (a word of ours, none in the chart)"},
              "explain": {
                  "overview": "Our words aligned to the chart's (word error rate, lowercased, punctuation dropped). Loss = "
                              "100 − word accuracy = changed + missing + extra words, per chart word. Chart words are "
                              "boxes at their notes' pitch; ours are drawn at their own times.",
                  "changed": "Another word where the chart has one (amber): ours below, the chart's above.",
                  "missing": "Chart words we don't have (pink outline), words of ours the chart doesn't have (violet)."}},
    "lyrics": {"head": "lyrics accuracy", "terms": WORD_TERMS,
               "chips": [("overview", "All terms", WORD_TERMS), ("changed", "Changed", ["changed"]),
                         ("missing", "Missing & extra", ["missing", "extra"])],
               "labels": {"changed": "changed", "missing": "missing", "extra": "extra"},
               "explain": {"overview": "The found lyrics (best candidate) aligned to the chart's words. Loss = 100 − lyrics "
                                       "accuracy = changed + missing + extra words. Found lyrics have no times: each line "
                                       "shows the chart's words with ours in place.",
                           "changed": "Another word where the chart has one: the chart's word struck, ours after it.",
                           "missing": "Chart words not in the found lyrics (struck, pink), found words the chart doesn't "
                                      "have (violet)."}},
    "pitch": {"head": "pitch, both ways", "terms": ["pitch", "unvoiced", "extra"],
              "chips": [("overview", "All terms", ["pitch", "unvoiced", "extra"]), ("pitch", "Off pitch", ["pitch"]),
                        ("unvoiced", "Not voiced", ["unvoiced"]), ("extra", "Voiced off the chart", ["extra"])],
              "labels": {"pitch": "off pitch (voiced, more than ½ semitone off)", "unvoiced": "not voiced (or not confident)",
                         "extra": "voiced where the chart sings nothing"},
              "colours": {"unvoiced": "missing"},
              "explain": {
                  "overview": "The pitch curve and the chart judge each other; the score is the mean of both directions. "
                              "The chart's side: every frame inside a pitched chart note, right if the curve is voiced "
                              "and within half a semitone of the note's pitch class. The curve's side: every voiced "
                              "frame, right if it lies on a chart note at its pitch class. Loss = 100 − score: an off-pitch "
                              "frame costs on both sides, an unvoiced one on the chart's, a voiced frame outside the notes "
                              "on the curve's. The curve is drawn in the chart note's octave; outside the notes in violet.",
                  "pitch": "Voiced frames more than half a semitone off (green curve): they cost on both sides.",
                  "unvoiced": "Frames inside a chart note where the curve is not voiced: the pink part of the note.",
                  "extra": "Voiced frames where the chart has no note (violet curve): backing vocals, bleed, "
                           "ad-libs the chart leaves out, or notes our chart would invent."}},
}
KINDS["file.txt"] = {**KINDS["notes"], "head": "note score"}
CAT_COLOURS = ("text", "missing", "extra", "start", "end", "pitch")      # review.css --t-*: categories in turn


def tm_spec(name: str, categories: list[str], about: str = "") -> dict:
    """The page of a text metric (metrics/text): its own categories, coloured in turn."""
    cols = {c: CAT_COLOURS[i % len(CAT_COLOURS)] for i, c in enumerate(categories)}
    return {"head": name, "terms": list(categories), "colours": cols,
            "chips": [("overview", "All", list(categories))] + [(c, c, [c]) for c in categories],
            "labels": {c: c for c in categories},
            "explain": {"overview": f"{name} (metrics/text){': ' + about if about else ''}. Loss = 100 − its value; "
                                    "the categories add up to it. Chart words are boxes at their notes' pitch, ours in "
                                    "the colour of their category.", **{c: f"Judged {c} by {name}." for c in categories}},
            "tm": True}


def kind_of(artifact: str) -> str:
    return "file.txt" if artifact == "file.txt" else artifact.split(".", 1)[0]


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _r(x, k=3):
    return None if x is None else round(float(x), k)


# ----------------------------------------------------------------------------- views (stored by the engine)

def view(artifact: str, value):
    """What the lines page needs of an artifact, independent of the chart (JSON); None: nothing to store
    (the written chart is stored as a chart)."""
    kind = kind_of(artifact)
    if kind == "words":
        return [[_r(getattr(w, "start", None), 4), _r(getattr(w, "end", None), 4), str(w.word)] for w in value]
    if kind == "lyrics":
        plain = next((c.get("plain") for c in value or [] if (c.get("plain") or "").strip()), None)
        return {"plain": plain or ""}
    if kind == "syllables":
        return [[_r(s.start, 4), _r(s.end, 4), str(s.word), bool(getattr(s, "is_word_end", False))]
                + ([s.placement] if getattr(s, "placement", None) else []) for s in value]   # 5th: segment.onto_notes
    if kind == "pitch":
        t = np.asarray(value.times, float)
        f = np.asarray(value.frequencies, float)
        c = np.asarray(value.confidence, float)
        voiced = (f > 0) & (c >= VOICED_CONF)
        midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0), np.nan)
        return {"t": [round(float(x), 4) for x in t], "m": [None if np.isnan(x) else round(float(x), 4) for x in midi]}
    if kind == "notes":
        import librosa
        return [[_r(n.start, 4), _r(n.end, 4), int(librosa.note_to_midi(n.note)) - ULTRASTAR_C4_MIDI, str(n.word),
                 bool(getattr(n, "line_start", False)), getattr(n, "kind", None) or ":"] for n in value]
    return None


def notes_song(gt: usdx.Song, data: list) -> usdx.Song:
    s = usdx.Song(path="", headers={"LANGUAGE": gt.headers.get("LANGUAGE", "")})
    s.notes = [usdx.Note(k or ":", float(a), float(b), int(p), w, bool(ls)) for a, b, p, w, ls, k in data]
    return s


# ----------------------------------------------------------------------------- the chart's lines

def _chart_lines(gt: usdx.Song):
    from evaluation.review import _lines
    idx = _lines(gt.notes)
    line_of = {i: k for k, ix in enumerate(idx) for i in ix}
    return idx, line_of


def _centres(gt: usdx.Song, idx) -> list[float]:
    return [float(np.median([gt.notes[i].pitch for i in ix if gt.notes[i].pitched] or [0])) for ix in idx]


def _line_of_time(starts: list[float], t: float) -> int:
    return max(0, int(np.searchsorted(starts, t, side="right")) - 1)


def _octave(p: float, target: float) -> float:
    return p + 12 * round((target - p) / 12)


def _finish(gt, idx, entries, extras, terms, score, extra=None) -> dict:
    """The lines (span over chart and ours, words, loss by term in points) and the pitch range."""
    lines = []
    for k, ix in enumerate(idx):
        here = [e for e in entries if e["k"] == k] + [e for e in extras if e["k"] == k]
        ts = [gt.notes[i].start for i in ix] + [gt.notes[i].end for i in ix]
        for e in here:
            for key in ("c", "o"):
                if e.get(key):
                    ts += [e[key][0], e[key][1]]
        loss = {t: round(sum(e.get("loss", {}).get(t, 0.0) for e in here) * 100, 4) for t in terms}
        lines.append({"t0": round(min(ts), 3), "t1": round(max(ts), 3),
                      "words": "".join(gt.notes[i].text for i in ix).strip(), "loss": loss})
    ys = [e[key][2] for e in entries + extras for key in ("c", "o") if e.get(key)] or [0]
    out = {"lines": lines, "notes": [{k: v for k, v in e.items() if k != "loss"} for e in entries],
           "extras": [{k: v for k, v in e.items() if k != "loss"} for e in extras],
           "lo": int(np.floor(min(ys))) - 1, "hi": int(np.ceil(max(ys))) + 1,
           "dur": round(max(ln["t1"] for ln in lines) + 0.5, 3) if lines else 1.0, "score": score}
    out.update(extra or {})
    return out


# ----------------------------------------------------------------------------- per kind

def notes_data(gt: usdx.Song, pred: usdx.Song, params: dict | None = None) -> dict:
    from evaluation import review
    tr = review.terms(gt, pred, params)
    d = review.song_data(tr, "")
    d.update(score=tr["score"], counts=[["pairs", tr["pairs"], None], ["missing", tr["missing"], "missing"],
                                       ["extra", tr["extra"], "extra"]], use_text=tr["use_text"])
    return d


def _pair_times(g: np.ndarray, p: np.ndarray, tau: float):
    """boundary_score's pairing: [(i, j, cost)] and the number of events (pairs + unpaired)."""
    from scipy.optimize import linear_sum_assignment
    n, m = len(g), len(p)
    if n == 0 or m == 0:
        return [], n + m
    cost = np.minimum(((g[:, None] - p[None, :]) / tau) ** 2, 1.0)
    rows, cols = linear_sum_assignment(np.where(cost < 1.0, cost - 2.0, 0.0))
    pairs = [(int(i), int(j), float(cost[i, j])) for i, j in zip(rows, cols) if cost[i, j] < 1.0]
    return pairs, len(pairs) + (n - len(pairs)) + (m - len(pairs))


def syllables_data(gt: usdx.Song, syl: list, tau: float) -> dict:
    """Chart syllables (notes with text or pitch, as syllables_metrics) against ours, by their starts."""
    idx, line_of = _chart_lines(gt)
    centre = _centres(gt, idx)
    starts = [gt.notes[ix[0]].start for ix in idx]
    gi = [i for i, n in enumerate(gt.notes) if n.text.replace("~", "").strip() or n.pitched]
    pairs, events = _pair_times(np.array([gt.notes[i].start for i in gi]), np.array([s[0] for s in syl]), tau)
    partner = {i: (j, c) for i, j, c in pairs}
    taken = {j for _, j, _ in pairs}
    entries, extras = [], []
    for a, i in enumerate(gi):
        n, k = gt.notes[i], line_of[i]
        cy = n.pitch if n.pitched else int(round(centre[k]))
        e = {"c": [_r(n.start), _r(n.end), cy, n.text.strip()], "o": None, "k": k}
        if a in partner:
            j, c = partner[a]
            s = syl[j]
            e.update(o=[s[0], s[1], cy, s[2].strip()], cost={"start": round(c, 3), "end": 0, "pitch": 0, "text": 0},
                     dom="start" if c >= DOMINANT else "", loss={"start": c / events},
                     tip=f'chart "{n.text.strip()}" {n.start:.2f}–{n.end:.2f} s\nours "{s[2].strip()}" {s[0]:.2f}–{s[1]:.2f} s'
                         f"\nstart {(s[0] - n.start) * 1000:+.0f} ms · cost {c:.2f} · loss {c / events * 100:.2f} points")
        else:
            e.update(loss={"missing": 1 / events},
                     tip=f'chart "{n.text.strip()}" {n.start:.2f}–{n.end:.2f} s\nno syllable of ours within tau: missing, '
                         f"{100 / events:.2f} points")
        entries.append(e)
    for j, s in enumerate(syl):
        if j in taken:
            continue
        k = _line_of_time(starts, s[0])
        extras.append({"o": [s[0], s[1], int(round(centre[k])), s[2].strip()], "k": k, "loss": {"extra": 1 / events},
                       "tip": f'ours "{s[2].strip()}" {s[0]:.2f}–{s[1]:.2f} s: no chart syllable within tau: extra, '
                              f"{100 / events:.2f} points"})
    score = None if not gi or not syl else 1.0 - sum(sum(e["loss"].values()) for e in entries + extras)
    if gi and not syl:
        score = 0.0
    return _finish(gt, idx, entries, extras, KINDS["syllables"]["terms"], score,
                   {"counts": [["pairs", len(pairs), None], ["missing", len(gi) - len(pairs), "missing"],
                               ["extra", len(syl) - len(pairs), "extra"]]})


def _chart_words(gt: usdx.Song) -> list[dict]:
    """The chart's words as Song.words splits them, each with its notes."""
    out, cur, ix = [], "", []

    def push():
        out.append({"w": cur, "ix": list(ix)})
    for i, n in enumerate(gt.notes):
        t = n.text.replace("~", "")
        if (t.startswith(" ") or n.line_start) and cur:
            push()
            cur, ix = "", []
        if t.strip() or cur:
            ix.append(i)
        cur += t.strip()
        if t.endswith(" ") and cur:
            push()
            cur, ix = "", []
    if cur:
        push()
    return out


def _tok(w: str) -> str:
    return _norm_words([w])


def _align(ref: list[str], hyp: list[str]) -> tuple[list, list]:
    """Per reference token: ("ok" | "changed" | "missing", hyp index or None); the inserted hyp indices
    with the reference token they follow (-1: before the first). As jiwer counts the word error rate."""
    import jiwer
    ops: list = [("missing", None)] * len(ref)
    ins: list = []
    if not ref:
        return [], [(-1, j) for j in range(len(hyp))]
    if not hyp:
        return ops, ins
    for ch in jiwer.process_words(" ".join(ref), " ".join(hyp)).alignments[0]:
        if ch.type == "insert":
            ins += [(ch.ref_start_idx - 1, j) for j in range(ch.hyp_start_idx, ch.hyp_end_idx)]
            continue
        for a in range(ch.ref_end_idx - ch.ref_start_idx):
            r = ch.ref_start_idx + a
            if ch.type == "equal":
                ops[r] = ("ok", ch.hyp_start_idx + a)
            elif ch.type == "substitute":
                ops[r] = ("changed", ch.hyp_start_idx + a)
            else:
                ops[r] = ("missing", None)
    return ops, ins


def words_data(gt: usdx.Song, words: list, plain: str | None = None) -> dict:
    """Our words (timed: words; plain: found lyrics, no times) against the chart's, by the word error rate."""
    idx, line_of = _chart_lines(gt)
    centre = _centres(gt, idx)
    starts = [gt.notes[ix[0]].start for ix in idx]
    cw = [w for w in _chart_words(gt) if _tok(w["w"])]
    hyp_words = [[None, None, x] for x in plain.split()] if plain is not None else words
    hw = [w for w in hyp_words if _tok(w[2])]
    ref, hyp = [_tok(w["w"]) for w in cw], [_tok(w[2]) for w in hw]
    scored = use_text(gt) and bool(ref)
    ops, ins = _align(ref, hyp)
    n = max(1, len(ref))
    entries, extras, text = [], [], [[] for _ in idx]
    for w, (op, j) in zip(cw, ops):
        nts = [gt.notes[i] for i in w["ix"]]
        k = line_of[w["ix"][0]]
        y = float(np.median([x.pitch for x in nts if x.pitched] or [centre[k]]))
        y = int(round(y))
        c = [_r(nts[0].start), _r(nts[-1].end), y, w["w"]]
        e = {"c": c, "o": None, "k": k}
        loss = {} if not scored else ({"changed": 1 / n} if op == "changed" else {"missing": 1 / n} if op == "missing" else {})
        e["loss"] = loss
        if j is not None:
            h = hw[j]
            o0, o1 = (h[0], h[1]) if h[0] is not None else (c[0], c[1])
            if o1 is None:
                o1 = o0 + 0.3
            e.update(o=[_r(o0), _r(o1), y, h[2]], cost={"start": 0, "end": 0, "pitch": 0, "text": 1 if op == "changed" else 0},
                     dom="text" if op == "changed" else "")
            e["tip"] = (f'chart "{w["w"]}" {c[0]:.2f}–{c[1]:.2f} s\nours "{h[2]}"'
                        + (f" {h[0]:.2f} s" if h[0] is not None else "") + f"\n{op}"
                        + (f", {100 / n:.2f} points" if loss else ""))
        else:
            e["tip"] = f'chart "{w["w"]}" {c[0]:.2f}–{c[1]:.2f} s\nnot in ours: missing' + (f", {100 / n:.2f} points" if loss else "")
        entries.append(e)
    after_of: dict = {}
    for after, j in ins:
        after_of.setdefault(after, []).append(j)
    for after, js in after_of.items():
        k0 = line_of[cw[after]["ix"][0]] if after >= 0 else 0    # an extra word belongs to the line of the word before
        for j in js:
            h, k = hw[j], k0
            if h[0] is not None:
                k = _line_of_time(starts, h[0])
                o0, o1 = h[0], h[1] if h[1] is not None else h[0] + 0.3
            else:                                     # untimed: one after another behind the word before
                o0 = (entries[after]["c"][1] if after >= 0 else (starts[0] if starts else 0.0)) + 0.3 * js.index(j)
                o1 = o0 + 0.3
            extras.append({"o": [_r(o0), _r(o1), int(round(centre[k])), h[2]], "k": k, "loss": {"extra": 1 / n} if scored else {},
                           "tip": f'ours "{h[2]}": not in the chart: extra' + (f", {100 / n:.2f} points" if scored else "")})
    for r in range(-1, len(cw)):                    # the text view: chart words in order, extra words after theirs
        if r >= 0:
            op, j = ops[r]
            text[line_of[cw[r]["ix"][0]]].append([op, cw[r]["w"], hw[j][2] if j is not None else None])
        for j in after_of.get(r, []):
            text[line_of[cw[r]["ix"][0]] if r >= 0 else 0].append(["extra", None, hw[j][2]])
    if scored:
        wrong = sum(1 for op, _ in ops if op != "ok") + len(ins)
        score = max(0.0, 1.0 - wrong / n)
    else:
        score = None
    counts = [["right", sum(1 for op, _ in ops if op == "ok"), None],
              ["changed", sum(1 for op, _ in ops if op == "changed"), "changed"],
              ["missing", sum(1 for op, _ in ops if op == "missing"), "missing"], ["extra", len(ins), "extra"]]
    d = _finish(gt, idx, entries, extras, WORD_TERMS, score, {"counts": counts, "use_text": scored})
    if plain is not None:
        d["text"] = text
    return d


def pitch_data(gt: usdx.Song, pv: dict) -> dict:
    """The curve over the chart's pitched notes: per frame inside a note right, off pitch or not voiced."""
    idx, line_of = _chart_lines(gt)
    centre = _centres(gt, idx)
    starts = [gt.notes[ix[0]].start for ix in idx]
    t = np.asarray(pv["t"], float)
    m = np.array([np.nan if x is None else x for x in pv["m"]], float)
    owner = np.full(t.size, -1)
    for i, n in enumerate(gt.notes):           # as pitch_metrics: a later note overwrites an earlier one
        if n.pitched:
            owner[(t >= n.start) & (t < n.end)] = i
    sung = owner >= 0
    total = int(sung.sum())
    voiced = ~np.isnan(m)
    want = np.where(sung, np.array([gt.notes[i].pitch for i in np.maximum(owner, 0)]) + ULTRASTAR_C4_MIDI, np.nan) if t.size else m
    d = np.abs(m - want) % 12
    ok = sung & voiced & (np.minimum(d, 12 - d) <= 0.5)
    off = sung & voiced & ~ok
    unv = sung & ~voiced
    nv = int(voiced.sum())
    cs = 0.5 / total if total else 0.0          # a frame's share on the chart's side
    cv = 0.5 / nv if nv else 0.0                # on the curve's side
    entries = []
    for i, n in enumerate(gt.notes):
        if not n.pitched:
            continue
        k = line_of[i]
        fr = owner == i
        nf = int(fr.sum())
        if not nf:
            continue
        a, b, u = int(ok[fr].sum()), int(off[fr].sum()), int(unv[fr].sum())
        pts = [[round(float(tt), 3), round(_octave(mm - ULTRASTAR_C4_MIDI, n.pitch), 2), int(kk)]
               for tt, mm, kk in zip(t[fr & voiced], m[fr & voiced], ok[fr & voiced])]
        loss = {"pitch": b * (cs + cv), "unvoiced": u * cs} if total else {}
        dom = "pitch" if b / nf >= DOMINANT and b >= u else "unvoiced" if u / nf >= DOMINANT else ""
        entries.append({"c": [_r(n.start), _r(n.end), n.pitch, n.text.strip()], "o": None, "k": k, "pts": pts,
                        "share": [round(a / nf, 3), round(b / nf, 3), round(u / nf, 3)], "dom": dom, "loss": loss,
                        "tip": f'chart "{n.text.strip()}" {n.start:.2f}–{n.end:.2f} s, {nf} frames: right {a / nf:.0%}, '
                               f"off pitch {b / nf:.0%}, not voiced {u / nf:.0%}"
                               + (f"\nloss {(b * (cs + cv) + u * cs) * 100:.2f} points" if total else "")})
    free, seg = [], []                         # the voiced curve outside the chart's notes: it costs (extra)
    extra = [0] * len(idx)
    for tt, mm, s in zip(t, m, sung):
        if s or np.isnan(mm):
            if len(seg) > 1:
                free.append(seg)
            seg = []
            continue
        k = _line_of_time(starts, tt)
        if 0 <= k < len(idx):
            extra[k] += 1
        seg.append([round(float(tt), 3), round(_octave(mm - ULTRASTAR_C4_MIDI, centre[k]), 2)])
    if len(seg) > 1:
        free.append(seg)
    score = float(ok.sum()) * (cs + cv) if total else None    # the mean of ok / sung and ok / voiced
    out = _finish(gt, idx, entries, [], KINDS["pitch"]["terms"], score,
                  {"counts": [["sung frames", total, None], ["voiced frames", nv, None], ["off pitch", int(off.sum()), "pitch"],
                              ["not voiced", int(unv.sum()), "unvoiced"], ["voiced off the chart", int(sum(extra)), "extra"]],
                   "free": free})
    for ln, x in zip(out["lines"], extra):
        ln["loss"]["extra"] = round(x * cv * 100, 4)
    for e in out["notes"]:
        e.pop("o", None)
    return out


def tm_data(gt: usdx.Song, kind: str, data, m, root: str = "") -> dict:
    """A text metric's judged pairs drawn: chart words, ours in their category's colour, loss per line."""
    from evaluation import textmetrics as tm
    idx, _ = _chart_lines(gt)
    centre = _centres(gt, idx)
    r = tm.run(m, gt, kind, data, root=root)
    p = r.pairs
    cats = sorted({c for c, cost in zip(p["category"], p["cost"]) if cost > 0})
    cols = tm_spec("", cats)["colours"]
    tok = r.tokens.set_index("id")

    def times(ids):
        a = [tok.at[i, "t0"] for i in ids if pd.notna(tok.at[i, "t0"])]
        b = [tok.at[i, "t1"] for i in ids if pd.notna(tok.at[i, "t1"])]
        return (min(a) if a else None, max(b) if b else None)

    def y_of(ids, k):
        ps = [gt.notes[n].pitch for i in ids for n in tok.at[i, "src"] if 0 <= n < len(gt.notes) and gt.notes[n].pitched]
        return int(round(float(np.median(ps)) if ps else centre[k]))
    extra_cols = [c for c in p.columns if c not in ("pair", "chart", "ours", "chart_text", "ours_text", "chart_t0", "ours_t0",
                                                    "line", "category", "cost", "weight")]
    entries, extras, text = [], [], [[] for _ in idx]
    for k, row in zip(tm.pair_lines(r), p.to_dict("records")):
        cat, cost, cids, oids = row["category"], float(row["cost"]), list(row["chart"]), list(row["ours"])
        lost = cost * float(row["weight"])
        col = cols.get(cat, "") if cost else ""
        ctext = " ".join(tok.at[i, "text"] for i in cids)
        otext = " ".join(tok.at[i, "text"] for i in oids)
        tip = (f"{cat}" + (f", {100 * lost:.2f} points" if cost else "") + (f'\nchart "{ctext}"' if cids else "")
               + (f'\nours "{otext}"' if oids else "")
               + "".join(f"\n{c}: {row[c]}" for c in extra_cols if row.get(c) is not None and row.get(c) == row.get(c)))
        loss = {cat: lost} if cost else {}
        if not cids:
            t0, t1 = times(oids)
            if t0 is None:
                t0 = (entries[-1]["c"][1] if entries else gt.notes[idx[k][0]].start) + 0.3 * sum(1 for x in extras if x["k"] == k)
            extras.append({"o": [_r(t0), _r(t1 if t1 is not None else t0 + 0.3), int(round(centre[k])), otext], "k": k,
                           "dom": col, "loss": loss, "tip": tip})
            text[k].append([cat, None, otext, col])
            continue
        c0, c1 = times(cids)
        cy = y_of(cids, k)
        e = {"c": [_r(c0), _r(c1), cy, ctext], "o": None, "k": k, "loss": loss, "tip": tip}
        if oids:
            o0, o1 = times(oids)
            o0, o1 = (o0, o1 if o1 is not None else o0 + 0.3) if o0 is not None else (c0, c1)
            e.update(o=[_r(o0), _r(o1), cy, otext], dom=col, cost={"start": 0, "end": 0, "pitch": 0, "text": 1 if cost else 0})
        entries.append(e)
        text[k].append([cat, ctext, otext or None, col])
    counts = [[c, int(n), c if c in cols else None] for c, n in sorted(p["category"].value_counts().items())]
    d = _finish(gt, idx, entries, extras, cats, r.score, {"counts": counts, "categories": cats})
    if kind == "lyrics":
        d["text"] = text
    return d


def text_headline(params: dict | None, artifact: str):
    """The text metric metrics/text makes the headline of this checkpoint, if any: (name, Metric, root)."""
    from evaluation import textmetrics as tm
    name = ((params or {}).get("headline") or {}).get(artifact)
    text = (params or {}).get("text") or {}
    if not name or not text.get("dir"):
        return None
    ws = tm.load(text["dir"])
    return (name, ws.metrics[name], ws.root) if name in ws.metrics else None


def song_data(artifact: str, gt: usdx.Song, data, params: dict | None = None, chart: str | None = None) -> dict:
    """The page's data for one song: what `data` (a stored view; for file.txt the chart text) loses."""
    from evaluation.metrics.registry import resolve
    kind = kind_of(artifact)
    th = text_headline(params, kind) if kind in ("words", "lyrics", "syllables") else None
    if th:
        d = tm_data(gt, kind, data, th[1], th[2])
        d["kind"] = kind
        return d
    if kind == "file.txt":
        from evaluation.review import _parse
        d = notes_data(gt, _parse(chart), (params or {}).get("note_score"))
    elif kind == "notes":
        d = notes_data(gt, notes_song(gt, data), (params or {}).get("note_score"))
    elif kind == "syllables":
        d = syllables_data(gt, data, resolve(params)["timing"]["tau"])
    elif kind == "words":
        d = words_data(gt, data)
    elif kind == "lyrics":
        d = words_data(gt, [], plain=data.get("plain", ""))
    elif kind == "pitch":
        d = pitch_data(gt, data)
    else:
        raise ValueError(f"no lines for {artifact}")
    d["kind"] = kind
    return d


# ----------------------------------------------------------------------------- the page

def _bar(loss: dict, scale: float, terms: list[str], col: dict, width: int = 560, height: int = 18) -> str:
    x, parts = 0.0, [f'<rect class="track" x="0" y="0" width="{width}" height="{height}" rx="3"/>']
    for t in terms:
        v = loss.get(t, 0.0)
        if v <= 0:
            continue
        wd = max(1.0, v / scale * width)
        parts.append(f'<rect class="seg" data-t="{t}" x="{x:.1f}" y="0" width="{max(0.5, wd - 2):.1f}" height="{height}" rx="2" '
                     f'style="fill:var(--t-{col.get(t, t)})"><title>{_esc(t)}: {v:.2f} points</title></rect>')
        x += wd
    return f'<svg class="head" width="{width}" height="{height}" role="img">{"".join(parts)}</svg>'


def section(title: str, kind: str, d: dict, before: dict | None = None, before_step: str = "", note: str = "",
            spec: dict | None = None) -> str:
    """A song: its headline value (and the change from the step before), loss by term, the map of its
    lines, the timeline (drawn by the page's script from the embedded data), the numbers as a table."""
    spec = spec or KINDS[kind]
    terms, col = spec["terms"], spec.get("colours", {})
    d = dict(d, title=title)
    if before is not None:
        for ln, lb in zip(d["lines"], before["lines"]):
            ln["before"] = round(sum(lb["loss"].values()), 4)
    tot = {t: sum(ln["loss"].get(t, 0.0) for ln in d["lines"]) for t in terms}
    loss_total = sum(tot.values())
    score = d.get("score")
    big = "–" if score is None else f"{score * 100:.1f}"
    change = ""
    if before is not None and before.get("score") is not None and score is not None:
        dv = (score - before["score"]) * 100
        cls = "up" if dv > 0.05 else "down" if dv < -0.05 else ""
        change = (f'<span class="chg {cls}" title="{_esc(spec["head"])} after {_esc(before_step)}: '
                  f'{before["score"] * 100:.1f}">{dv:+.1f} vs {_esc(before_step)}</span>')
    counts = "".join(f'<span>{f"<i style=background:var(--t-{col.get(t, t)})></i>" if t else ""}{v} {_esc(lab)}</span>'
                     for lab, v, t in d.get("counts", []))
    parts = "".join(f'<span class="part"><i style="background:var(--t-{col.get(t, t)})"></i>{_esc(t)} <b>{tot[t]:.1f}</b></span>'
                    for t in terms if tot[t] > 0)
    unscored = '<p class="sub">Text is not compared for this language (romanized charts).</p>' if score is None else ""
    lines_tab = "".join(f"<tr><td>{k + 1}</td><td class='w'>{_esc(ln['words'])}</td>"
                        + "".join(f"<td>{ln['loss'].get(t, 0):.2f}</td>" for t in terms)
                        + (f"<td>{ln.get('before', 0) - sum(ln['loss'].values()):+.2f}</td>" if before is not None else "")
                        + "</tr>" for k, ln in enumerate(d["lines"]))
    blob = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    body = ('<div class="tlwrap"><div class="gutter"></div><div class="tl" tabindex="0"></div></div>'
            '<p class="tlhint">wheel: zoom · drag: move in time · double click: zoom in · click a note: its errors</p>'
            if kind != "lyrics" else '<div class="lyr"></div>')
    return (f'<section class="song"><div class="songhead"><div class="score"><b>{big}</b><span>{_esc(spec["head"])}</span>{change}</div>'
            f'<div class="what"><h2>{_esc(title)}</h2><p class="sub counts"><span>{_esc(d.get("language") or "")}</span>'
            f'<span>{len(d["lines"])} lines</span>{counts}{f"<span>{_esc(note)}</span>" if note else ""}</p>{unscored}'
            f'<div class="loss"><span class="lt">loss {loss_total:.1f} points</span>{_bar(tot, loss_total or 1.0, terms, col)}</div>'
            f'<div class="parts">{parts}</div></div></div>'
            f'<div class="mini" title="Every line\'s loss; the frame is the part in view. Click or drag to move."></div><div class="worst"></div>'
            f'{body}<details><summary>table: loss by line (points)</summary><table class="tab"><tr><th>line</th><th>words</th>'
            + "".join(f"<th>{t}</th>" for t in terms) + ("<th>change</th>" if before is not None else "")
            + f'</tr>{lines_tab}</table></details>'
            f'<script type="application/json" class="song-data">{blob}</script></section>')


def page(kind: str, sections: list[str], title: str, subtitle: str, before_step: str = "", spec: dict | None = None) -> str:
    from evaluation.review import _asset
    spec = spec or KINDS[kind]
    col = spec.get("colours", {})
    chips = [list(c) for c in spec["chips"]]
    if before_step:
        chips.append(["change", f"Change from {before_step}", []])
    explain = dict(spec["explain"])
    if before_step:
        explain["change"] = (f"What this step changed: each line's loss now minus its loss after {before_step}. Green lines "
                             "gained, red lines lost; the worst-line buttons list the largest changes.")
    sw = lambda c: (f'<i class="sw" style="background:var(--t-{col.get(c[2][0], c[2][0])})"></i>' if len(c[2]) == 1 else
                    '<i class="sw chg"></i>' if c[0] == "change" else "")
    chip_html = "".join(f'<button class="chip" data-m="{c[0]}" aria-pressed="false">{sw(c)}{_esc(c[1])}</button>' for c in chips)
    zoom = ('' if kind == "lyrics" else
            '<span class="zoom"><button id="zout" title="Zoom out (−)">−</button>'
            '<input id="zoom" type="range" min="0" max="1000" aria-label="zoom"><button id="zin" title="Zoom in (+)">+</button>'
            '<span class="val" id="zval"></span><button id="zfit" title="The whole song in view">whole song</button></span>')
    box = '<rect x="1" y="1" width="22" height="8" rx="2" class="chart"/>'
    if kind == "pitch":
        legend = (f'<span><svg width="24" height="10">{box}</svg>chart note</span>'
                  '<span><svg width="24" height="10"><path d="M1 6 L23 4" class="pc ok"/></svg>curve, right</span>'
                  '<span><svg width="24" height="10"><path d="M1 6 L23 4" class="pc off"/></svg>off pitch</span>'
                  f'<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart unv"/></svg>not voiced</span>'
                  '<span><svg width="24" height="10"><path d="M1 6 L23 4" class="pc free"/></svg>outside the notes</span>')
    elif kind == "lyrics":
        legend = ('<span><b class="lw ok">word</b>right</span><span><b class="lw changed">word</b> <b class="lw hyp">ours</b>changed</span>'
                  + '<span><b class="lw missing">word</b>missing</span><span><b class="lw extra">ours</b>extra</span>') if not spec.get("tm") else \
            "".join(f'<span><b class="lw cat" style="--c:var(--t-{spec["colours"][t]})">word</b>{_esc(t)}</span>' for t in spec["terms"])
    else:
        tmk = spec.get("tm")
        doms = tuple(spec["colours"][t] for t in spec["terms"]) if tmk else \
            {"notes": ("start", "end", "pitch", "text"), "file.txt": ("start", "end", "pitch", "text"), "syllables": ("start",), "words": ("text",)}[kind]
        lab = {spec["colours"][t]: t for t in spec["terms"]} if tmk else {"text": "changed" if kind == "words" else "text off"}
        lone = ("chart word, none of ours", "ours, no chart word") if tmk else ("missing", "extra")
        legend = (f'<span><svg width="24" height="10">{box}</svg>chart</span>'
                  f'<span><svg width="24" height="10">{box}<rect x="4" y="2.8" width="18" height="4.4" rx="1.5" class="ours close"/></svg>ours, {"no cost" if tmk else "close"}</span>'
                  + "".join(f'<span><svg width="24" height="10">{box}<rect x="4" y="2.8" width="18" height="4.4" rx="1.5" style="fill:var(--t-{t})"/></svg>{_esc(lab.get(t, t + " off"))}</span>'
                            for t in doms)
                  + f'<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart missing"/></svg>{lone[0]}</span>'
                  f'<span><svg width="24" height="10"><rect x="1" y="2.8" width="22" height="4.4" rx="1.5" class="ours extra"/></svg>{lone[1]}</span>')
    js_spec = {"kind": kind, "terms": spec["terms"], "chips": {c[0]: c[2] for c in chips}, "colours": col,
               "labels": spec.get("labels", {}), "explain": explain, "tm": bool(spec.get("tm"))}
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{_esc(title)}</title><style>{_asset("review.css")}</style></head><body><div class="viz-root" data-metric="overview">'
            f'<h1>{_esc(title)}</h1><p class="sub">{_esc(subtitle)}</p>'
            f'<div class="bar-top"><div class="chips">{chip_html}{zoom}</div>'
            f'<p class="explain">{_esc(explain["overview"])}</p><div class="legend">{legend}</div></div>'
            f'{"".join(sections)}<div id="info">Click a note for its errors.</div></div>'
            f'<script type="application/json" id="spec">{json.dumps(js_spec)}</script><script>{_asset("review.js")}</script></body></html>')


# ----------------------------------------------------------------------------- from the store

def runs(plan: dict, overrides: list[str]) -> list[tuple[str, str, str]]:
    """(song, gt_sha, key) of the latest measured run of these overrides per song (as steps_report)."""
    from evaluation import steps_report
    return steps_report.latest_runs(plan, overrides)


def _previous(entries: list[dict], at: int) -> dict | None:
    """The step before entries[at] that wrote the same kind (the written chart follows the last notes step)."""
    art = entries[at]["artifact"]
    want = {"notes"} if art == "file.txt" else {art}
    for e in reversed(entries[:at]):
        if e["artifact"] in want or (art == "file.txt" and e["artifact"] == "file.txt"):
            return e
    return None


def checkpoints(plan: dict, song: str, key: str) -> list[dict]:
    """[{position, step, artifact}] a stored run's measured checkpoints, then its written chart (always stored)."""
    from evaluation.songs import songs as select
    from evaluation.store import read_views
    s = {x.name: x for x in select(plan, {"split": "train"})}.get(song)
    if s is None:
        return []
    views = read_views(plan["evaluation"]["results"], song, s.gt_sha(), key) or []
    out = [{"position": v["position"], "step": v["step"], "artifact": v["artifact"]} for v in views
           if v["artifact"] != "file.txt" and v.get("data") is not None]
    return out + [{"position": None, "step": "write", "artifact": "file.txt"}]


def build_run(plan: dict, song: str, key: str, position: int | None = None, step: str | None = None) -> str:
    """The lines page of one song's stored run (any experiment, `--steps` or not): its written chart, or with
    position/step a measured checkpoint of it (with the change from the step before)."""
    from evaluation import steps_report
    from evaluation.songs import songs as select
    from evaluation.store import read_views
    s = {x.name: x for x in select(plan, {"split": "train"})}.get(song)
    if s is None:
        raise ValueError(f"{song!r} is not a train song (holdout and test are for decisions)")
    root, sha = plan["evaluation"]["results"], s.gt_sha()
    charts = steps_report._table(root, "charts", ["song", "gt_sha", "key", "label", "config", "chart"])
    hit = charts[(charts.song == song) & (charts.gt_sha == sha) & (charts.key == key)] if len(charts) else charts
    if not len(hit):
        raise ValueError(f"no stored run {key} of {song} for its current chart")
    chart, label, config = hit.chart.iloc[-1], hit.label.iloc[-1], hit.config.iloc[-1]
    gt = usdx.read(s.txt)
    params = plan.get("metrics")
    views = read_views(root, song, sha, key) or []
    prev_name, before, spec = "", None, None
    if position is None or not step:
        art, title_step = "file.txt", "write"
        d = song_data("file.txt", gt, None, params, chart)
        last = next((v for v in reversed(views) if v["artifact"] == "notes"), None)
        if last is not None:
            prev_name, before = last["step"], song_data("notes", gt, last["data"], params)
    else:
        at = next((i for i, e in enumerate(views) if e["position"] == position and e["step"] == step), None)
        if at is None:
            raise ValueError(f"{step} was not measured in this run (measure it: us exp ... --steps)")
        e = views[at]
        art, title_step = e["artifact"], step
        d = song_data(art, gt, e["data"], params, chart)
        prev = _previous(views, at)
        if prev is not None:
            prev_name = prev["step"]
            before = song_data(prev["artifact"], gt, prev["data"], params, chart if prev["artifact"] == "file.txt" else None)
    kind = kind_of(art)
    d["language"] = gt.language
    th = text_headline(params, kind) if kind in ("words", "lyrics", "syllables") else None
    if th:
        spec = tm_spec(th[0], sorted(set(d.get("categories", []))), th[1].about)
    head = (spec or KINDS[kind])["head"]
    cfg = " ".join(json.loads(config or "[]")) or "config.yaml"
    sub = f"{song} · {label} ({cfg}) · run {key}"
    return page(kind, [section(song, kind, d, before, prev_name, spec=spec)],
                f"{art} after {title_step}: where {head} is lost", sub, prev_name, spec=spec)


def build(plan: dict, overrides: list[str], position: int, step: str) -> str:
    """The lines page of a step of a measured configuration (train songs only; holdout and test are for
    decisions)."""
    from evaluation import steps_report
    from evaluation.songs import songs as select
    from evaluation.store import read_views
    root = plan["evaluation"]["results"]
    measured = runs(plan, overrides)
    charts = steps_report._table(root, "charts", ["song", "gt_sha", "key", "chart"])
    train = {s.name: s for s in select(plan, {"split": "train"})} if measured else {}
    sections, kind, prev_name, art_name, skipped, spec = [], None, "", "", [], None
    for song, sha, key in measured:
        s = train.get(song)
        if s is None or s.gt_sha() != sha:
            skipped.append(song)
            continue
        views = read_views(root, song, sha, key)
        if not views:
            skipped.append(song)
            continue
        at = next((i for i, e in enumerate(views) if e["position"] == position and e["step"] == step), None)
        if at is None:
            skipped.append(song)
            continue
        e = views[at]
        art_name, kind = e["artifact"], kind_of(e["artifact"])
        th = text_headline(plan.get("metrics"), kind) if kind in ("words", "lyrics", "syllables") else None
        gt = usdx.read(s.txt)
        chart = None
        if kind == "file.txt" or (at > 0 and any(v["artifact"] == "file.txt" for v in views[:at])):
            hit = charts[(charts.song == song) & (charts.gt_sha == sha) & (charts.key == key)]
            chart = hit.chart.iloc[0] if len(hit) else None
        try:
            d = song_data(e["artifact"], gt, e["data"], plan.get("metrics"), chart)
            d["language"] = gt.language
            prev = _previous(views, at)
            before = None
            if prev is not None:
                prev_name = prev["step"]
                before = song_data(prev["artifact"], gt, prev["data"], plan.get("metrics"),
                                   chart if prev["artifact"] == "file.txt" else None)
            if th:                                    # categories of every song so far, one spec for the page
                cats = sorted(set((spec or {}).get("terms", [])) | set(d.get("categories", [])))
                spec = tm_spec(th[0], cats, th[1].about)
            sections.append((song, d, before))
        except Exception as ex:  # noqa: BLE001  (one song never stops the page)
            skipped.append(f"{song} ({ex})")
    sections = [section(sg, kind, d, before, prev_name, spec=spec) for sg, d, before in sections]
    if kind is None:
        return ("<!DOCTYPE html><meta charset='utf-8'><body style='font:14px system-ui;padding:24px'>"
                f"<p>No stored lines for {_esc(step)} in this configuration yet. Measure it (the views are stored while "
                "measuring; runs measured before this version need measuring again).</p></body>")
    cfg = " ".join(overrides) if overrides else "config.yaml"
    sub = f"{len(sections)} train songs · {cfg}" + (f" · left out: {', '.join(skipped)}" if skipped else "")
    head = (spec or KINDS[kind])["head"]
    return page(kind, sections, f"{art_name} after {step}: where {head} is lost", sub, prev_name, spec=spec)
