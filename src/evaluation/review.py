"""Chart review: where a song's note score is lost, line by line.

    us review                         3 train songs in different languages (seeded), current configuration
    us review --songs "A - B,C - D"   these train songs
    us review --set step.param=value  another configuration (overrides, as in experiments)

Writes results/review/<time>.html, one self-contained page (works offline; dark mode follows the
system). Charts come from the results store; missing ones are computed like any experiment job, except
while another run is active: then only songs with a stored chart are reviewed (nothing is computed).

The note score's loss splits exactly into terms: 1 - note_score = sum over pairs of
2 x (weighted aspect costs) / (chart notes + our notes) + (missing + extra notes) / (chart notes + our
notes). The page shows these terms in points (x100) per song and per lyric line, with the notes:
chart notes outlined, ours filled (drawn in the chart's octave: octaves are free), each pair joined
at its starts; hover a note for its errors.
"""

from __future__ import annotations

import datetime
import html
import json
import os
import random

import numpy as np

from evaluation import metrics, usdx

TERMS = ["start", "end", "pitch", "text", "missing", "extra"]
LABEL = {"start": "start", "end": "end", "pitch": "pitch", "text": "text",
         "missing": "missing (a chart note, none of ours)", "extra": "extra (a note of ours, none in the chart)"}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# ----------------------------------------------------------------------------- the terms

def terms(gt: usdx.Song, pred: usdx.Song, params: dict | None = None) -> dict:
    """Per chart note and per extra note of ours: its loss terms (fractions of the note score) and
    errors; lines as lists of chart-note indices with the extra notes that fall in them."""
    g, p = gt.notes, pred.notes
    pr = metrics.note_pairing(gt, pred, **(params or {}))
    if pr is None:
        raise ValueError("no notes to compare")
    n, m, w = pr["n"], pr["m"], pr["weights"]
    total_w, denom, wg, wp = sum(w.values()), pr["total_w"], pr["wg"], pr["wp"]
    partner = {int(r): int(c) for r, c in zip(pr["rows"], pr["cols"])}
    taken = set(partner.values())
    notes = []
    for i, gn in enumerate(g):
        j = partner.get(i)
        loss = dict.fromkeys(TERMS, 0.0)
        info = {"i": i, "j": j, "note": gn, "loss": loss}
        if j is None:
            loss["missing"] = float(wg[i]) / denom
        else:
            for a in w:
                loss[a] = float(wg[i] + wp[j]) * w[a] * float(pr["cost"][a][i, j]) / total_w / denom
            info.update(ours=p[j], cost={a: float(pr["cost"][a][i, j]) for a in w},
                        ds=float(pr["ds"][i, j]), de=float(pr["de"][i, j]),
                        dp=float(pr["dp"][i, j]) if pr["both"][i, j] else None,
                        text_cost=float(pr["text_cost"][i, j]) if pr["use_text"] else None,
                        sim=float(pr["sim"][i, j]))
        notes.append(info)
    extras = [{"j": j, "note": p[j], "loss": {**dict.fromkeys(TERMS, 0.0), "extra": float(wp[j]) / denom}}
              for j in range(m) if j not in taken]
    lines = _lines(g)
    starts = [g[ix[0]].start for ix in lines]
    by_line: list[list[dict]] = [[] for _ in lines]
    for e in extras:                                      # an extra note belongs to the line it starts in
        k = max(0, int(np.searchsorted(starts, e["note"].start, side="right")) - 1)
        by_line[k].append(e)
    totals = {t: sum(x["loss"][t] for x in notes + extras) for t in TERMS}
    return {"notes": notes, "extras": extras, "lines": lines, "line_extras": by_line, "totals": totals,
            "score": 1.0 - sum(totals.values()), "use_text": pr["use_text"],
            "pairs": len(partner), "missing": n - len(partner), "extra": len(extras)}


def _lines(notes: list) -> list[list[int]]:
    out: list[list[int]] = []
    for i, nt in enumerate(notes):
        if nt.line_start or not out:
            out.append([])
        out[-1].append(i)
    return out


def _octave_shift(pitch: int, target: float) -> int:
    """pitch moved by whole octaves as close as possible to target."""
    return int(pitch + 12 * round((target - pitch) / 12))


# ----------------------------------------------------------------------------- drawing

METRICS = ["overview", "start", "end", "pitch", "text", "missing"]
CHIP = {"overview": "All terms", "start": "Start", "end": "End", "pitch": "Pitch", "text": "Text",
        "missing": "Missing & extra"}
EXPLAIN = {
    "overview": "Every chart note is paired with at most one of our notes (their starts within 1 s; the pairing "
                "maximises the total similarity). A pair loses up to four equal parts: start, end, pitch and text. "
                "A note without a partner loses everything. Loss = 100 − note score, and the terms below add up to "
                "it exactly. Chart notes are outlined boxes; our note is the bar inside, in the colour of its largest "
                "error (start, end, pitch, text), dark when it is close to the chart.",
    "start": "How far our note starts from the chart's: cost = |difference| ÷ 1 s, capped at 1 (100 ms late = 0.1). "
             "It is one of four equal parts of a pair. The coloured line joins the two starts, and the stronger "
             "the colour of our note, the larger its start cost.",
    "end": "The same for the end of the note: cost = |difference| ÷ 1 s, capped at 1. Notes that are too long or too "
           "short show here. The coloured line joins the two ends.",
    "pitch": "Distance in semitones, folded into one octave (an octave off counts as 0), cost = distance ÷ 6, capped "
             "at 1. Our notes are drawn in the chart's octave. Freestyle (unpitched) notes must meet freestyle: "
             "pitched against unpitched costs the full pitch part. The coloured line joins the two pitches.",
    "text": "How alike the syllables are: cost = 1 − similarity (edit distance on the lowercased syllable). The chart's "
            "syllable is written above its note, ours below; held syllables (~) and other splits count as "
            "different text. Skipped for languages whose charts are romanized.",
    "missing": "Notes without a partner cost 1 each: a chart note we didn't sing (outlined in pink) or a note of "
               "ours the chart doesn't have (violet). Paired notes are faded.",
}
DOMINANT = 0.15        # a pair whose largest cost is below this is drawn as close to the chart (no colour)
TERM_OF = {"start": ["start"], "end": ["end"], "pitch": ["pitch"], "text": ["text"], "missing": ["missing", "extra"],
           "overview": TERMS}

ASSETS = os.path.join(os.path.dirname(__file__), "review_page")   # the page's style and script, inlined


def _asset(name: str) -> str:
    with open(os.path.join(ASSETS, name), encoding="utf-8") as f:
        return f.read()


def _pname(p: int) -> str:
    """UltraStar pitch (0 = C4) as a note name."""
    m = p + 60
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _bar(loss: dict, scale: float, terms_: list[str], cls: str = "", width: int = 220, height: int = 14,
         label: bool = True) -> str:
    """A horizontal stacked bar of loss terms (points) on a faint track (the scale), 2px surface gaps
    between segments, the total after it."""
    room = width - (44 if label else 0)
    x, parts = 0.0, [f'<rect class="track" x="0" y="0" width="{room:.1f}" height="{height}" rx="3"/>']
    for t in terms_:
        v = loss.get(t, 0.0)
        if v <= 0:
            continue
        wd = max(1.0, v / scale * room)
        parts.append(f'<rect class="seg seg-{t}" x="{x:.1f}" y="0" width="{max(0.5, wd - 2):.1f}" height="{height}" rx="2" '
                     f'style="fill:var(--t-{t})"><title>{_esc(LABEL[t])}: {v * 100:.2f} points</title></rect>')
        x += wd
    total = sum(loss.get(t, 0.0) for t in terms_) * 100
    return (f'<svg class="{cls}" width="{width}" height="{height}" role="img" aria-label="loss {total:.1f} points">'
            f'{"".join(parts)}{f"<text x={room + 5:.1f} y={height - 2}>{total:.1f}</text>" if label else ""}</svg>')


def _tip(x: dict, shift: int) -> str:
    gn = x["note"]
    head = f'chart "{gn.text.strip()}" {_pname(gn.pitch) if gn.pitched else "freestyle"} {gn.start:.2f}–{gn.end:.2f} s'
    if "ours" not in x:
        return f"{head}\nno note of ours paired: missing, {x['loss']['missing'] * 100:.2f} points"
    o = x["ours"]
    return "\n".join([
        head,
        f'ours "{o.text.strip()}" {_pname(o.pitch) if o.pitched else "freestyle"} {o.start:.2f}–{o.end:.2f} s'
        + (f" (drawn {shift:+d} semitones)" if shift else ""),
        f"start {x['ds'] * 1000:+.0f} ms · end {x['de'] * 1000:+.0f} ms"
        + (f" · pitch {x['dp']:.0f} semitones" if x["dp"] is not None else "")
        + (f" · text {1 - x['text_cost']:.0%} alike" if x.get("text_cost") is not None else ""),
        f"pair similarity {x['sim']:.2f} · loss " + ", ".join(f"{t} {x['loss'][t] * 100:.2f}" for t in TERMS
                                                             if x["loss"][t] > 0) + " points"])


def song_data(tr: dict, title: str) -> dict:
    """What the page draws for a song: its lines (span, words, loss by term in points), every chart note
    with its partner (or none) and its pair costs, the extra notes, the pitch range. Pitches as drawn:
    the chart's own; ours in the octave of the chart note they are paired with (an octave is free);
    unpitched and extra notes near their line's median pitch."""
    lines, notes, extras, ys = [], [], [], []
    for k, idx in enumerate(tr["lines"]):
        chart = [tr["notes"][i] for i in idx]
        centre = float(np.median([c["note"].pitch for c in chart if c["note"].pitched] or [0]))
        here = chart + tr["line_extras"][k]
        loss = {t: round(sum(x["loss"][t] for x in here) * 100, 4) for t in TERMS}
        t0 = min(x["note"].start for x in here)
        t1 = max(max(x["note"].end for x in here), max((c["ours"].end for c in chart if "ours" in c), default=0.0))
        t0 = min(t0, min((c["ours"].start for c in chart if "ours" in c), default=t0))
        lines.append({"t0": round(t0, 3), "t1": round(t1, 3), "words": "".join(c["note"].text for c in chart).strip(), "loss": loss})
        for c in chart:
            gn = c["note"]
            cy = gn.pitch if gn.pitched else int(round(centre))
            entry = {"c": [round(gn.start, 3), round(gn.end, 3), cy, gn.text.strip()], "o": None, "k": k}
            if "ours" in c:
                o, cost = c["ours"], c["cost"]
                oy = _octave_shift(o.pitch, gn.pitch if gn.pitched else centre) if o.pitched else cy
                dom = max(("start", "end", "pitch", "text"), key=lambda t: cost.get(t, 0) or 0)
                entry.update(o=[round(o.start, 3), round(o.end, 3), oy, o.text.strip()],
                             cost={t: round(cost.get(t, 0) or 0, 3) for t in ("start", "end", "pitch", "text")},
                             dom=dom if (cost.get(dom) or 0) >= DOMINANT else "",
                             tip=_tip(c, (oy - o.pitch) if o.pitched else 0))
                ys.append(oy)
            else:
                entry["tip"] = _tip(c, 0)
            ys.append(cy)
            notes.append(entry)
        for e in tr["line_extras"][k]:
            o = e["note"]
            y = _octave_shift(o.pitch, centre) if o.pitched else int(round(centre))
            ys.append(y)
            extras.append({"o": [round(o.start, 3), round(o.end, 3), y, o.text.strip()], "k": k,
                           "tip": f"ours {o.text.strip()!r} {o.start:.2f}–{o.end:.2f} s: no chart note paired: extra, "
                                  f"{e['loss']['extra'] * 100:.2f} points"})
    return {"title": title, "lines": lines, "notes": notes, "extras": extras,
            "lo": min(ys) - 1, "hi": max(ys) + 1, "dur": round(max(ln["t1"] for ln in lines) + 0.5, 3)}


def song_section(title: str, gt: usdx.Song, pred: usdx.Song, note: str = "", params: dict | None = None) -> str:
    """A song: its note score and loss by term, a map of its lines' loss, one zoomable timeline (drawn
    by the page's script from the embedded data), the numbers as tables."""
    tr = terms(gt, pred, params)
    data = song_data(tr, title)
    tot = tr["totals"]
    table = "".join(f"<tr><td>{_esc(LABEL[t])}</td><td>{tot[t] * 100:.2f}</td></tr>" for t in TERMS if tr["use_text"] or t != "text")
    lines_tab = "".join(f"<tr><td>{k + 1}</td><td class='w'>{_esc(ln['words'])}</td>" + "".join(f"<td>{ln['loss'][t]:.2f}</td>" for t in TERMS)
                        + "</tr>" for k, ln in enumerate(data["lines"]))
    loss_total = sum(tot.values())
    head_bars = _bar(tot, loss_total or 1.0, TERMS, "head", width=560, height=18, label=False)   # the chosen term stays lit
    parts = "".join(f'<span class="part"><i style="background:var(--t-{t})"></i>{_esc(t)} <b>{tot[t] * 100:.1f}</b></span>'
                    for t in TERMS if tot[t] > 0)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (f'<section class="song"><div class="songhead"><div class="score"><b>{tr["score"] * 100:.1f}</b><span>note score</span></div>'
            f'<div class="what"><h2>{_esc(title)}</h2><p class="sub counts"><span>{_esc(gt.language or "language ?")}</span>'
            f'<span>{len(data["lines"])} lines</span><span>{tr["pairs"]} pairs</span>'
            f'<span><i style="background:var(--t-missing)"></i>{tr["missing"]} missing</span>'
            f'<span><i style="background:var(--t-extra)"></i>{tr["extra"]} extra</span>{f"<span>{_esc(note)}</span>" if note else ""}</p>'
            f'<div class="loss"><span class="lt">loss {loss_total * 100:.1f} points</span>{head_bars}</div><div class="parts">{parts}</div></div></div>'
            f'<div class="mini" title="Every line\'s loss; the frame is the part in view. Click or drag to move."></div><div class="worst"></div>'
            f'<div class="tlwrap"><div class="gutter"></div><div class="tl" tabindex="0"></div></div>'
            f'<p class="tlhint">wheel: zoom · drag: move in time · double click: zoom in · click a note: its errors</p>'
            f'<details><summary>tables: loss by term and by line (points)</summary><table class="tab"><tr><th>term</th><th>points</th></tr>{table}</table>'
            f'<table class="tab"><tr><th>line</th><th>words</th>' + "".join(f"<th>{t}</th>" for t in TERMS) + f'</tr>{lines_tab}</table></details>'
            f'<script type="application/json" class="song-data">{blob}</script></section>')


def page(sections: list[str], subtitle: str) -> str:
    sw = {"overview": "", "missing": '<i class="sw" style="background:var(--t-missing)"></i>'}
    chips = "".join(f'<button class="chip" data-m="{m}" aria-pressed="false">'
                    f'{sw.get(m, f"<i class=sw style=background:var(--t-{m})></i>")}{CHIP[m]}</button>' for m in METRICS)
    zoom = ('<span class="zoom"><button id="zout" title="Zoom out (−)">−</button>'
            '<input id="zoom" type="range" min="0" max="1000" aria-label="zoom"><button id="zin" title="Zoom in (+)">+</button>'
            '<span class="val" id="zval"></span><button id="zfit" title="The whole song in view">whole song</button></span>')
    box = '<rect x="1" y="1" width="22" height="8" rx="2" class="chart"/>'
    legend = (f'<span><svg width="24" height="10">{box}</svg>chart note</span>'
              f'<span><svg width="24" height="10">{box}<rect x="4" y="2.8" width="18" height="4.4" rx="1.5" class="ours close"/></svg>ours, close</span>'
              + "".join(f'<span><svg width="24" height="10">{box}<rect x="4" y="2.8" width="18" height="4.4" rx="1.5" style="fill:var(--t-{t})"/></svg>{t} off</span>'
                        for t in ("start", "end", "pitch", "text"))
              + '<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart missing"/></svg>missing</span>'
              '<span><svg width="24" height="10"><rect x="1" y="2.8" width="22" height="4.4" rx="1.5" class="ours extra"/></svg>extra</span>'
              '')
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>Chart review</title><style>{_asset("review.css")}</style></head><body><div class="viz-root" data-metric="overview">'
            f'<h1>Chart review: where the note score is lost</h1><p class="sub">{_esc(subtitle)}</p>'
            f'<div class="bar-top"><div class="chips">{chips}{zoom}</div>'
            f'<p class="explain">{_esc(EXPLAIN["overview"])}</p><div class="legend">{legend}</div></div>'
            f'{"".join(sections)}<div id="info">Click a note for its errors.</div></div>'
            f'<script type="application/json" id="explain">{json.dumps(EXPLAIN)}</script><script>{_asset("review.js")}</script></body></html>')


# ----------------------------------------------------------------------------- the command

def pick(songs: list, n: int, seed: int) -> list:
    """n songs in different languages: English, German, then the most common others (seeded)."""
    by_lang: dict[str, list] = {}
    for s in songs:
        by_lang.setdefault((usdx.read(s.txt).language or "?").strip().lower(), []).append(s)
    order = [x for x in ("english", "german") if x in by_lang]
    order += sorted((x for x in by_lang if x not in order), key=lambda x: -len(by_lang[x]))
    rng = random.Random(seed)
    return [rng.choice(sorted(by_lang[x], key=lambda s: s.name)) for x in order[:n]]


def run(plan: dict, device: str, names: list[str] | None = None, n: int = 3, overrides: list[str] | None = None) -> str:
    from evaluation import jobs
    from evaluation.engine import Engine, Job
    from evaluation.songs import songs as select
    from pipeline.log import console
    train = select(plan, {"split": "train"})
    eng = Engine(plan, device)
    overrides = list(overrides or [])
    busy = jobs.active(plan["evaluation"]["results"])

    def stored(s):
        return eng.store.chart(s.name, s.gt_sha(), eng.key(eng.pipeline(s, overrides)))
    if names:
        known = {s.name: s for s in train}
        unknown = [x for x in names if x not in known]
        if unknown:
            raise SystemExit(f"not train songs: {unknown} (review reads train only; holdout and test are for decisions)")
        chosen = [known[x] for x in names]
    else:
        pool = [s for s in train if stored(s)] if busy else train
        chosen = pick(pool, n, int(plan["songs"]["seed"]))
    charts: dict[str, str] = {}
    if busy:                                   # another run owns the GPU and the store: read only
        console(f"a run is active (pid {busy['pid']}): stored charts only")
        for s in chosen:
            c = stored(s)
            if c is None:
                console(f"{s.name}: no stored chart for this configuration, left out")
            else:
                charts[s.name] = c
    else:
        for r in eng.evaluate([Job(s, "review", overrides) for s in chosen]):
            if r.status == "failed":
                console(f"{r.job.song.name}: failed, left out")
            else:
                charts[r.job.song.name] = eng.store.chart(r.job.song.name, r.job.song.gt_sha(), r.key)
    ns = plan["metrics"]["note_score"]
    sections = [song_section(s.name, eng.gt(s), _parse(charts[s.name]), params=ns) for s in chosen if s.name in charts]
    cfg = "current configuration" + (f" with {' '.join(overrides)}" if overrides else "")
    out_dir = os.path.join(plan["evaluation"]["results"], "review")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page(sections, f"{len(sections)} train songs · {cfg} · {datetime.date.today()}"))
    console(f"written: {path}")
    return path


def _parse(chart: str) -> usdx.Song:
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(chart)
    try:
        return usdx.read(f.name)
    finally:
        os.unlink(f.name)
