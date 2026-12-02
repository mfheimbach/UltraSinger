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
                "it exactly. Grey bars are the chart; our notes inside them take the colour of their largest error "
                "(start, end, pitch, text), dark ones are close to the chart.",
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

CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --surface-2:#f4f4f4; --grid:#e6e6e6;
  --text-primary:#191919; --text-secondary:#666666; --chart:#d3d8de; --ours:#2f3338;
  --t-start:#257de0; --t-end:#f47230; --t-pitch:#00b894; --t-text:#f2a600; --t-missing:#ee7fac; --t-extra:#6a4ce2; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
  --surface-1:#191919; --surface-2:#232323; --grid:#333333; --text-primary:#efefef; --text-secondary:#9c9c9c;
  --chart:#3d434a; --ours:#e6e6e6;
  --t-start:#338ced; --t-end:#e76624; --t-pitch:#00a888; --t-text:#d28e05; --t-missing:#e24d8b; --t-extra:#9887ef; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark;
  --surface-1:#191919; --surface-2:#232323; --grid:#333333; --text-primary:#efefef; --text-secondary:#9c9c9c;
  --chart:#3d434a; --ours:#e6e6e6;
  --t-start:#338ced; --t-end:#e76624; --t-pitch:#00a888; --t-text:#d28e05; --t-missing:#e24d8b; --t-extra:#9887ef; }
body { margin:0; }
.viz-root { background:var(--surface-1); color:var(--text-primary); font:13px/1.45 system-ui, sans-serif; padding:0 16px 80px; }
h1 { font-size:18px; margin:16px 0 4px; } h2 { font-size:16px; margin:0 0 2px; }
.sub { color:var(--text-secondary); margin:0 0 8px; }
.bar-top { position:sticky; top:0; z-index:2; background:var(--surface-1); padding:8px 0 6px; border-bottom:1px solid var(--grid); }
.chips { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.chip { border:1px solid var(--grid); background:var(--surface-2); color:var(--text-primary); border-radius:14px;
  padding:4px 11px; font:inherit; cursor:pointer; display:inline-flex; align-items:center; gap:6px; }
.chip[aria-pressed="true"] { border-color:var(--text-primary); background:var(--text-primary); color:var(--surface-1); font-weight:600; }
.chip .sw { width:10px; height:10px; border-radius:3px; }
.sort { margin-left:auto; color:var(--text-secondary); }
.explain { margin:8px 0 0; max-width:900px; color:var(--text-primary); }
.legend { display:flex; flex-wrap:wrap; gap:4px 14px; margin:6px 0 0; color:var(--text-secondary); font-size:12px; }
.legend span { display:inline-flex; align-items:center; gap:6px; }
/* a song: its score, its loss by term, its lines */
section.song { margin:26px 0 0; }
.songhead { display:flex; gap:20px; align-items:flex-start; padding:14px 0 12px; border-top:2px solid var(--text-primary); }
.score { display:flex; flex-direction:column; align-items:center; min-width:86px; }
.score b { font-size:30px; line-height:1.1; font-variant-numeric:tabular-nums; letter-spacing:-.02em; }
.score span { color:var(--text-secondary); font-size:12px; }
.loss { display:flex; align-items:center; gap:10px; margin-top:6px; }
.loss .lt { color:var(--text-secondary); font-variant-numeric:tabular-nums; min-width:112px; }
.parts { display:flex; flex-wrap:wrap; gap:4px 16px; margin:6px 0 0 122px; font-size:12px; color:var(--text-secondary); }
.parts i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:-1px; }
.parts b { color:var(--text-primary); font-variant-numeric:tabular-nums; }
.track { fill:var(--surface-2); }
.viz-root:not([data-metric="overview"]) svg.head .seg { opacity:.22; }
.viz-root[data-metric="start"] svg.head .seg-start, .viz-root[data-metric="end"] svg.head .seg-end,
.viz-root[data-metric="pitch"] svg.head .seg-pitch, .viz-root[data-metric="text"] svg.head .seg-text,
.viz-root[data-metric="missing"] svg.head .seg-missing, .viz-root[data-metric="missing"] svg.head .seg-extra { opacity:1; }
.viz-root:not([data-metric="overview"]) table.lines tr { box-shadow:none; }
table.lines { border-collapse:collapse; width:100%; }
table.lines td { vertical-align:middle; padding:6px 8px; border-top:1px solid var(--grid); }
table.lines tr { box-shadow:inset 3px 0 0 var(--lt, transparent); }
td.lyr { width:20%; } td.lyr .words { display:block; font-size:14px; font-weight:500; }
td.lyr .pts { color:var(--text-secondary); font-variant-numeric:tabular-nums; font-size:12px; }
td.lyr .pts b { color:var(--text-primary); font-weight:650; }
td.roll { width:58%; } td.bar { width:22%; }
svg text { fill:var(--text-secondary); font:11px system-ui, sans-serif; }
svg text.syl { fill:var(--text-primary); }
.chart { fill:var(--chart); }
.chart.missing { stroke:var(--t-missing); stroke-width:2; stroke-dasharray:4 2; }
.ours { fill:var(--ours); }
.viz-root[data-metric="overview"] .ours.dom-start { fill:var(--t-start); }
.viz-root[data-metric="overview"] .ours.dom-end { fill:var(--t-end); }
.viz-root[data-metric="overview"] .ours.dom-pitch { fill:var(--t-pitch); }
.viz-root[data-metric="overview"] .ours.dom-text { fill:var(--t-text); }
.chart.missing { fill:color-mix(in srgb, var(--t-missing) 14%, transparent); }
.ours.extra { fill:var(--t-extra); }
.hl { fill:none; }
.link { stroke:var(--text-secondary); stroke-width:1; opacity:.6; }
.m { display:none; }
.gridl { stroke:var(--grid); stroke-width:1; }
g.n { cursor:pointer; }
g.n:hover .chart, g.n:hover .ours { stroke:var(--text-primary); stroke-width:1.5; }
g.n.sel .chart, g.n.sel .ours { stroke:var(--text-primary); stroke-width:2; }
.lb { display:none; } .viz-root[data-metric="overview"] .lb-overview,
.viz-root[data-metric="start"] .lb-start, .viz-root[data-metric="end"] .lb-end, .viz-root[data-metric="pitch"] .lb-pitch,
.viz-root[data-metric="text"] .lb-text, .viz-root[data-metric="missing"] .lb-missing { display:inline; }
.viz-root:not([data-metric="overview"]) .link { display:none; }
.viz-root:not([data-metric="overview"]) .ours:not(.extra) { opacity:.35; }
.viz-root[data-metric="start"] .hl { fill:var(--t-start); fill-opacity:var(--cs); }
.viz-root[data-metric="end"] .hl { fill:var(--t-end); fill-opacity:var(--ce); }
.viz-root[data-metric="pitch"] .hl { fill:var(--t-pitch); fill-opacity:var(--cp); }
.viz-root[data-metric="text"] .hl { fill:var(--t-text); fill-opacity:var(--ct); }
.viz-root[data-metric="start"] .m-start, .viz-root[data-metric="end"] .m-end, .viz-root[data-metric="pitch"] .m-pitch,
.viz-root[data-metric="text"] .m-text { display:inline; }
.m-start { stroke:var(--t-start); stroke-width:2.5; } .m-end { stroke:var(--t-end); stroke-width:2.5; }
.m-pitch { stroke:var(--t-pitch); stroke-width:2.5; }
.viz-root[data-metric="missing"] g.pair { opacity:.25; }
.viz-root:not([data-metric="overview"]):not([data-metric="missing"]) .chart.missing,
.viz-root:not([data-metric="overview"]):not([data-metric="missing"]) .ours.extra { opacity:.25; }
.legend svg * { opacity:1 !important; }
#info { position:fixed; left:0; right:0; bottom:0; background:var(--surface-2); border-top:1px solid var(--grid);
  padding:8px 16px; white-space:pre-line; font-size:12px; min-height:2.6em; z-index:3; }
details { margin-top:6px; } summary { cursor:pointer; color:var(--text-secondary); }
table.tab { border-collapse:collapse; font-variant-numeric:tabular-nums; margin-top:4px; }
table.tab td, table.tab th { padding:2px 8px; text-align:right; border-bottom:1px solid var(--grid); }
table.tab td:first-child, table.tab th:first-child { text-align:left; }
"""

JS = """
const root = document.querySelector('.viz-root'), info = document.getElementById('info');
const explain = JSON.parse(document.getElementById('explain').textContent);
function setMetric(m) {
  root.dataset.metric = m;
  document.querySelectorAll('.chip[data-m]').forEach(c => c.setAttribute('aria-pressed', c.dataset.m === m));
  document.querySelector('.explain').textContent = explain[m];
  sortLines();
}
function sortLines() {
  const worst = document.getElementById('worst').checked, m = root.dataset.metric;
  document.querySelectorAll('table.lines tbody').forEach(tb => {
    const rows = [...tb.rows];
    rows.sort((a, b) => worst ? (+b.dataset['l' + m] - +a.dataset['l' + m]) : (+a.dataset.k - +b.dataset.k));
    rows.forEach(r => tb.appendChild(r));
  });
}
document.querySelectorAll('.chip[data-m]').forEach(c => c.addEventListener('click', () => setMetric(c.dataset.m)));
document.getElementById('worst').addEventListener('change', sortLines);
document.addEventListener('click', e => {
  const g = e.target.closest('g.n');
  document.querySelectorAll('g.n.sel').forEach(x => x.classList.remove('sel'));
  if (g) { g.classList.add('sel'); info.textContent = g.dataset.tip; }
});
setMetric('overview');
"""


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


def _roll(tr: dict, k: int, px_per_s: float, width: int) -> str:
    """One lyric line: chart notes as grey bars, ours as darker bars inside them; per metric, the marks
    that show its error (joined starts, ends or pitches; syllables)."""
    idx = tr["lines"][k]
    chart = [tr["notes"][i] for i in idx]
    extras = tr["line_extras"][k]
    times = [c["note"].start for c in chart] + [c["note"].end for c in chart]
    times += [c["ours"].start for c in chart if "ours" in c] + [c["ours"].end for c in chart if "ours" in c]
    times += [e["note"].start for e in extras] + [e["note"].end for e in extras]
    t0 = min(times) - 0.15
    centre = float(np.median([c["note"].pitch for c in chart if c["note"].pitched] or [0]))

    def drawn(note, target=None):
        if not note.pitched:
            return int(round(centre))
        return _octave_shift(note.pitch, target if target is not None else centre)
    ys = [drawn(c["note"]) for c in chart]
    ys += [drawn(c["ours"], c["note"].pitch if c["note"].pitched else centre) for c in chart if "ours" in c]
    ys += [drawn(e["note"]) for e in extras]
    lo, hi = min(ys) - 1, max(ys) + 1
    row = max(7.0, min(13.0, 150.0 / (hi - lo + 1)))
    top = 14                                                   # room for chart syllables (text view)
    height = int(top + (hi - lo + 1) * row) + 24

    def X(t):
        return (t - t0) * px_per_s

    def Y(p):
        return top + (hi - p) * row
    out = []
    for q in range(lo, hi + 1):
        if (q + 60) % 12 == 0:
            out.append(f'<line class="gridl" x1="0" x2="{width}" y1="{Y(q) + row:.1f}" y2="{Y(q) + row:.1f}"/>'
                       f'<text x="{width - 2}" y="{Y(q) + row - 2:.1f}" text-anchor="end">{_pname(q)}</text>')
    for c in chart:
        gn, yr = c["note"], drawn(c["note"])
        x0, x1 = X(gn.start), max(X(gn.start) + 2, X(gn.end))
        if "ours" not in c:
            out.append(f'<g class="n" data-tip="{_esc(_tip(c, 0))}"><rect class="chart missing" x="{x0:.1f}" '
                       f'y="{Y(yr) + 0.5:.1f}" width="{x1 - x0:.1f}" height="{row - 1:.1f}" rx="2"/></g>')
            out.append(f'<text class="m m-text syl" x="{x0:.1f}" y="{Y(yr) - 2:.1f}">{_esc(gn.text.strip())}</text>')
            continue
        o = c["ours"]
        yo = drawn(o, gn.pitch if gn.pitched else centre)
        shift = yo - o.pitch if o.pitched else 0
        ox0, ox1 = X(o.start), max(X(o.start) + 2, X(o.end))
        cost = c["cost"]
        style = (f'--cs:{cost.get("start", 0):.3f};--ce:{cost.get("end", 0):.3f};'
                 f'--cp:{cost.get("pitch", 0):.3f};--ct:{cost.get("text", 0):.3f}')
        ym_r, ym_o = Y(yr) + row / 2, Y(yo) + row / 2
        inner = row * 0.56
        dom = max(("start", "end", "pitch", "text"), key=lambda t: cost.get(t, 0) or 0)
        tone = f"dom dom-{dom}" if (cost.get(dom) or 0) >= DOMINANT else "close"   # its largest error, or close to the chart
        out.append(
            f'<g class="n pair" style="{style}" data-tip="{_esc(_tip(c, shift))}">'
            f'<rect class="chart" x="{x0:.1f}" y="{Y(yr) + 0.5:.1f}" width="{x1 - x0:.1f}" height="{row - 1:.1f}" rx="2"/>'
            f'<line class="link" x1="{x0:.1f}" y1="{ym_r:.1f}" x2="{ox0:.1f}" y2="{ym_o:.1f}"/>'
            f'<rect class="ours {tone}" x="{ox0:.1f}" y="{ym_o - inner / 2:.1f}" width="{ox1 - ox0:.1f}" height="{inner:.1f}" rx="1.5"/>'
            f'<rect class="hl" x="{ox0:.1f}" y="{Y(yo) + 0.5:.1f}" width="{ox1 - ox0:.1f}" height="{row - 1:.1f}" rx="2"/>'
            f'<line class="m m-start" x1="{x0:.1f}" y1="{ym_o:.1f}" x2="{ox0:.1f}" y2="{ym_o:.1f}"/>'
            f'<line class="m m-end" x1="{x1:.1f}" y1="{ym_o:.1f}" x2="{ox1:.1f}" y2="{ym_o:.1f}"/>'
            f'<line class="m m-pitch" x1="{(ox0 + ox1) / 2:.1f}" y1="{ym_r:.1f}" x2="{(ox0 + ox1) / 2:.1f}" y2="{ym_o:.1f}"/>'
            f'</g>'
            f'<text class="m m-text syl" x="{x0:.1f}" y="{Y(yr) - 2:.1f}">{_esc(gn.text.strip())}</text>'
            f'<text class="m m-text" x="{ox0:.1f}" y="{Y(yo) + row + 9:.1f}">{_esc(o.text.strip())}</text>')
    for e in extras:
        o, y = e["note"], drawn(e["note"])
        tip = f"ours {o.text.strip()!r} {o.start:.2f}–{o.end:.2f} s: no chart note paired: extra, {e['loss']['extra'] * 100:.2f} points"
        out.append(f'<g class="n" data-tip="{_esc(tip)}"><rect class="ours extra" x="{X(o.start):.1f}" '
                   f'y="{Y(y) + row * 0.25:.1f}" width="{max(2.0, X(o.end) - X(o.start)):.1f}" height="{row * 0.5:.1f}" rx="1.5"/></g>'
                   f'<text class="m m-text" x="{X(o.start):.1f}" y="{Y(y) + row + 9:.1f}">{_esc(o.text.strip())}</text>')
    out.append(f'<text x="2" y="{height - 3}">{t0 + 0.15:.1f} s</text>')
    return f'<svg width="{width}" height="{height}" role="img" aria-label="notes of line {k + 1}">{"".join(out)}</svg>'


def song_section(title: str, gt: usdx.Song, pred: usdx.Song, note: str = "", params: dict | None = None) -> str:
    tr = terms(gt, pred, params)
    line_loss = []
    for k, idx in enumerate(tr["lines"]):
        loss = dict.fromkeys(TERMS, 0.0)
        for x in [tr["notes"][i] for i in idx] + tr["line_extras"][k]:
            for t in TERMS:
                loss[t] += x["loss"][t]
        line_loss.append(loss)
    scales = {m: max(sum(v[t] for t in TERM_OF[m]) for v in line_loss) or 1.0 for m in METRICS}
    spans = []
    for k, idx in enumerate(tr["lines"]):
        ns = [tr["notes"][i]["note"] for i in idx] + [e["note"] for e in tr["line_extras"][k]]
        spans.append(max(x.end for x in ns) - min(x.start for x in ns) + 0.6)
    width = 600
    px = min(150.0, width / max(spans))
    rows = []
    for k, idx in enumerate(tr["lines"]):
        words = "".join(tr["notes"][i]["note"].text for i in idx).strip()
        data = " ".join(f'data-l{m}="{sum(line_loss[k][t] for t in TERM_OF[m]) * 100:.3f}"' for m in METRICS)
        bars = "".join(_bar(line_loss[k], scales[m], TERM_OF[m], f"lb lb-{m}", width=210, height=12) for m in METRICS)
        worst = max(TERMS, key=lambda t: line_loss[k][t])
        tone = f' style="--lt:var(--t-{worst})"' if line_loss[k][worst] > 0 else ""
        pts = "".join(f'<span class="lb lb-{m}">{sum(line_loss[k][t] for t in TERM_OF[m]) * 100:.1f}</span>' for m in METRICS)
        rows.append(f'<tr data-k="{k}" {data}{tone}><td class="lyr"><span class="words">{_esc(words)}</span>'
                    f'<span class="pts">line {k + 1} · <b>−{pts}</b> points</span></td>'
                    f'<td class="roll">{_roll(tr, k, px, width)}</td><td class="bar">{bars}</td></tr>')
    tot = tr["totals"]
    table = "".join(f"<tr><td>{_esc(LABEL[t])}</td><td>{tot[t] * 100:.2f}</td></tr>" for t in TERMS if tr["use_text"] or t != "text")
    lines_tab = "".join(f"<tr><td>{k + 1}</td>" + "".join(f"<td>{line_loss[k][t] * 100:.2f}</td>" for t in TERMS)
                        + "</tr>" for k in range(len(line_loss)))
    loss_total = sum(tot.values())
    head_bars = _bar(tot, loss_total or 1.0, TERMS, "head", width=560, height=18, label=False)   # the chosen term stays lit
    parts = "".join(f'<span class="part"><i style="background:var(--t-{t})"></i>{_esc(t)} <b>{tot[t] * 100:.1f}</b></span>'
                    for t in TERMS if tot[t] > 0)
    return (f'<section class="song"><div class="songhead"><div class="score"><b>{tr["score"] * 100:.1f}</b><span>note score</span></div>'
            f'<div class="what"><h2>{_esc(title)}</h2><p class="sub">{_esc(gt.language or "language ?")} · {tr["pairs"]} pairs, '
            f'{tr["missing"]} missing, {tr["extra"]} extra{" · " + _esc(note) if note else ""}</p>'
            f'<div class="loss"><span class="lt">loss {loss_total * 100:.1f} points</span>{head_bars}</div><div class="parts">{parts}</div></div></div>'
            f'<table class="lines"><tbody>{"".join(rows)}</tbody></table>'
            f'<details><summary>table: loss by term (points)</summary><table class="tab"><tr><th>term</th><th>points</th></tr>{table}</table>'
            f'<table class="tab"><tr><th>line</th>' + "".join(f"<th>{t}</th>" for t in TERMS) + f'</tr>{lines_tab}</table></details></section>')


def page(sections: list[str], subtitle: str) -> str:
    sw = {"overview": "", "missing": '<i class="sw" style="background:var(--t-missing)"></i>'}
    chips = "".join(f'<button class="chip" data-m="{m}" aria-pressed="false">'
                    f'{sw.get(m, f"<i class=sw style=background:var(--t-{m})></i>")}{CHIP[m]}</button>' for m in METRICS)
    legend = ('<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart"/></svg>chart note</span>'
              '<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart"/>'
              '<rect x="4" y="2.5" width="18" height="5" rx="1.5" class="ours close"/></svg>our note, close (chart\'s octave)</span>'
              + "".join(f'<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart"/>'
                        f'<rect x="4" y="2.5" width="18" height="5" rx="1.5" style="fill:var(--t-{t})"/></svg>{t} off</span>'
                        for t in ("start", "end", "pitch", "text"))
              + '<span><svg width="24" height="10"><rect x="1" y="1" width="22" height="8" rx="2" class="chart missing"/></svg>missing</span>'
              '<span><svg width="24" height="10"><rect x="1" y="3" width="22" height="4" rx="1.5" class="ours extra"/></svg>extra</span>'
              '<span>bars on the right: the line\'s loss in points (one scale per song and term)</span>')
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>Chart review</title><style>{CSS}</style></head><body><div class="viz-root" data-metric="overview">'
            f'<h1>Chart review: where the note score is lost</h1><p class="sub">{_esc(subtitle)}</p>'
            f'<div class="bar-top"><div class="chips">{chips}<label class="sort"><input type="checkbox" id="worst"> worst lines first</label></div>'
            f'<p class="explain">{_esc(EXPLAIN["overview"])}</p><div class="legend">{legend}</div></div>'
            f'{"".join(sections)}<div id="info">Tap or click a note for its errors.</div></div>'
            f'<script type="application/json" id="explain">{json.dumps(EXPLAIN)}</script><script>{JS}</script></body></html>')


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
