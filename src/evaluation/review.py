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
import os
import random

import numpy as np

from evaluation import metrics, usdx

TERMS = ["start", "end", "pitch", "text", "missing", "extra"]
LABEL = {"start": "start", "end": "end", "pitch": "pitch", "text": "text",
         "missing": "missing (chart note, none of ours)", "extra": "extra (our note, none in the chart)"}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# ----------------------------------------------------------------------------- the terms

def terms(gt: usdx.Song, pred: usdx.Song) -> dict:
    """Per chart note and per extra note of ours: its loss terms (fractions of the note score) and
    errors; lines as lists of chart-note indices with the extra notes that fall in them."""
    g, p = gt.notes, pred.notes
    pr = metrics.note_pairing(gt, pred)
    if pr is None:
        raise ValueError("no notes to compare")
    n, m, w = pr["n"], pr["m"], pr["weights"]
    total_w, denom = sum(w.values()), n + m
    partner = {int(r): int(c) for r, c in zip(pr["rows"], pr["cols"])}
    taken = set(partner.values())
    notes = []
    for i, gn in enumerate(g):
        j = partner.get(i)
        loss = dict.fromkeys(TERMS, 0.0)
        info = {"i": i, "j": j, "note": gn, "loss": loss}
        if j is None:
            loss["missing"] = 1.0 / denom
        else:
            for a in w:
                loss[a] = 2.0 * w[a] * float(pr["cost"][a][i, j]) / total_w / denom
            info.update(ours=p[j], ds=float(pr["ds"][i, j]), de=float(pr["de"][i, j]),
                        dp=float(pr["dp"][i, j]) if pr["both"][i, j] else None,
                        text_cost=float(pr["text_cost"][i, j]) if pr["use_text"] else None,
                        sim=float(pr["sim"][i, j]))
        notes.append(info)
    extras = [{"j": j, "note": p[j], "loss": {**dict.fromkeys(TERMS, 0.0), "extra": 1.0 / denom}}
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

CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --surface-2:#f6f6f6; --grid:#e6e6e6;
  --text-primary:#191919; --text-secondary:#666666; --ours:#9c9c9c;
  --t-start:#257de0; --t-end:#f47230; --t-pitch:#00b894; --t-text:#f2a600; --t-missing:#ee7fac; --t-extra:#008a17; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
  --surface-1:#191919; --surface-2:#222222; --grid:#333333; --text-primary:#efefef; --text-secondary:#9c9c9c; --ours:#6b6b6b;
  --t-start:#338ced; --t-end:#e76624; --t-pitch:#00a888; --t-text:#d28e05; --t-missing:#e24d8b; --t-extra:#0aac23; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark;
  --surface-1:#191919; --surface-2:#222222; --grid:#333333; --text-primary:#efefef; --text-secondary:#9c9c9c; --ours:#6b6b6b;
  --t-start:#338ced; --t-end:#e76624; --t-pitch:#00a888; --t-text:#d28e05; --t-missing:#e24d8b; --t-extra:#0aac23; }
body { margin:0; }
.viz-root { background:var(--surface-1); color:var(--text-primary); font:13px/1.4 system-ui, sans-serif; padding:16px; }
h1 { font-size:18px; margin:0 0 4px; } h2 { font-size:15px; margin:28px 0 4px; }
.sub { color:var(--text-secondary); margin:0 0 12px; }
.legend { display:flex; flex-wrap:wrap; gap:6px 16px; margin:8px 0 4px; color:var(--text-secondary); }
.legend span { display:inline-flex; align-items:center; gap:6px; }
.sw { width:12px; height:12px; border-radius:3px; display:inline-block; }
table.lines { border-collapse:collapse; width:100%; }
table.lines td { vertical-align:middle; padding:4px 6px; border-top:1px solid var(--grid); }
td.lyr { width:22%; } td.lyr .pts { color:var(--text-secondary); font-variant-numeric:tabular-nums; }
td.roll { width:56%; } td.bar { width:22%; }
svg text { fill:var(--text-secondary); font:10px system-ui, sans-serif; }
.ref { fill:none; stroke:var(--text-primary); stroke-width:1.5; }
.ref.missing { stroke:var(--t-missing); stroke-dasharray:3 2; stroke-width:2; }
.ours { fill:var(--ours); }
.ours.extra { fill:var(--t-extra); }
.link { stroke:var(--text-secondary); stroke-width:1; }
.gridl { stroke:var(--grid); stroke-width:1; }
rect.hit:hover, g.n:hover rect { stroke:var(--text-primary); stroke-width:2; }
details { margin-top:6px; } summary { cursor:pointer; color:var(--text-secondary); }
table.tab { border-collapse:collapse; font-variant-numeric:tabular-nums; }
table.tab td, table.tab th { padding:2px 8px; text-align:right; border-bottom:1px solid var(--grid); }
table.tab td:first-child, table.tab th:first-child { text-align:left; }
"""


def _pname(p: int) -> str:
    """UltraStar pitch (0 = C4) as a note name."""
    m = p + 60
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _bar(loss: dict, scale: float, width: int = 220, height: int = 14, label: bool = True) -> str:
    """A horizontal stacked bar of loss terms (points), 2px surface gaps between segments."""
    x, parts = 0.0, []
    for t in TERMS:
        v = loss.get(t, 0.0)
        if v <= 0:
            continue
        wd = max(1.0, v / scale * (width - 44))
        parts.append(f'<rect x="{x:.1f}" y="0" width="{max(0.5, wd - 2):.1f}" height="{height}" rx="2" '
                     f'style="fill:var(--t-{t})"><title>{_esc(LABEL[t])}: {v * 100:.2f} points</title></rect>')
        x += wd
    total = sum(loss.values()) * 100
    txt = f'<text x="{x + 4:.1f}" y="{height - 3}">{total:.1f}</text>' if label else ""
    return f'<svg width="{width}" height="{height}" role="img" aria-label="loss {total:.1f} points">{"".join(parts)}{txt}</svg>'


def _tip(x: dict, shift: int) -> str:
    gn = x["note"]
    head = f'chart "{gn.text.strip()}" {_pname(gn.pitch) if gn.pitched else "freestyle"} {gn.start:.2f}–{gn.end:.2f} s'
    if x.get("j") is None and "ours" not in x:
        return f"{head}\nno note of ours paired: missing, {x['loss']['missing'] * 100:.2f} points"
    o = x["ours"]
    lines = [head, f'ours "{o.text.strip()}" {_pname(o.pitch) if o.pitched else "freestyle"} {o.start:.2f}–{o.end:.2f} s'
             + (f" (drawn {shift:+d} semitones)" if shift else ""),
             f"start {x['ds'] * 1000:+.0f} ms, end {x['de'] * 1000:+.0f} ms"
             + (f", pitch {x['dp']:.0f} semitones (octaves free)" if x["dp"] is not None else "")
             + (f", text {1 - x['text_cost']:.0%} alike" if x.get("text_cost") is not None else ""),
             f"pair similarity {x['sim']:.2f}; loss " + ", ".join(f"{t} {x['loss'][t] * 100:.2f}" for t in TERMS
                                                                     if x["loss"][t] > 0) + " points"]
    return "\n".join(lines)


def _roll(tr: dict, k: int, px_per_s: float, width: int) -> str:
    """One lyric line: chart notes outlined, ours filled, pairs joined at their starts."""
    idx = tr["lines"][k]
    chart = [tr["notes"][i] for i in idx]
    extras = tr["line_extras"][k]
    times = [c["note"].start for c in chart] + [c["note"].end for c in chart]
    times += [c["ours"].start for c in chart if "ours" in c] + [c["ours"].end for c in chart if "ours" in c]
    times += [e["note"].start for e in extras] + [e["note"].end for e in extras]
    t0 = min(times) - 0.15
    pitched_ref = [c["note"].pitch for c in chart if c["note"].pitched] or [60]
    centre = float(np.median(pitched_ref))

    def drawn(c, note, partner=None):
        if not note.pitched:
            return int(round(centre))
        return _octave_shift(note.pitch, partner if partner is not None else centre)
    ys = [drawn(c, c["note"]) for c in chart]
    ys += [drawn(c, c["ours"], c["note"].pitch if c["note"].pitched else centre) for c in chart if "ours" in c]
    ys += [drawn(e, e["note"]) for e in extras]
    lo, hi = min(ys) - 1, max(ys) + 1
    row = max(4.0, min(9.0, 120.0 / (hi - lo + 1)))
    height = int((hi - lo + 1) * row) + 14

    def X(t):
        return (t - t0) * px_per_s

    def Y(p):
        return (hi - p) * row
    out = [f'<line class="gridl" x1="0" x2="{width}" y1="{Y(q):.1f}" y2="{Y(q):.1f}"/>'
           for q in range(lo, hi + 1) if q % 12 == 0]
    out += [f'<text x="{width - 2}" y="{Y(q) - 2:.1f}" text-anchor="end">{_pname(q)}</text>'
            for q in range(lo, hi + 1) if q % 12 == 0]
    for c in chart:
        gn, yr = c["note"], drawn(c, c["note"])
        if "ours" in c:
            o = c["ours"]
            yo = drawn(c, o, gn.pitch if gn.pitched else centre)
            shift = yo - o.pitch if o.pitched else 0
            out.append(f'<line class="link" x1="{X(gn.start):.1f}" y1="{Y(yr) + row / 2:.1f}" '
                       f'x2="{X(o.start):.1f}" y2="{Y(yo) + row / 2:.1f}"/>')
            out.append(f'<g class="n"><rect class="ours" x="{X(o.start):.1f}" y="{Y(yo) + 1:.1f}" '
                       f'width="{max(2.0, X(o.end) - X(o.start)):.1f}" height="{row - 2:.1f}" rx="2"/>'
                       f'<title>{_esc(_tip(c, shift))}</title></g>')
        cls = "ref" if "ours" in c else "ref missing"
        out.append(f'<g class="n"><rect class="{cls}" x="{X(gn.start):.1f}" y="{Y(yr) + 0.5:.1f}" '
                   f'width="{max(2.0, X(gn.end) - X(gn.start)):.1f}" height="{row - 1:.1f}" rx="2"/>'
                   f'<title>{_esc(_tip(c, 0))}</title></g>')
    for e in extras:
        o, y = e["note"], drawn(e, e["note"])
        out.append(f'<g class="n"><rect class="ours extra" x="{X(o.start):.1f}" y="{Y(y) + 1:.1f}" '
                   f'width="{max(2.0, X(o.end) - X(o.start)):.1f}" height="{row - 2:.1f}" rx="2"/>'
                   f'<title>{_esc(f"ours {o.text.strip()!r} {o.start:.2f}–{o.end:.2f} s: extra, {e["loss"]["extra"] * 100:.2f} points")}</title></g>')
    out.append(f'<text x="{width - 2}" y="{height - 2}" text-anchor="end">from {t0 + 0.15:.1f} s</text>')
    return f'<svg width="{width}" height="{height}" role="img" aria-label="notes of line {k + 1}">{"".join(out)}</svg>'


def song_section(title: str, gt: usdx.Song, pred: usdx.Song, note: str = "") -> str:
    tr = terms(gt, pred)
    line_loss = []
    for k, idx in enumerate(tr["lines"]):
        loss = dict.fromkeys(TERMS, 0.0)
        for x in [tr["notes"][i] for i in idx] + tr["line_extras"][k]:
            for t in TERMS:
                loss[t] += x["loss"][t]
        line_loss.append(loss)
    scale = max(sum(v.values()) for v in line_loss) or 1.0
    spans = []
    for k, idx in enumerate(tr["lines"]):
        ns = [tr["notes"][i]["note"] for i in idx] + [e["note"] for e in tr["line_extras"][k]]
        spans.append(max(x.end for x in ns) - min(x.start for x in ns) + 0.6)
    width = 560
    px = min(140.0, width / max(spans))
    rows = []
    for k, idx in enumerate(tr["lines"]):
        words = "".join(tr["notes"][i]["note"].text for i in idx).strip()
        pts = sum(line_loss[k].values()) * 100
        rows.append(f'<tr><td class="lyr">{_esc(words)}<br><span class="pts">line {k + 1} · loss {pts:.1f} points</span></td>'
                    f'<td class="roll">{_roll(tr, k, px, width)}</td>'
                    f'<td class="bar">{_bar(line_loss[k], scale)}</td></tr>')
    tot = tr["totals"]
    table = "".join(f"<tr><td>{_esc(LABEL[t])}</td><td>{tot[t] * 100:.2f}</td></tr>" for t in TERMS if tr["use_text"] or t != "text")
    lines_tab = "".join(f"<tr><td>{k + 1}</td>" + "".join(f"<td>{line_loss[k][t] * 100:.2f}</td>" for t in TERMS)
                        + "</tr>" for k in range(len(line_loss)))
    return (f'<h2>{_esc(title)}</h2><p class="sub">{_esc(gt.language or "language ?")} · note score '
            f'{tr["score"] * 100:.1f} · {tr["pairs"]} pairs, {tr["missing"]} missing, {tr["extra"]} extra'
            f'{" · " + _esc(note) if note else ""}</p>'
            f'<div>loss by term (points of note score; sums to {100 - tr["score"] * 100:.1f}): '
            f'{_bar(tot, sum(tot.values()), width=420, height=16)}</div>'
            f'<table class="lines">{"".join(rows)}</table>'
            f'<details><summary>table: loss by term</summary><table class="tab"><tr><th>term</th><th>points</th></tr>{table}</table>'
            f'<table class="tab"><tr><th>line</th>' + "".join(f"<th>{t}</th>" for t in TERMS) + f'</tr>{lines_tab}</table></details>')


def page(sections: list[str], subtitle: str) -> str:
    legend = "".join(f'<span><i class="sw" style="background:var(--t-{t})"></i>{_esc(LABEL[t])}</span>' for t in TERMS)
    notes = ('<span><svg width="22" height="10"><rect x="1" y="1" width="20" height="8" rx="2" class="ref"/></svg>chart note</span>'
             '<span><svg width="22" height="10"><rect x="1" y="1" width="20" height="8" rx="2" class="ours"/></svg>our note '
             '(chart\'s octave)</span><span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" class="link"/></svg>'
             'pair, joined at the starts</span>')
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>Chart review</title><style>{CSS}</style></head><body><div class="viz-root">'
            f'<h1>Chart review: where the note score is lost</h1><p class="sub">{_esc(subtitle)}</p>'
            f'<p class="sub">Loss = 100 − note score, split exactly into terms: each pair costs 2 × its weighted '
            f'aspect costs (start, end up to 1 s; pitch up to 6 semitones, octaves free; text by edit similarity), each '
            f'missing or extra note costs 1, all divided by (chart notes + our notes). Bars per line share one scale. '
            f'Hover a note for its errors.</p>'
            f'<div class="legend">{legend}</div><div class="legend">{notes}</div>{"".join(sections)}</div></body></html>')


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
    sections = [song_section(s.name, eng.gt(s), _parse(charts[s.name])) for s in chosen if s.name in charts]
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
