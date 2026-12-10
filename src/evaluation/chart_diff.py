"""Charts of an experiment side by side, line by line, for reading: the reference chart's lines, and in each
row the notes every configuration put in that time span ("Hel|lo |world "). A note that carries more than one
word is in [brackets], "/" starts one of the configuration's own lines; rows where the configurations differ
are marked.

    us diff results/reports/<experiment>/<time> [--labels a,b] [--changed]

Writes diff.html (one standalone file) and diff.txt (the same rows as plain text) into the report folder.
Charts come from the results store (the keys in jobs.csv), the reference charts from the song folders.
"""

from __future__ import annotations

import bisect
import csv
import html
import os

from evaluation import usdx
from evaluation.review import _parse


def two_words(n: usdx.Note) -> bool:
    return len(n.text.split()) > 1


def _lines(song: usdx.Song) -> list[list[usdx.Note]]:
    out: list[list[usdx.Note]] = []
    for n in song.notes:
        if n.line_start or not out:
            out.append([])
        out[-1].append(n)
    return out


def rows(gt: usdx.Song, charts: dict[str, usdx.Song]) -> list[dict]:
    """One row per reference line: the reference's notes and each configuration's notes starting nearer to it than
    to its neighbours (the rows split halfway through the pause between two lines)."""
    lines = _lines(gt)
    starts = [-1e9] + [(a[-1].end + b[0].start) / 2 for a, b in zip(lines, lines[1:])]
    out = [{"start": ln[0].start, "end": ln[-1].end, "chart": ln, "by": {k: [] for k in charts}} for ln in lines]
    for k, song in charts.items():
        for n in song.notes:
            i = max(0, bisect.bisect_right(starts, n.start + 1e-6) - 1)
            out[i]["by"][k].append(n)
    return out


def text(notes: list[usdx.Note], starts: bool = False) -> str:
    """starts: "/" before a note that starts one of the configuration's own lines."""
    return "|".join(("/" if starts and n.line_start else "") + (f"[{n.text}]" if two_words(n) else n.text)
                    for n in notes)


def counts(song: usdx.Song) -> tuple[int, int]:
    return len(song.notes), sum(two_words(n) for n in song.notes)


def load(report: str, plan: dict, labels: list[str] | None = None):
    """{song: (reference chart, {label: chart})} from a report's jobs.csv, in the experiment's label order."""
    from evaluation import labels as labels_mod
    from evaluation.store import Store
    with open(os.path.join(report, "jobs.csv"), encoding="utf-8") as f:
        jobs = [r for r in csv.DictReader(f) if r["status"] != "failed" and r["key"]]
    order = labels or list(dict.fromkeys(r["label"] for r in jobs))
    cat, _ = labels_mod.current(plan)
    known = {s.name: s for s, _ in cat.songs + cat.hard + cat.excluded}
    store = Store(plan["evaluation"]["results"])
    out: dict = {}
    for r in jobs:
        if r["label"] not in order or r["song"] not in known:
            continue
        s = known[r["song"]]
        c = store.chart(s.name, s.gt_sha(), r["key"])
        if c is None:
            continue
        if s.name not in out:
            out[s.name] = (usdx.read(s.txt), {})
        out[s.name][1][r["label"]] = _parse(c)
    return {k: (gt, {lb: by[lb] for lb in order if lb in by}) for k, (gt, by) in sorted(out.items())}


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def write_text(data: dict, changed_only: bool = False) -> str:
    out = []
    for name, (gt, charts) in data.items():
        w = max(len("chart"), *(len(k) for k in charts))
        out.append(f"# {name}")
        out.append("  ".join(f"{k}: {counts(s)[0]} notes, {counts(s)[1]} with two words"
                             for k, s in [("chart", gt), *charts.items()]))
        out.append("")
        for r in rows(gt, charts):
            ours = [text(r["by"][k]) for k in charts]
            diff = len(set(ours)) > 1
            if changed_only and not diff:
                continue
            out.append(f"{'*' if diff else ' '} {_mmss(r['start'])}")
            out.append(f"    {'chart'.ljust(w)}  {text(r['chart'])}")
            out += [f"    {k.ljust(w)}  {text(r['by'][k], True)}" for k in charts]
        out.append("")
    return "\n".join(out)


CSS = """
:root { --ink:#1d2433; --muted:#6b7385; --line:#e3e6ec; --bg:#fbfbfc; --two:#fde7c2; --diff:#2f5fd0; }
* { box-sizing:border-box }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 "IBM Plex Sans", system-ui, sans-serif }
header { padding:20px 24px 8px } h1 { font-size:18px; margin:0 0 4px } header p { margin:0; color:var(--muted) }
nav { padding:4px 24px 12px; display:flex; gap:12px; flex-wrap:wrap; align-items:center }
nav a { color:var(--diff); text-decoration:none } label { color:var(--muted) }
section { padding:8px 24px 24px } h2 { font-size:16px; margin:16px 0 4px }
.counts { color:var(--muted); margin:0 0 8px }
table { border-collapse:collapse; width:100% }
td, th { text-align:left; vertical-align:top; padding:3px 8px; border-bottom:1px solid var(--line) }
th { font-weight:600; color:var(--muted); position:sticky; top:0; background:var(--bg) }
td.t { color:var(--muted); white-space:nowrap; font-variant-numeric:tabular-nums }
td.n { font-family:"IBM Plex Mono", ui-monospace, monospace; font-size:13px }
td.ref { color:var(--muted) }
tr.diff td.t { border-left:3px solid var(--diff); color:var(--diff) }
span.two { background:var(--two); border-radius:3px; padding:0 2px }
i { color:#b8bdc8; font-style:normal }
b.ls { color:var(--diff); font-weight:600 }
body.changed tr.same { display:none }
"""


def _cell(notes: list[usdx.Note], starts: bool = False) -> str:
    return "<i>|</i>".join(('<b class="ls">/</b>' if starts and n.line_start else "")
                           + (f'<span class="two">{html.escape(n.text)}</span>' if two_words(n) else html.escape(n.text))
                           for n in notes)


def write_html(data: dict, title: str) -> str:
    secs, nav = [], []
    for i, (name, (gt, charts)) in enumerate(data.items()):
        nav.append(f'<a href="#s{i}">{html.escape(name)}</a>')
        head = "".join(f"<th>{html.escape(k)}</th>" for k in ["", "chart", *charts])
        body = []
        for r in rows(gt, charts):
            ours = [text(r["by"][k]) for k in charts]
            cls = "diff" if len(set(ours)) > 1 else "same"
            body.append(f'<tr class="{cls}"><td class="t">{_mmss(r["start"])}</td><td class="n ref">{_cell(r["chart"])}</td>'
                        + "".join(f'<td class="n">{_cell(r["by"][k], True)}</td>' for k in charts) + "</tr>")
        cnt = " · ".join(f"{html.escape(k)}: {counts(s)[0]} notes, {counts(s)[1]} with two words"
                         for k, s in [("chart", gt), *charts.items()])
        secs.append(f'<section id="s{i}"><h2>{html.escape(name)}</h2><p class="counts">{cnt}</p>'
                    f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></section>")
    return (f"<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title>"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><style>{CSS}</style></head><body>"
            f"<header><h1>{html.escape(title)}</h1><p>One row per line of the reference chart. Notes are separated by "
            f"<i>|</i>; <span class=\"two\">highlighted</span> notes carry more than one word; a blue time marks rows "
            f"where the configurations differ; a blue <b class=\"ls\">/</b> starts one of that configuration's own lines (rows are the reference's lines, split halfway through its pauses).</p></header>"
            f"<nav><label><input type=\"checkbox\" onchange=\"document.body.classList.toggle('changed', this.checked)\"> "
            f"only rows that differ</label>{''.join(nav)}</nav>{''.join(secs)}</body></html>")


def run(plan: dict, report: str, labels: list[str] | None = None, changed_only: bool = False) -> tuple[str, str]:
    data = load(report, plan, labels)
    if not data:
        raise SystemExit(f"{report}: no stored charts for its jobs")
    title = f"{os.path.basename(os.path.dirname(os.path.abspath(report)))} · {os.path.basename(os.path.abspath(report))}"
    h, t = os.path.join(report, "diff.html"), os.path.join(report, "diff.txt")
    with open(h, "w", encoding="utf-8") as f:
        f.write(write_html(data, title))
    with open(t, "w", encoding="utf-8") as f:
        f.write(write_text(data, changed_only))
    return h, t
