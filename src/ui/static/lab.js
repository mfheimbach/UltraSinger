// Metrics: the workspace metrics/text (your parse, pair and grade steps, the metrics, the checks) on the left
// half, live results on the stored measurements on the right, with the table after every stage for one line.
// Saving rescores the measured steps from what they wrote (no run).
import {$, $$, esc, get, post, toast} from "./api.js";
import {guard, nav, registerPlace} from "./nav.js";
import {gutter} from "./split.js";
import {loadSteps} from "./overrides.js";
import {openSheet} from "./sheet.js";
import {ui} from "./state.js";

const TEXT = ["words", "lyrics", "syllables"];
const PALETTE = ["#f2a600", "#ee7fac", "#6a4ce2", "#257de0", "#f47230", "#00b894"];   // lines.py CAT_COLOURS, in turn
const lab = {files: {}, saved: {}, order: [], cur: "grade.py", version: "", metrics: [], metric: null, step: null,
             song: null, line: null, data: null, timer: null, err: null, checks: [], seq: 0, scroll: {}};

const textSteps = () => ((ui.steps && ui.steps.steps) || []).filter(r => TEXT.includes(r.artifact));
const dirty = n => (n ? [n] : Object.keys(lab.files)).some(f => lab.files[f] !== lab.saved[f]);

// ------------------------------------------------------------------ the editor: highlighted Python, line numbers, errors
const KW = new Set("def return if elif else for while in not and or is None True False lambda import from as with try except raise pass break continue class yield global nonlocal assert del".split(" "));
const TOKEN = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|#[^\n]*|@\w+|\b\d+(?:\.\d+)?\b|\b[A-Za-z_]\w*\b)/g;
function highlight(src) {
  let out = "", last = 0;
  for (const m of src.matchAll(TOKEN)) {
    out += esc(src.slice(last, m.index));
    const t = m[0], prev = src.slice(Math.max(0, m.index - 4), m.index);
    const cls = t[0] === "#" ? "c" : /^['"]/.test(t) ? "s" : t[0] === "@" ? "d" : /^\d/.test(t) ? "n" : KW.has(t) ? "k" : prev === "def " ? "f" : "";
    out += cls ? `<span class="h${cls}">${esc(t)}</span>` : esc(t);
    last = m.index + t.length;
  }
  return out + esc(src.slice(last)) + "\n";
}
const LINE = 19, PADT = 10;                           // style.css: .ed line-height and top padding
function paint() {
  const ta = $("#ed-text"); if (!ta) return;
  $("#ed-hl").innerHTML = highlight(ta.value);
  const n = ta.value.split("\n").length, bad = lab.err && lab.err.file === lab.cur && lab.err.line;
  $("#ed-gutter").innerHTML = Array.from({length: n}, (_, i) => `<div class="${i + 1 === bad ? "bad" : ""}">${i + 1}</div>`).join("");
  const mark = $("#ed-mark");
  if (bad) { mark.hidden = false; mark.style.top = `${(bad - 1) * LINE + PADT}px`; } else mark.hidden = true;
  sync(); tabs();
}
function sync() {
  const ta = $("#ed-text"); if (!ta) return;
  $("#ed-hl").style.transform = `translate(${-ta.scrollLeft}px, ${-ta.scrollTop}px)`;
  $("#ed-gutter").style.transform = `translateY(${-ta.scrollTop}px)`;
  $("#ed-mark").style.transform = `translateY(${-ta.scrollTop}px)`;
}
function keys(e) {
  const ta = e.target;
  if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); return save(); }
  if (e.key === "Tab") {
    e.preventDefault();
    const {selectionStart: a, selectionEnd: b, value: v} = ta;
    if (a === b && !e.shiftKey) ta.setRangeText("    ", a, b, "end");
    else {
      const s0 = v.lastIndexOf("\n", a - 1) + 1;
      ta.setRangeText(v.slice(s0, b).split("\n").map(l => e.shiftKey ? l.replace(/^ {1,4}/, "") : "    " + l).join("\n"), s0, b, "select");
    }
    return changed();
  }
  if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey) {
    e.preventDefault();
    const {selectionStart: a, value: v} = ta, cur = v.slice(v.lastIndexOf("\n", a - 1) + 1, a);
    ta.setRangeText("\n" + cur.match(/^\s*/)[0] + (/:\s*$/.test(cur) ? "    " : ""), a, ta.selectionEnd, "end");
    return changed();
  }
}
function changed() {
  lab.files[lab.cur] = $("#ed-text").value; paint(); state();
  if (lab.cur === "metrics.py") switches();
  clearTimeout(lab.timer); lab.timer = setTimeout(preview, 450);
}
function state(msg) {
  const el = $("#ed-state"); if (!el) return;
  el.textContent = msg || (lab.err ? `${lab.err.file ? `${lab.err.file}${lab.err.line ? ":" + lab.err.line : ""}  ` : ""}${lab.err.error}` : dirty() ? "not saved: results are live" : "saved");
  el.className = msg || lab.err ? "bad" : dirty() ? "dirty" : "";
  el.onclick = lab.err && lab.err.file && lab.err.file !== lab.cur ? () => open(lab.err.file) : null;
  $("#ed-save").disabled = !dirty(); $("#ed-revert").disabled = !dirty(lab.cur);
}
function tabs() {
  const el = $("#ed-tabs"); if (!el) return;
  el.innerHTML = lab.order.map(f => `<button class="tab${f === lab.cur ? " on" : ""}${lab.err && lab.err.file === f ? " bad" : ""}" data-f="${esc(f)}">${esc(f)}${dirty(f) ? " •" : ""}</button>`).join("");
  $$("button[data-f]", el).forEach(b => b.onclick = () => open(b.dataset.f));
}
function open(f) {
  const ta = $("#ed-text");
  lab.scroll[lab.cur] = [ta.scrollTop, ta.scrollLeft];
  lab.cur = f; ta.value = lab.files[f] || "";
  const [top, left] = lab.scroll[f] || [0, 0];
  ta.scrollTop = top; ta.scrollLeft = left;
  if (lab.err && lab.err.file === f && lab.err.line) ta.scrollTop = Math.max(0, (lab.err.line - 8) * LINE);
  paint(); state(); ta.focus();
}

// ------------------------------------------------------------------ the view
export async function openLab(row) {
  if (!(Object.keys(lab.files).length && dirty())) {   // unsaved edits stay while you look elsewhere
    let d;
    try { d = await (await get("/api/lab")).json(); } catch (e) { return toast(e.message); }
    Object.assign(lab, {files: {...d.files}, saved: {...d.files}, order: d.order, version: d.version, dir: d.dir,
                        metrics: d.metrics, err: d.error, checks: d.checks || []});
  }
  if (!lab.order.includes(lab.cur)) lab.cur = lab.order[0];
  if (!ui.steps) await loadSteps();
  const st = textSteps();
  if (!lab.metrics.includes(lab.metric)) lab.metric = lab.metrics[0] || null;
  if (row) lab.step = st.indexOf(row);
  if (lab.step === null || lab.step < 0 || !st[lab.step]) lab.step = st.length ? 0 : null;
  draw(); preview();
}

function draw() {
  const st = textSteps();
  if (!openSheet("Metrics", `<div id="lab-view"></div>`, "", "flush", "metrics")) return;
  const v = $("#lab-view");
  v.innerHTML = `
    <section class="lab-ed">
      <header><b title="${esc(lab.dir || "")}">metrics/text</b><span id="ed-state"></span><span class="grow"></span>
        <button class="quiet" id="ed-revert" title="This file back to the saved version">Revert</button><button class="go" id="ed-save">Save</button></header>
      <nav id="ed-tabs" class="ed-tabs"></nav>
      <div class="ed"><div class="ed-gutter-wrap"><div id="ed-gutter"></div></div>
        <div class="ed-body"><div id="ed-mark" hidden></div><pre id="ed-hl" aria-hidden="true"></pre>
          <textarea id="ed-text" spellcheck="false" wrap="off" autocapitalize="off" autocomplete="off" aria-label="file"></textarea></div></div>
      <div id="ed-checks" class="ed-checks"></div>
    </section>
    <div class="gutter" id="lab-gutter"></div>
    <section class="lab-res">
      <header>
        <label>Metric <select id="lab-metric"></select></label>
        <label>on <select id="lab-step">${st.map((r, i) => `<option value="${i}"${i === lab.step ? " selected" : ""}>${esc(r.artifact)} after ${esc(r.step)}</option>`).join("")}</select></label>
        <span id="lab-switches" class="switches"></span><span class="grow"></span></header>
      <div id="lab-out">${st.length ? `<p class="hint">Scoring…</p>` : `<p class="hint">No measured words, lyrics or syllables in this configuration yet: Measure it first.</p>`}</div>
    </section>`;
  gutter($("#lab-gutter"), {container: v, key: "us-lab-editor", prop: "--ed-w", def: 0.5, min: 0.2, max: 0.8});
  const ta = $("#ed-text");
  ta.value = lab.files[lab.cur] || "";
  ta.addEventListener("input", changed);
  ta.addEventListener("keydown", keys);
  ta.addEventListener("scroll", sync);
  $("#ed-save").onclick = save;
  $("#ed-revert").onclick = () => { ta.value = lab.saved[lab.cur] || ""; changed(); };
  $("#lab-metric").onchange = e => { lab.metric = e.target.value; lab.line = null; preview(); };
  $("#lab-step").onchange = e => { lab.step = +e.target.value; lab.song = null; lab.line = null; preview(); };
  metricOptions(); switches(); checks(); paint(); state(); ta.focus();
}
// switches: every NAME = True / False line of metrics.py is a checkbox; ticking it edits that line
const SWITCH = /^([A-Z][A-Z0-9_]*)[ \t]*=[ \t]*(True|False)\b/gm;
function switches() {
  const el = $("#lab-switches"); if (!el) return;
  const src = lab.files["metrics.py"] || "";
  el.innerHTML = [...src.matchAll(SWITCH)].map(m => {
    const line = src.slice(0, m.index).split("\n").length;
    const about = src.split("\n").slice(0, line - 1).reverse().find(l => l.includes(m[1] + ":")) || `metrics.py line ${line}`;
    return `<label class="switch small" title="${esc(about.replace(/^#\s*/, ""))}"><input type="checkbox" data-sw="${m[1]}"${m[2] === "True" ? " checked" : ""}> ${esc(m[1].toLowerCase())}</label>`;
  }).join("");
  $$("input[data-sw]", el).forEach(b => b.onchange = () => {
    const name = b.dataset.sw, re = new RegExp(`^(${name}[ \\t]*=[ \\t]*)(True|False)\\b`, "m");
    lab.files["metrics.py"] = lab.files["metrics.py"].replace(re, `$1${b.checked ? "True" : "False"}`);
    if (lab.cur === "metrics.py") { $("#ed-text").value = lab.files["metrics.py"]; paint(); }
    tabs(); state(); clearTimeout(lab.timer); preview();
  });
}
function metricOptions() {
  const sel = $("#lab-metric"); if (!sel) return;
  if (!lab.metrics.includes(lab.metric)) lab.metric = lab.metrics[0] || null;
  sel.innerHTML = lab.metrics.map(n => `<option${n === lab.metric ? " selected" : ""}>${esc(n)}</option>`).join("");
}
function checks() {
  const el = $("#ed-checks"); if (!el) return;
  const bad = lab.checks.filter(c => !c.ok);
  el.innerHTML = !lab.checks.length ? `<span class="muted">No check_ functions yet (checks.py).</span>`
    : `<span class="${bad.length ? "bad" : "ok"}">${bad.length ? `${bad.length} of ${lab.checks.length} checks fail` : `all ${lab.checks.length} checks hold`}</span>`
      + bad.map(c => `<button class="chk" data-f="${esc(c.file || "")}" data-l="${c.line || ""}">${esc(c.name)}${c.file ? ` (${esc(c.file)}:${c.line})` : ""}: ${esc(c.error)}</button>`).join("");
  $$("button.chk", el).forEach(b => b.onclick = () => { if (b.dataset.f) { lab.err = {file: b.dataset.f, line: +b.dataset.l, error: "a check fails here"}; open(b.dataset.f); } });
}

guard((from, to) => from !== "metrics" || to === "metrics" || !dirty() || confirm("Leave Metrics with unsaved edits? They stay here (not saved) until you reload the page."));

async function preview() {
  const r = textSteps()[lab.step];
  if (!r || !lab.metric) return;
  const body = {files: lab.files, metric: lab.metric, overrides: ui.overrides, pos: r.position, step: r.step, song: lab.song, line: lab.line};
  const key = JSON.stringify([body, r]);              // r changes when the step is measured again
  if (key === lab.key && lab.last) return show(lab.last);   // nothing changed: no rerun when you come back
  if (key === lab.pending) return;                    // the same one is still running; it draws when done
  lab.pending = key;
  const seq = ++lab.seq;
  const stale = () => seq !== lab.seq;                // a newer edit is on its way
  try {
    // song by song: the one in view first (with its line and stages), then the others as they finish
    let first = lab.song;
    if (!first) {
      const d0 = await post("/api/lab/preview", {...body, only: []});
      if (stale()) return;
      if (d0.error || !(d0.names || []).length) { lab.pending = null; lab.key = key; lab.last = d0; return show(d0); }
      first = d0.names[0];
    }
    const d = await post("/api/lab/preview", {...body, song: first, only: [first]});
    if (stale()) return;
    if (d.error) { lab.pending = null; lab.key = key; lab.last = d; return show(d); }
    const order = d.names || [];
    d.waiting = order.filter(n => n !== first);
    show(d);
    for (const name of [...d.waiting]) {
      const x = await post("/api/lab/preview", {...body, song: first, only: [name]});
      if (stale()) return;
      if (x.error) { lab.pending = null; return show(x); }
      d.songs.push(...x.songs);
      d.songs.sort((a, b) => order.indexOf(a.song) - order.indexOf(b.song));
      d.waiting = d.waiting.filter(n => n !== name);
      if (nav.place === "metrics") results();
    }
    lab.key = key; lab.last = d;
  } catch (e) { state(e.message); }
  finally { if (!stale()) lab.pending = null; }
}

function show(d) {
  lab.err = d.error ? {error: d.error, file: d.file, line: d.line} : null;
  if (d.checks) lab.checks = d.checks;
  if (d.metrics) { lab.metrics = d.metrics; metricOptions(); }
  checks(); paint(); state();
  if (d.error) { const el = $("#lab-out"); if (el && d.printed) printed(d.printed, el); return; }
  lab.data = d; results();
}

const pct = v => v === null || v === undefined ? "–" : (100 * v).toFixed(1);
function colours(d) {
  const cats = [...new Set(d.songs.flatMap(s => Object.entries(s.categories).filter(([, x]) => x[1] > 0).map(([c]) => c)))].sort();
  return Object.fromEntries(cats.map((c, i) => [c, PALETTE[i % PALETTE.length]]));
}
function tableHtml(t, col) {
  const ci = t.columns.indexOf("category");
  const fmt = v => v === null ? `<span class="muted">·</span>` : Array.isArray(v) ? esc(v.join(",")) : typeof v === "string" ? esc(v).replace(/^ | $/g, "␣") : esc(String(v));
  return `<table class="stage-t"><tr>${t.columns.map(c => `<th>${esc(c)}</th>`).join("")}</tr>${t.rows.map(r =>
    `<tr>${r.map((v, i) => `<td${i === ci && col[v] ? ` style="background:color-mix(in srgb, ${col[v]} 22%, transparent)"` : ""}>${fmt(v)}</td>`).join("")}</tr>`).join("") || `<tr><td class="muted" colspan="${t.columns.length}">nothing in this line</td></tr>`}</table>`;
}
function results() {
  const d = lab.data, f = d.focus, el = $("#lab-out"); if (!el) return;
  const col = colours(d), cats = [...new Set(d.songs.flatMap(s => Object.keys(s.categories)))].sort((a, b) => (a in col) - (b in col) || a.localeCompare(b));
  const mean = k => { const v = d.songs.map(s => s[k]).filter(x => x !== null && x !== undefined); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
  const delta = (a, b) => a === null || b === null ? "" : `<span class="delta ${b - a > 5e-4 ? "up" : b - a < -5e-4 ? "down" : ""}">${b - a >= 0 ? "+" : ""}${(100 * (b - a)).toFixed(1)}</span>`;
  const ex = d.explain || {};
  const chip = c => `<span class="cat" style="--c:${col[c] || "#8a8f98"}" title="${esc(ex[c] || "No explanation yet: add it to CATEGORIES (grade.py).")}">${esc(c)}</span>`;
  const song = d.songs.find(s => s.song === (f && f.song)) || d.songs[0];
  const lines = song.lines.map(l => ({...l, tot: Object.values(l.loss).reduce((a, b) => a + b, 0)})).sort((a, b) => b.tot - a.tot);
  const bar = l => Object.entries(l.loss).filter(([, v]) => v > 0).map(([c, v]) => `<i style="width:${Math.max(2, v * 40)}px;background:${col[c] || "#8a8f98"}" title="${esc(c)} ${v.toFixed(2)}"></i>`).join("");
  el.innerHTML = `${d.about ? `<p class="hint">${esc(lab.metric)}: ${esc(d.about)}</p>` : ""}
    <table class="lab-songs"><tr><th title="The train songs measured at this step. Click one: its lines below.">song</th>
      <th title="The workbench's own measure, for comparison: ${esc(d.builtin_name)}">built-in</th>
      <th title="${esc(lab.metric)}: ${esc(d.about || "")}\nScore: ${esc(d.per || "")}">${esc(lab.metric)}</th>
      <th title="${esc(lab.metric)} minus built-in, in points"></th>
      ${cats.map(c => `<th>${chip(c)}</th>`).join("")}</tr>
      ${d.songs.map(s => `<tr data-song="${esc(s.song)}" class="${s === song ? "on" : ""}"><td>${esc(s.song)}</td><td>${pct(s.builtin)}</td><td><b>${pct(s.score)}</b></td><td>${delta(s.builtin, s.score)}</td>
        ${cats.map(c => { const x = s.categories[c]; return `<td title="${x ? `${x[0]} pairs ${esc(c)}: together they cost ${x[1].toFixed(2)} of the 100 points (grey)` : ""}">${x ? `${x[0]}${x[1] ? ` <span class="muted">−${x[1].toFixed(1)}</span>` : ""}` : ""}</td>`; }).join("")}</tr>`).join("")}
      ${(d.waiting || []).map(n => `<tr class="waiting"><td>${esc(n)}</td><td colspan="${3 + cats.length}" class="muted">scoring…</td></tr>`).join("")}
      <tr class="mean" title="Plain mean over the songs"><td>mean of ${d.songs.length}${(d.waiting || []).length ? ` (${d.waiting.length} to come)` : ""}</td><td>${pct(mean("builtin"))}</td><td><b>${pct(mean("score"))}</b></td><td>${delta(mean("builtin"), mean("score"))}</td><td colspan="${cats.length}"></td></tr></table>
    <p class="hint">Per category: how many pairs, and the points they cost (grey); all grey points of a song add up to 100 − its score. Hover a heading or a number for what it means.</p>
    <div class="lab-cols">
      <div class="lab-lines"><h4 title="Each chart line: the built-in's loss (grey), yours (bold) in points, and yours by category (bar). Click a line: the table after every stage.">Lines of ${esc(song.song)} <span class="muted">by your loss (built-in grey)</span></h4>
        <table>${lines.slice(0, 80).map(l => `<tr data-line="${l.k}" class="${f && f.line === l.k ? "on" : ""}"><td class="muted">${l.k + 1}</td><td class="w">${esc(l.words)}</td>
          <td class="muted">${l.old === null ? "" : l.old.toFixed(1)}</td><td><b>${l.tot.toFixed(1)}</b></td><td class="lbar">${bar(l)}</td></tr>`).join("")}</table></div>
      ${f ? `<div class="lab-line"><h4>Line ${f.line + 1}: <span class="w">${esc(f.words)}</span></h4>
        <p class="hint">The table after every stage, this line only (chart tokens of the line, ours that end up paired with them). ␣ = a space.</p>
        ${f.stages.map((s, i) => `<details class="stage"${i === f.stages.length - 1 || i === 0 ? " open" : ""}><summary><code>${esc(s.stage)}</code> <span class="muted">${s.kind}, ${s.rows.length} rows</span></summary>${tableHtml(s, col)}</details>`).join("")}
        <div id="lab-printed"></div></div>` : ""}
    </div>`;
  if (d.printed) printed(d.printed, $("#lab-printed"));
  $$("tr[data-song]", el).forEach(tr => tr.onclick = () => { lab.song = tr.dataset.song; lab.line = null; preview(); });
  $$("tr[data-line]", el).forEach(tr => tr.onclick = () => { lab.line = +tr.dataset.line; preview(); });
}
function printed(text, el) {
  if (el) el.insertAdjacentHTML("beforeend", `<h4 class="mt">print() output (the song in view)</h4><pre class="printed">${esc(text)}</pre>`);
}

async function save() {
  if (!dirty()) return;
  try {
    const r = await post("/api/lab/save", {files: lab.files, version: lab.version});
    lab.saved = {...lab.files}; lab.version = r.version; lab.err = null; paint(); state();
    toast("Saved: the measured steps are scored again from what they wrote (no run)");
    await loadSteps();
    const {render} = await import("./pipeline.js"); render();
  } catch (e) { state(e.message); }
}

registerPlace("metrics", () => openLab());
