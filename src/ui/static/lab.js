// Metrics: text_metrics.py (your @metric functions: what counts as changed, missing, extra or any category
// you name, and its cost) on the left half, live results on the stored measurements on the right.
// Saving rescores the measured steps from what they wrote (no run).
import {$, $$, esc, get, post, toast} from "./api.js";
import {loadSteps} from "./overrides.js";
import {ui} from "./state.js";

const TEXT = ["words", "lyrics", "syllables"];
const PALETTE = ["#f2a600", "#ee7fac", "#6a4ce2", "#257de0", "#f47230", "#00b894"];   // lines.py CAT_COLOURS, in turn
const lab = {text: "", saved: "", version: "", metric: null, step: null, song: null, line: null, data: null,
             helpers: [], timer: null, err: null, open: false, seq: 0};

const metricsIn = text => [...text.matchAll(/@metric\b[^\n]*\n(?:\s*@[^\n]*\n)*\s*def\s+([A-Za-z_]\w*)/g)].map(m => m[1]);
const textSteps = () => ((ui.steps && ui.steps.steps) || []).filter(r => TEXT.includes(r.artifact));

// ------------------------------------------------------------------ the editor: highlighted Python, line numbers, errors
const KW = new Set("def return if elif else for while in not and or is None True False lambda import from as with try except raise pass break continue class yield global nonlocal assert del".split(" "));
const FN = new Set("judge metric words normalize similarity same gap overlap pair_in_order pair_by_time".split(" "));
const TOKEN = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|#[^\n]*|@\w+|\b\d+(?:\.\d+)?\b|\b[A-Za-z_]\w*\b)/g;
function highlight(src) {
  let out = "", last = 0;
  for (const m of src.matchAll(TOKEN)) {
    out += esc(src.slice(last, m.index));
    const t = m[0], cls = t[0] === "#" ? "c" : /^['"]/.test(t) ? "s" : t[0] === "@" ? "d" : /^\d/.test(t) ? "n"
      : KW.has(t) ? "k" : FN.has(t) ? "f" : "";
    out += cls ? `<span class="h${cls}">${esc(t)}</span>` : esc(t);
    last = m.index + t.length;
  }
  return out + esc(src.slice(last)) + "\n";
}
const LINE = 19, PADT = 10;                           // style.css: .ed line-height and top padding
function paint() {
  const ta = $("#ed-text"); if (!ta) return;
  $("#ed-hl").innerHTML = highlight(ta.value);
  const n = ta.value.split("\n").length, bad = lab.err && lab.err.line;
  $("#ed-gutter").innerHTML = Array.from({length: n}, (_, i) => `<div class="${i + 1 === bad ? "bad" : ""}">${i + 1}</div>`).join("");
  const mark = $("#ed-mark");
  if (bad) { mark.hidden = false; mark.style.top = `${(bad - 1) * LINE + PADT}px`; } else mark.hidden = true;
  sync();
}
function sync() {
  const ta = $("#ed-text"); if (!ta) return;
  const top = ta.scrollTop, left = ta.scrollLeft;
  $("#ed-hl").style.transform = `translate(${-left}px, ${-top}px)`;
  $("#ed-gutter").style.transform = `translateY(${-top}px)`;
  $("#ed-mark").style.transform = `translateY(${-top}px)`;
}
function keys(e) {
  const ta = e.target;
  if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); return save(); }
  if (e.key === "Tab") {                            // indent / dedent by four spaces
    e.preventDefault();
    const {selectionStart: a, selectionEnd: b, value: v} = ta;
    if (a === b && !e.shiftKey) ta.setRangeText("    ", a, b, "end");
    else {
      const s0 = v.lastIndexOf("\n", a - 1) + 1;
      const done = v.slice(s0, b).split("\n").map(l => e.shiftKey ? l.replace(/^ {1,4}/, "") : "    " + l).join("\n");
      ta.setRangeText(done, s0, b, "select");
    }
    return changed();
  }
  if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey) {   // keep the indent, one more after a colon
    e.preventDefault();
    const {selectionStart: a, value: v} = ta, cur = v.slice(v.lastIndexOf("\n", a - 1) + 1, a);
    ta.setRangeText("\n" + cur.match(/^\s*/)[0] + (/:\s*$/.test(cur) ? "    " : ""), a, ta.selectionEnd, "end");
    return changed();
  }
}
function changed() {
  lab.text = $("#ed-text").value; paint(); state();
  clearTimeout(lab.timer); lab.timer = setTimeout(() => { refreshMetrics(); preview(); }, 450);
}
function state(msg) {
  const el = $("#ed-state"); if (!el) return;
  const dirty = lab.text !== lab.saved;
  el.textContent = msg || (lab.err ? `${lab.err.line ? `line ${lab.err.line}: ` : ""}${lab.err.error}` : dirty ? "not saved: results are live" : "saved");
  el.className = msg || lab.err ? "bad" : dirty ? "dirty" : "";
  $("#ed-save").disabled = !dirty; $("#ed-revert").disabled = !dirty;
}

// ------------------------------------------------------------------ the view
export async function openLab(row) {
  let d;
  try { d = await (await get("/api/lab")).json(); } catch (e) { return toast(e.message); }
  Object.assign(lab, {text: d.text, saved: d.exists ? d.text : "", version: d.version, path: d.path, helpers: d.helpers, err: d.error});
  if (!ui.steps) await loadSteps();
  const names = metricsIn(lab.text), st = textSteps();
  if (!names.includes(lab.metric)) lab.metric = names[0] || null;
  if (row) lab.step = st.indexOf(row);
  if (lab.step === null || lab.step < 0 || !st[lab.step]) lab.step = st.length ? 0 : null;
  draw(); preview();
}

function draw() {
  let v = $("#lab-view");
  if (!v) { v = document.createElement("div"); v.id = "lab-view"; document.body.appendChild(v); }
  if (!lab.open) { history.pushState({lab: true}, ""); lab.open = true; }
  const st = textSteps(), names = metricsIn(lab.text);
  v.innerHTML = `
    <section class="lab-ed">
      <header><b title="${esc(lab.path || "")}">text_metrics.py</b><span id="ed-state"></span><span class="grow"></span>
        <button class="quiet" id="ed-help">Helpers</button>
        <button class="quiet" id="ed-revert">Revert</button><button class="go" id="ed-save">Save</button></header>
      <div class="ed"><div class="ed-gutter-wrap"><div id="ed-gutter"></div></div>
        <div class="ed-body"><div id="ed-mark" hidden></div><pre id="ed-hl" aria-hidden="true"></pre>
          <textarea id="ed-text" spellcheck="false" wrap="off" autocapitalize="off" autocomplete="off" aria-label="text_metrics.py"></textarea></div></div>
      <div id="ed-ref" hidden>${lab.helpers.map(h => `<div class="ref"><code>${esc(h.name)}${esc(h.sig)}</code><p>${esc(h.doc)}</p></div>`).join("")}</div>
    </section>
    <section class="lab-res">
      <header>
        <label>Metric <select id="lab-metric">${names.map(n => `<option${n === lab.metric ? " selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
        <label>on <select id="lab-step">${st.map((r, i) => `<option value="${i}"${i === lab.step ? " selected" : ""}>${esc(r.artifact)} after ${esc(r.step)}</option>`).join("")}</select></label>
        <span class="grow"></span><button class="quiet" id="lab-close">Close</button></header>
      <div id="lab-out">${st.length ? `<p class="hint">Scoring…</p>` : `<p class="hint">No measured words, lyrics or syllables in this configuration yet: Measure it first.</p>`}</div>
    </section>`;
  const ta = $("#ed-text");
  ta.value = lab.text;
  ta.addEventListener("input", changed);
  ta.addEventListener("keydown", keys);
  ta.addEventListener("scroll", sync);
  $("#ed-save").onclick = save;
  $("#ed-revert").onclick = () => { ta.value = lab.saved; changed(); };
  $("#ed-help").onclick = () => { $("#ed-ref").hidden = !$("#ed-ref").hidden; };
  $("#lab-metric").onchange = e => { lab.metric = e.target.value; lab.line = null; preview(); };
  $("#lab-step").onchange = e => { lab.step = +e.target.value; lab.song = null; lab.line = null; preview(); };
  $("#lab-close").onclick = close;
  paint(); state(); ta.focus();
}

function close() {
  if (lab.text !== lab.saved && !confirm("Close without saving? The edits are lost.")) return;
  const v = $("#lab-view"); if (v) v.remove();
  if (lab.open) { lab.open = false; history.back(); }
}
window.addEventListener("popstate", () => {
  if (!lab.open) return;
  if (lab.text !== lab.saved && !confirm("Close without saving? The edits are lost.")) { history.pushState({lab: true}, ""); return; }
  lab.open = false; const v = $("#lab-view"); if (v) v.remove();
});

function refreshMetrics() {
  const names = metricsIn(lab.text), sel = $("#lab-metric");
  if (!sel || names.join() === [...sel.options].map(o => o.value).join()) return;
  if (!names.includes(lab.metric)) lab.metric = names[0] || null;
  sel.innerHTML = names.map(n => `<option${n === lab.metric ? " selected" : ""}>${esc(n)}</option>`).join("");
}

async function preview() {
  const r = textSteps()[lab.step];
  if (!r || !lab.metric) return;
  const seq = ++lab.seq;
  let d;
  try {
    d = await post("/api/lab/preview", {text: lab.text, metric: lab.metric, overrides: ui.overrides, pos: r.position, step: r.step, song: lab.song, line: lab.line});
  } catch (e) { return state(e.message); }
  if (seq !== lab.seq) return;                       // a newer edit is on its way
  lab.err = d.error ? {error: d.error, line: d.line} : null;
  paint(); state();
  if (d.error) { if (d.printed) printed(d.printed); return; }
  lab.data = d; results();
}

const pct = v => v === null || v === undefined ? "–" : (100 * v).toFixed(1);
function colours(d) {                                // categories with a cost, sorted: the same colours as the lines view
  const cats = [...new Set(d.songs.flatMap(s => Object.entries(s.categories).filter(([, x]) => x[1] > 0).map(([c]) => c)))].sort();
  return Object.fromEntries(cats.map((c, i) => [c, PALETTE[i % PALETTE.length]]));
}
function results() {
  const d = lab.data, f = d.focus, el = $("#lab-out"); if (!el) return;
  const col = colours(d), cats = [...new Set(d.songs.flatMap(s => Object.keys(s.categories)))].sort((a, b) => (a in col) - (b in col) || a.localeCompare(b));
  const mean = k => { const v = d.songs.map(s => s[k]).filter(x => x !== null && x !== undefined); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
  const delta = (a, b) => a === null || b === null ? "" : `<span class="delta ${b - a > 5e-4 ? "up" : b - a < -5e-4 ? "down" : ""}">${b - a >= 0 ? "+" : ""}${(100 * (b - a)).toFixed(1)}</span>`;
  const chip = c => `<span class="cat" style="--c:${col[c] || "#8a8f98"}">${esc(c)}</span>`;
  const song = d.songs.find(s => s.song === (f && f.song)) || d.songs[0];
  const lines = song.lines.map(l => ({...l, tot: Object.values(l.loss).reduce((a, b) => a + b, 0)})).sort((a, b) => b.tot - a.tot);
  const bar = l => Object.entries(l.loss).filter(([, v]) => v > 0).map(([c, v]) => `<i style="width:${Math.max(2, v * 40)}px;background:${col[c] || "#8a8f98"}" title="${esc(c)} ${v.toFixed(2)}"></i>`).join("");
  el.innerHTML = `
    <table class="lab-songs"><tr><th>song</th><th title="${esc(d.builtin_name)}">built-in</th><th>${esc(lab.metric)}</th><th></th>
      ${cats.map(c => `<th>${chip(c)}</th>`).join("")}</tr>
      ${d.songs.map(s => `<tr data-song="${esc(s.song)}" class="${s === song ? "on" : ""}"><td>${esc(s.song)}</td><td>${pct(s.builtin)}</td><td><b>${pct(s.score)}</b></td><td>${delta(s.builtin, s.score)}</td>
        ${cats.map(c => { const x = s.categories[c]; return `<td title="${x ? `${x[0]} judged, ${x[1]} points` : ""}">${x ? `${x[0]}${x[1] ? ` <span class="muted">−${x[1].toFixed(1)}</span>` : ""}` : ""}</td>`; }).join("")}</tr>`).join("")}
      <tr class="mean"><td>mean of ${d.songs.length}</td><td>${pct(mean("builtin"))}</td><td><b>${pct(mean("score"))}</b></td><td>${delta(mean("builtin"), mean("score"))}</td><td colspan="${cats.length}"></td></tr></table>
    <p class="hint">Per category: how many judgements, and the points they cost.</p>
    <div class="lab-cols">
      <div class="lab-lines"><h4>Lines of ${esc(song.song)} <span class="muted">by your loss (points; built-in grey)</span></h4>
        <table>${lines.slice(0, 80).map(l => `<tr data-line="${l.k}" class="${f && f.line === l.k ? "on" : ""}"><td class="muted">${l.k + 1}</td><td class="w">${esc(l.words)}</td>
          <td class="muted">${l.old === null ? "" : l.old.toFixed(1)}</td><td><b>${l.tot.toFixed(1)}</b></td><td class="lbar">${bar(l)}</td></tr>`).join("")}</table></div>
      ${f ? `<div class="lab-line"><h4>Line ${f.line + 1}: <span class="w">${esc(f.words)}</span></h4>
        <table class="lab-j"><tr><th>category</th><th>chart</th><th>ours</th><th>cost</th><th>points</th><th>note</th></tr>
          ${f.judgements.map(j => `<tr><td>${chip(j.category)}</td><td>${esc(j.chart)}</td><td>${esc(j.ours)}</td><td>${j.cost}</td><td>${j.points}</td><td class="muted">${esc(j.note)}</td></tr>`).join("") || `<tr><td colspan="6" class="hint">No judgements on this line.</td></tr>`}</table>
        <h4 class="mt">What your function got <span class="muted">(this line, as written; hover for the start)</span></h4>
        <p class="tokline"><span class="muted">chart</span>${f.chart_in.map(t => `<span class="tk" title="${t[1]} s">${esc(t[0]).replace(/ /g, "␣")}</span>`).join("")}</p>
        <p class="tokline"><span class="muted">ours</span>${f.timed ? f.ours_in.map(t => `<span class="tk" title="${t[1]} s">${esc(t[0]).replace(/ /g, "␣")}</span>`).join("") || `<i class="muted">nothing in this line's time</i>` : `<i class="muted">no times (found lyrics): see the judgements</i>`}</p>
        <div id="lab-printed"></div></div>` : ""}
    </div>`;
  if (d.printed) printed(d.printed);
  $$("tr[data-song]", el).forEach(tr => tr.onclick = () => { lab.song = tr.dataset.song; lab.line = null; preview(); });
  $$("tr[data-line]", el).forEach(tr => tr.onclick = () => { lab.line = +tr.dataset.line; preview(); });
}
function printed(text) {
  const el = $("#lab-printed") || $("#lab-out"); if (!el) return;
  el.insertAdjacentHTML("beforeend", `<h4 class="mt">print() output (the song in view)</h4><pre class="printed">${esc(text)}</pre>`);
}

async function save() {
  if (lab.text === lab.saved) return;
  try {
    const r = await post("/api/lab/save", {text: lab.text, version: lab.version});
    lab.saved = lab.text; lab.version = r.version; lab.err = null; paint(); state();
    toast("Saved: the measured steps are scored again from what they wrote (no run)");
    await loadSteps();
    const {render} = await import("./pipeline.js"); render();
  } catch (e) { state(e.message); }
}

$("#open-lab").onclick = () => openLab();
