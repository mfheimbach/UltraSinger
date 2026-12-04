// Metric lab: text metrics (metrics.yaml, evaluation/textmetrics.py) edited and tried live on the stored
// measurements of a step: per song the built-in and the new value, per line both losses, and for one line
// every parse step on both sides and the alignment with its costs. Saving rescores the stored steps.
import {$, $$, esc, get, post, toast} from "./api.js";
import {loadSteps} from "./overrides.js";
import {openSheet} from "./sheet.js";
import {ui} from "./state.js";

const TEXT = ["words", "lyrics", "syllables"];
const OPS = {ok: "right", near: "spelling", changed: "changed", missing: "missing", extra: "extra", merge: "split/merge", split: "split/merge"};
const lab = {text: "", saved: "", version: "", metric: null, step: null, song: null, line: null, data: null, steps: [], custom: null, timer: null};

const metricsIn = text => {                       // the metric names under text: (two-space keys)
  const i = text.search(/^text:\s*$/m); if (i < 0) return [];
  return [...text.slice(i).matchAll(/^ {2}([a-z][a-z0-9_]*):/gm)].map(m => m[1]);
};
const textSteps = () => ((ui.steps && ui.steps.steps) || []).filter(r => TEXT.includes(r.artifact));

export async function openLab(row) {
  try {
    const d = await (await get("/api/lab")).json();
    Object.assign(lab, {text: d.text, saved: d.text, version: d.version, path: d.path, steps: d.steps, custom: d.custom});
  } catch (e) { return toast(e.message); }
  if (!ui.steps) await loadSteps();                  // still loading at start: wait for the measured steps
  const names = metricsIn(lab.text);
  if (!names.includes(lab.metric)) lab.metric = names.includes("words_lenient") ? "words_lenient" : names[0] || null;
  const st = textSteps();
  if (row) lab.step = st.indexOf(row);
  if (lab.step === null || !st[lab.step]) lab.step = st.length ? 0 : null;
  draw(); preview();
}

function draw() {
  const st = textSteps(), names = metricsIn(lab.text);
  openSheet("Metrics", `<div class="lab">
    <div class="lab-left">
      <div class="lab-bar"><b title="${esc(lab.path || "")}">metrics.yaml</b><span class="grow"></span>
        <span id="lab-state" class="muted"></span>
        <button class="quiet" id="lab-revert" ${lab.text === lab.saved ? "disabled" : ""}>Revert</button>
        <button class="go" id="lab-save" ${lab.text === lab.saved ? "disabled" : ""}>Save</button></div>
      <textarea id="lab-text" spellcheck="false" wrap="off">${esc(lab.text)}</textarea>
      <p id="lab-error" class="lab-error" hidden></p>
      <details class="lab-help"><summary>Parse steps (${lab.steps.length})</summary>${lab.steps.map(s => `<div class="lab-step">
        <code>${esc(s.name)}</code>${s.custom ? ` <span class="flag">yours</span>` : ""}
        ${Object.keys(s.params).length ? `<span class="muted">${esc(Object.entries(s.params).map(([k, v]) => `${k}: ${JSON.stringify(v).slice(0, 60)}`).join(", "))}</span>` : ""}
        <p>${esc(s.doc)}</p></div>`).join("")}
        <p class="hint">Score: <code>cost: {changed, missing, extra, near, split_merge}</code>, <code>near_at</code> (edit similarity counting as a spelling variant, 0..1), <code>split_at</code> (how alike two joined words must be to count as one),
        <code>per: chart | longer</code>. A spelling variant costs near × (1 − similarity); split_merge: null switches merging off.</p></details>
      <details class="lab-help"${lab.custom && lab.custom.error ? " open" : ""}><summary>Your steps (Python)</summary>
        <p class="hint"><code>${esc(lab.custom ? lab.custom.path : "")}</code>, local, not in git. Each <code>@step</code> function becomes a parse step.</p>
        <textarea id="lab-custom" spellcheck="false" wrap="off">${esc(lab.custom ? lab.custom.text : "")}</textarea>
        <div class="lab-bar"><span id="custom-state" class="${lab.custom && lab.custom.error ? "lab-error" : "muted"}">${esc(lab.custom && lab.custom.error ? lab.custom.error : lab.custom && lab.custom.exists ? "loaded" : "not saved yet")}</span>
          <span class="grow"></span><button class="quiet" id="custom-save">Save and load</button></div></details>
    </div>
    <div class="lab-right">
      <div class="lab-bar">
        <label>Metric <select id="lab-metric">${names.map(n => `<option${n === lab.metric ? " selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
        <label>on <select id="lab-step">${st.map((r, i) => `<option value="${i}"${i === lab.step ? " selected" : ""}>${esc(r.artifact)} after ${esc(r.step)}</option>`).join("")}</select></label>
      </div>
      <div id="lab-out">${st.length ? `<p class="hint">Scoring…</p>` : `<p class="hint">No measured words, lyrics or syllables in this configuration yet: Measure it first (top right).</p>`}</div>
    </div></div>`, "", true);
  const ta = $("#lab-text");
  ta.oninput = () => { lab.text = ta.value; $("#lab-save").disabled = $("#lab-revert").disabled = lab.text === lab.saved; soon(); };
  ta.onkeydown = e => { if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); save(); } };
  $("#lab-save").onclick = save;
  $("#lab-revert").onclick = () => { lab.text = lab.saved; draw(); preview(); };
  $("#lab-metric").onchange = e => { lab.metric = e.target.value; lab.line = null; preview(); };
  $("#lab-step").onchange = e => { lab.step = +e.target.value; lab.song = null; lab.line = null; preview(); };
  $("#custom-save").onclick = saveCustom;
}

function soon() { clearTimeout(lab.timer); lab.timer = setTimeout(() => {
  const names = metricsIn(lab.text), sel = $("#lab-metric");
  if (sel && names.join() !== [...sel.options].map(o => o.value).join()) {
    if (!names.includes(lab.metric)) lab.metric = names[0] || null;
    sel.innerHTML = names.map(n => `<option${n === lab.metric ? " selected" : ""}>${esc(n)}</option>`).join("");
  }
  preview();
}, 600); }

async function preview() {
  const st = textSteps(), r = st[lab.step];
  if (!r || !lab.metric) return;
  $("#lab-state").textContent = "scoring…";
  let d;
  try {
    d = await post("/api/lab/preview", {text: lab.text, metric: lab.metric, overrides: ui.overrides, pos: r.position, step: r.step, song: lab.song, line: lab.line});
  } catch (e) { $("#lab-state").textContent = ""; return toast(e.message); }
  $("#lab-state").textContent = lab.text === lab.saved ? "saved" : "not saved: tried live";
  const err = $("#lab-error");
  if (d.error) { err.hidden = false; err.textContent = d.error; return; }
  err.hidden = true; lab.data = d; drawOut();
}

const pct = v => v === null || v === undefined ? "–" : (100 * v).toFixed(1);
function drawOut() {
  const d = lab.data, f = d.focus, el = $("#lab-out"); if (!el) return;
  const mean = k => { const v = d.songs.map(s => s[k]).filter(x => x !== null && x !== undefined); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
  const delta = (a, b) => a === null || b === null ? "" : `<span class="delta ${b - a > 5e-4 ? "up" : b - a < -5e-4 ? "down" : ""}">${b - a >= 0 ? "+" : ""}${(100 * (b - a)).toFixed(1)}</span>`;
  const song = d.songs.find(s => s.song === (f && f.song)) || d.songs[0];
  const lines = [...song.lines].map(l => ({...l, tot: Object.values(l.loss).reduce((a, b) => a + b, 0)})).sort((a, b) => b.tot - a.tot);
  const bar = l => Object.entries(l.loss).filter(([, v]) => v > 0).map(([k, v]) => `<i class="op-${k}" style="width:${Math.max(2, v * 40)}px" title="${esc(OPS[k] || k)} ${v.toFixed(2)}"></i>`).join("");
  el.innerHTML = `
    <table class="lab-songs"><tr><th>song</th><th title="${esc(d.builtin_name)}">built-in</th><th>${esc(lab.metric)}</th><th></th><th>spelling</th><th>split/merge</th><th>changed</th><th>missing</th><th>extra</th></tr>
      ${d.songs.map(s => `<tr data-song="${esc(s.song)}" class="${s === song ? "on" : ""}"><td>${esc(s.song)}</td><td>${pct(s.builtin)}</td><td><b>${pct(s.score)}</b></td><td>${delta(s.builtin, s.score)}</td>
        <td>${s.counts.near}</td><td>${s.counts.merge + s.counts.split}</td><td>${s.counts.changed}</td><td>${s.counts.missing}</td><td>${s.counts.extra}</td></tr>`).join("")}
      <tr class="mean"><td>mean of ${d.songs.length}</td><td>${pct(mean("builtin"))}</td><td><b>${pct(mean("score"))}</b></td><td>${delta(mean("builtin"), mean("score"))}</td><td colspan="5"></td></tr></table>
    <div class="lab-cols">
      <div class="lab-lines"><h4>Lines of ${esc(song.song)} <span class="muted">by loss (points)</span></h4>
        <table>${lines.slice(0, 60).map(l => `<tr data-line="${l.k}" class="${f && f.line === l.k ? "on" : ""}"><td class="muted">${l.k + 1}</td><td class="w">${esc(l.words)}</td>
          <td class="muted" title="built-in loss">${l.old === null ? "" : l.old.toFixed(1)}</td><td><b>${l.tot.toFixed(1)}</b></td><td class="lbar">${bar(l)}</td></tr>`).join("")}</table></div>
      ${f ? `<div class="lab-line"><h4>Line ${f.line + 1}: <span class="w">${esc(f.words)}</span></h4>
        <div class="lab-align">${f.align.map(a => `<span class="al op-${a.op}" title="${esc(OPS[a.op])}${a.cost ? `, cost ${a.cost}` : ""}">
          <b>${esc(a.chart || "·")}</b><i>${esc(a.ours || "·")}</i>${a.cost ? `<em>${a.cost}</em>` : ""}</span>`).join("")}</div>
        <p class="hint">Upper: the chart's word, lower: ours, the number its cost.</p>
        <table class="lab-stages"><tr><th>after</th><th>chart</th><th>ours${f.timed ? " (in the line's time)" : " (no times: see the alignment)"}</th></tr>
          ${f.stages.map(s => `<tr><td><code>${esc(s.step)}</code></td><td>${s.chart.map(t => `<span class="tk">${esc(t[0])}</span>`).join("")}</td>
            <td>${s.ours.map(t => `<span class="tk">${esc(t[0])}</span>`).join("")}</td></tr>`).join("")}</table></div>` : ""}
    </div>`;
  $$("tr[data-song]", el).forEach(tr => tr.onclick = () => { lab.song = tr.dataset.song; lab.line = null; preview(); });
  $$("tr[data-line]", el).forEach(tr => tr.onclick = () => { lab.line = +tr.dataset.line; preview(); });
}

async function save() {
  if (lab.text === lab.saved) return;
  try {
    const r = await post("/api/lab/save", {text: lab.text, version: lab.version});
    lab.saved = lab.text; lab.version = r.version;
    $("#lab-save").disabled = $("#lab-revert").disabled = true; $("#lab-state").textContent = "saved";
    toast("Saved: the stored steps are scored again (no run)");
    await loadSteps();
    const {render} = await import("./pipeline.js"); render();
  } catch (e) { const err = $("#lab-error"); err.hidden = false; err.textContent = e.message; }
}

async function saveCustom() {
  try {
    const r = await post("/api/lab/custom", {text: $("#lab-custom").value});
    lab.custom = {...lab.custom, text: $("#lab-custom").value, error: r.error, exists: true}; lab.steps = r.steps;
    draw(); preview();
    toast(r.error ? "Your steps have an error" : "Your steps are loaded");
  } catch (e) { toast(e.message); }
}

$("#open-lab").onclick = () => openLab();
