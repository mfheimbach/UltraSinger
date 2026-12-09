// The configuration (nothing selected): its changes (overrides), its lines (evaluation/review.py), recent results;
// the modules to add (registered stages not in the pipeline, under the chain). Measuring lives in measure.js.
import {$, $$, allMetrics, esc, finalSteps, fmtci, fmtd, fmtv, post, toast, tone, when} from "./api.js";
import {refresh} from "./main.js";
import {baseOverrides, loadLayout, sameSet} from "./overrides.js";
import {fits, pointerDown} from "./pipeline.js";
import {ART, openLines, openResult, openResults, openStepReport} from "./sheet.js";
import {renderGroup, renderStep} from "./stage.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- inspector
export const running = () => !!S.run.active;
export function sizes(planN) { return [...S.plan.songs_choices.map(n => [String(n), String(n)]), ["", `all ${planN ?? ""}`.trim()]]; }
export function seg(name, choices, value) {
  return `<span class="seg" data-seg="${name}">${choices.map(([v, t]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${String(v) === String(value)}">${esc(t)}</button>`).join("")}</span>`;
}
export function bindSeg(el, onPick) { $$("button", el).forEach(b => b.onclick = () => { onPick(b.dataset.v); }); }
export function resultRows(rows) {
  return rows.length ? `<ul class="list">${rows.map(r => `<li data-path="${esc(r.path)}"><span class="tag">${esc(r.kind)}</span>
    <span class="what" title="${esc(r.name)}">${esc(r.name)}${r.songs ? ` <span class="muted">(${r.songs} songs)</span>` : ""}</span><span class="when">${when(r.time)}</span></li>`).join("")}</ul>`
    : `<p class="hint">Nothing yet.</p>`;
}
export function bindResults(el) { $$("li[data-path]", el).forEach(li => li.onclick = () => openResult(li.dataset.path)); }
export const tok = o => Object.values(o).map(a => `<code>${esc(a)}</code>`).join(", ") || "–";

export function renderInspector() {
  const s = ui.layout.steps.find(x => x.id === ui.sel);
  if (s) return renderStep(s);
  if (ui.selGroup !== null) return renderGroup(ui.layout.groups[ui.selGroup]);
  const el = $("#inspector"), L = ui.layout;
  const changed = !sameSet(ui.overrides, baseOverrides()), name = ui.base ? ui.base.replace("/", " / ") : "config.yaml";
  const recent = S.run.results.slice(0, 5);
  el.innerHTML = `
    <div class="head"><h2>${esc(name)}</h2></div>
    <p class="lead">${L.problems.length ? "This configuration does not run: the steps marked red are missing an input."
      : "Click a step to see what it does to the result, change it, tune it or keep notes on it. Drag a step to move it."}</p>

    <h3>Changes</h3>
    ${ui.overrides.length ? `<div class="chips">${ui.overrides.map((o, i) => `<span class="chip"><code>${esc(o)}</code><button data-i="${i}" title="Remove">×</button></span>`).join("")}</div>`
      : `<p class="hint">None: ${esc(name)} as it is. Moving, switching or swapping a step, or changing a value, adds one here.</p>`}
    ${changed ? `<div class="actions"><button class="quiet" id="reset">Undo all changes</button><span class="hint">Then Measure (top right) to see their effect.</span></div>` : ""}

    <h3>Lines: where each step loses points</h3>
    ${linesBlock()}

    <h3>Recent results</h3>
    <div id="cfg-results">${resultRows(recent)}</div>
    <div class="actions"><button class="quiet" id="all-results">All results</button></div>`;
  $$(".chip button", el).forEach(b => b.onclick = () => { const before = [...ui.overrides]; ui.overrides.splice(+b.dataset.i, 1); loadLayout(before); });
  if ($("#reset", el)) $("#reset", el).onclick = () => { ui.overrides = baseOverrides(); loadLayout(); };
  $$("li[data-line]", el).forEach(li => li.onclick = () => openLines(ui.steps.steps[+li.dataset.line]));
  if ($("#lines-graphs", el)) $("#lines-graphs", el).onclick = openStepReport;
  $("#all-results", el).onclick = openResults;
  bindResults($("#cfg-results", el));
}
function linesBlock() {                              // every measured checkpoint: its lines against the chart, one click
  const st = ui.steps;
  if (!st || !st.songs.length) return `<p class="hint">Every line of the measured songs against the original chart, for each step that writes
    something comparable (words, syllables, pitch, notes, the chart). They come with the measurement: Measure (top right) first.</p>`;
  const finals = finalSteps(ui.layout);
  return `<p class="hint">Every line of the ${st.songs.length} measured songs against the original chart, coloured by the error, and what each step changed.
    <span class="fin">final</span> marks the last step that changes it.</p>
    <ul class="list lines-list">${st.steps.map((r, i) => { const head = st.headline[r.artifact], m = r.metrics[head], e = r.effect;
      const fin = finals[r.artifact] === r.step;
      return `<li data-line="${i}"${fin ? ` class="final"` : ""} title="${esc(allMetrics(r))}"><span class="tag">${esc(ART[r.artifact] || r.artifact)}</span><span class="what">after ${esc(r.step)}${fin ? ` <span class="fin">final</span>` : ""}</span>
        <span class="val">${fmtv(head, m && m.mean)}${e && e.mean !== null ? ` <span class="delta ${tone(e)}">${fmtci(head, e)}</span>` : ""}</span></li>`; }).join("")}</ul>
    <div class="actions"><button class="quiet" id="lines-graphs">Graphs: every step</button></div>`;
}

export function renderPalette() {
  const el = $("#palette"); if (!el || !ui.layout) return;
  const n = ui.layout.modules.length;
  $("#toggle-modules").textContent = ui.modulesOpen ? "Hide the modules" : `Add a module (${n} not in the pipeline)`;
  el.hidden = !ui.modulesOpen && !ui.placing;
  el.innerHTML = ui.layout.modules.map(m => {
    const n = m.gaps ? m.gaps.filter(fits).length : 0;
    return `<li class="module d-${m.domain}${ui.placing === m.use ? " placing" : ""}${n ? "" : " nofit"}" data-use="${esc(m.use)}">
      <span class="name"><i class="dot"></i>${esc(m.use)}</span><span class="flow">${tok(m.inputs)} <span class="to">→</span> ${tok(m.outputs)}</span>
      <span class="fit">${m.why ? esc(m.why) : n ? `fits in ${n} place${n > 1 ? "s" : ""}` : "fits nowhere in this pipeline (an input is missing)"}${
        (S.notes || {})[m.use] ? ` · <span title="${esc(S.notes[m.use])}">notes</span>` : ""}</span></li>`;
  }).join("") || `<li class="hint">Every module is in the pipeline.</li>`;
  $$("li.module", el).forEach(li => li.addEventListener("pointerdown", e => pointerDown(e, {kind: "module", key: li.dataset.use, el: li})));
}

export async function start(body) {
  try { const r = await post("/api/start", body); toast(`Started: us ${r.command.join(" ")}`); await refresh(); }
  catch (e) { toast(e.message); }
}
