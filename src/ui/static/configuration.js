// The configuration (nothing selected): its overrides, review its lines (evaluation/review.py), run it against an
// experiment's reference (evaluation/experiments.py), modules to add (registered stages not in the pipeline).
import {$, $$, esc, fmtd, fmtv, get, post, toast, when} from "./api.js";
import {refresh, reloadPlan} from "./main.js";
import {baseOverrides, loadLayout, sameSet, savedAs} from "./overrides.js";
import {drag, fits, pointerDown, render, select} from "./pipeline.js";
import {openResult, openResults, openStepReport} from "./sheet.js";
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
  const el = $("#inspector"), L = ui.layout, saved = savedAs();
  const exps = Object.entries(S.plan.experiments).filter(([, x]) => x.configs.length && x.reference);
  if (!ui.exp || !exps.some(([e]) => e === ui.exp)) ui.exp = saved && S.plan.experiments[saved[0]].reference ? saved[0] : (exps[0] || [null])[0];
  const exp = S.plan.experiments[ui.exp] || {}, inExp = saved && saved[0] === ui.exp ? saved[1] : null;
  const isRef = inExp && inExp === exp.reference;
  const reviews = S.run.results.filter(r => r.kind === "review");
  el.innerHTML = `
    <div class="head"><h2>${esc(ui.base ? ui.base.replace("/", " / ") : "config.yaml")}</h2></div>
    <p class="hint">${L.problems.length ? "Does not run: fix the steps marked red." : "Runs."} Click a step or a group to change it, or drag it to another place.</p>
    <div class="chips">${ui.overrides.map((o, i) => `<span class="chip"><code>${esc(o)}</code><button data-i="${i}" title="Remove">×</button></span>`).join("")
      || `<span class="muted">No overrides: config.yaml as it is.</span>`}</div>
    ${sameSet(ui.overrides, baseOverrides()) ? "" : `<div class="actions"><button class="quiet" id="reset">Undo all changes</button></div>`}

    <h3>Lines: where it loses points</h3>
    <p class="hint">Every line of 3 train songs (different languages) drawn against the original chart: timing, pitch, text, missed and extra notes, by the note-score terms.</p>
    <div class="actions"><button class="go" id="review" ${L.problems.length ? "disabled" : ""}>Draw the lines</button>
      ${reviews.length ? `<button class="quiet" id="last-review">Open the latest (${when(reviews[0].time)})</button>` : ""}</div>

    <h3>Measure and compare</h3>
    <div class="field"><span>Experiment</span><select id="exp">${exps.map(([e, x]) => `<option value="${esc(e)}"${e === ui.exp ? " selected" : ""}>${esc(e)} (reference: ${esc(x.reference)})</option>`).join("")}</select></div>
    <div class="field"><span>Songs</span>${seg("size", sizes(exp.songs && exp.songs.n), ui.size)}</div>
    ${inExp ? `<div class="field"><span>Saved as</span><span><code>${esc(inExp)}</code></span></div>`
            : `<div class="field"><span>Save as</span><input id="cname" placeholder="name in ${esc(ui.exp)}" pattern="[A-Za-z0-9_.\\-]+"></div>`}
    <label class="switch"><input type="checkbox" id="measure" ${ui.measure ? "checked" : ""}> measure every step against the chart</label>
    <div class="actions"><button class="go" id="run" ${running() || L.problems.length || (isRef && !ui.measure) ? "disabled" : ""}>${isRef ? "Measure the reference" : inExp ? "Run" : "Save and run"}</button>
      <span class="hint">${running() ? "Another run is active." : isRef ? "The reference itself: its steps against the chart." : `With ${esc(exp.reference)} on the same songs; charts computed before are reused.`}</span></div>
    ${stepsBlock()}

    <h3>Add a module</h3>
    <p class="hint">Not in this pipeline yet. Drag one onto the pipeline, or click it and then a mark on the rail. Switched-off steps are in the pipeline, hollow.</p>
    <ul class="palette" id="palette"></ul>

    <h3>Results</h3>
    <div id="cfg-results">${resultRows(S.run.results.filter(r => (r.kind === "experiment" && r.experiment === ui.exp) || r.kind === "review").slice(0, 8))}</div>
    <div class="actions"><button class="quiet" id="all-results">All results</button></div>`;
  $$(".chip button", el).forEach(b => b.onclick = () => { const before = [...ui.overrides]; ui.overrides.splice(+b.dataset.i, 1); loadLayout(before); });
  if ($("#reset", el)) $("#reset", el).onclick = () => { ui.overrides = baseOverrides(); loadLayout(); };
  $("#exp", el).onchange = e => { ui.exp = e.target.value; renderInspector(); };
  bindSeg($("[data-seg=size]", el), v => { ui.size = v; renderInspector(); });
  $("#run", el).onclick = () => runConfiguration(inExp);
  $("#measure", el).onchange = e => { ui.measure = e.target.checked; renderInspector(); };
  if ($("#step-report", el)) $("#step-report", el).onclick = openStepReport;
  $("#review", el).onclick = async () => { ui.awaitReview = Date.now() / 1000; await start({cmd: "review", overrides: ui.overrides}); };
  if ($("#last-review", el)) $("#last-review", el).onclick = () => openResult(reviews[0].path);
  $("#all-results", el).onclick = openResults;
  bindResults($("#cfg-results", el));
  renderPalette();
}
export function renderPalette() {
  const el = $("#palette"); if (!el) return;
  el.innerHTML = ui.layout.modules.map(m => {
    const n = m.gaps ? m.gaps.filter(fits).length : 0;
    return `<li class="module d-${m.domain}${ui.placing === m.use ? " placing" : ""}${n ? "" : " nofit"}" data-use="${esc(m.use)}">
      <span class="name"><i class="dot"></i>${esc(m.use)}</span><span class="flow">${tok(m.inputs)} <span class="to">→</span> ${tok(m.outputs)}</span>
      <span class="fit">${m.why ? esc(m.why) : n ? `fits in ${n} place${n > 1 ? "s" : ""}` : "fits nowhere in this pipeline (an input is missing)"}</span></li>`;
  }).join("") || `<li class="hint">Every module is in the pipeline.</li>`;
  $$("li.module", el).forEach(li => li.addEventListener("pointerdown", e => pointerDown(e, {kind: "module", key: li.dataset.use, el: li})));
}

function stepsBlock() {                             // what the measured steps say, in one line, and the report
  const st = ui.steps;
  if (!st || !st.songs.length) return `<p class="hint">Not measured step by step yet: tick "measure every step" and run (3 songs first).</p>`;
  const fin = [...st.steps].reverse().find(r => r.artifact === "file.txt");
  const best = st.steps.filter(r => r.effect && r.effect.mean !== null).sort((a, b) => b.effect.mean - a.effect.mean);
  const top = best[0], low = best[best.length - 1];
  return `<p class="hint">Measured on ${st.songs.length} song${st.songs.length > 1 ? "s" : ""}${fin ? `: note score <b>${fmtv("note_score", fin.metrics.note_score && fin.metrics.note_score.mean)}</b>` : ""}.
      ${top && top.effect.mean > 0 ? `Most gained: ${esc(top.step)} (${fmtd(top.effect.metric, top.effect.mean)}).` : ""}
      ${low && low.effect.mean < 0 ? `Most lost: ${esc(low.step)} (${fmtd(low.effect.metric, low.effect.mean)}).` : ""}</p>
    <div class="actions"><button class="quiet" id="step-report">Step by step</button></div>`;
}

export async function runConfiguration(inExp) {
  let name = inExp;
  if (!name) {
    name = ($("#cname").value || "").trim();
    if (!/^[A-Za-z0-9_.\-]+$/.test(name)) { $("#cname").focus(); return toast("Name the configuration first (letters, digits, _ - .)"); }
    try {
      const t = await (await get("/api/plan/text")).json();
      const added = await post("/api/plan/add", {text: t.text, experiment: ui.exp, name, overrides: ui.overrides});
      await post("/api/plan/save", {text: added.text, version: t.version});
      await reloadPlan(); ui.base = `${ui.exp}/${name}`;
    } catch (e) { return toast(e.message); }
  }
  await start({cmd: "exp", name: ui.exp, configs: [name], songs: ui.size, steps: ui.measure});
  render();
}


export async function start(body) {
  try { const r = await post("/api/start", body); toast(`Started: us ${r.command.join(" ")}`); await refresh(); }
  catch (e) { toast(e.message); }
}
