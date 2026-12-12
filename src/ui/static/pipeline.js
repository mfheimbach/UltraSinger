// The pipeline (pipeline/core.py: Pipeline.layout): the chain of steps in their domain colours, family groups,
// placing a step, a group or a module (drag or click), the places where it fits.
import {$, $$, allMetrics, esc, finalSteps, fmtci, fmtd, fmtv, noiseNote, toast, tone} from "./api.js";
import {renderInspector, renderPalette} from "./configuration.js";
import {renderCTA, renderScoreboard} from "./measure.js";
import {baseOverrides, loadLayout, overrideFor, sameSet, setOverride, setOverrides, slotOf} from "./overrides.js";
import {openLines} from "./sheet.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- render
export function render() { renderHeader(); renderCTA(); renderScoreboard(); renderChain(); renderInspector(); }

export function renderHeader() {
  const opts = [["", "config.yaml"]];
  for (const [e, x] of Object.entries(S.plan.experiments)) for (const c of x.configs) opts.push([`${e}/${c}`, `${e} / ${c}`]);
  $("#base").innerHTML = opts.map(([v, t]) => `<option value="${esc(v)}"${v === ui.base ? " selected" : ""}>${esc(t)}</option>`).join("");
  const n = ui.overrides.length, changed = !sameSet(ui.overrides, baseOverrides());
  $("#changes").textContent = changed ? `${n} override${n === 1 ? "" : "s"}, changed` : n ? `${n} override${n === 1 ? "" : "s"}` : "";
}
$("#base").onchange = e => { ui.base = e.target.value; ui.overrides = baseOverrides(); ui.sel = null; ui.selGroup = null; loadLayout(); };

// what is being placed: the selected step, the selected group, or a module from the palette
export function mover() {
  const L = ui.layout;
  if (ui.placing) { const m = L.modules.find(x => x.use === ui.placing); return m && m.gaps ? {kind: "module", key: m.use, gaps: m.gaps, rest: L.order, own: null} : null; }
  if (!ui.showPlaces) return null;                  // places show while dragging, or when asked for (a step's Settings)
  if (ui.selGroup !== null) { const g = L.groups[ui.selGroup]; if (!g || !g.gaps) return null;
    return {kind: "group", key: ui.selGroup, gaps: g.gaps, rest: L.order.filter(id => !g.members.includes(id)), own: ui.selGroup}; }
  const s = L.steps.find(x => x.id === ui.sel && x.enabled);
  return s ? {kind: "step", key: s.id, gaps: s.gaps, rest: L.order.filter(id => id !== s.id), own: s.group} : null;
}
export const fits = g => g.status === "ok" || g.status === "unused";
// what a step works on: its stage's package (pipeline/stages/<domain>/), from the server

export function renderChain() {
  const L = ui.layout, mv = mover();
  $("#alerts").innerHTML = (L.problems.length ? `<div class="alert bad"><b>Does not run.</b><ul>${L.problems.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : "")
    + (L.notes.length ? `<div class="alert warn"><b>No effect.</b><ul>${L.notes.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : "")
    + (ui.steps && ui.steps.rescoring ? `<div class="alert"><b>Scoring the measured steps again</b> for the changed metrics, from what they wrote (no run): ${ui.steps.rescoring.done} of ${ui.steps.rescoring.total} songs done. The values fill in as songs finish.</div>` : "");
  // the range: steps next to a place where the mover fits are tinted, the rest steps back
  const near = {};
  const groupOf = id => (L.steps.find(s => s.id === id) || {}).group;
  if (mv) mv.gaps.forEach((g, k) => { if (!fits(g)) return;      // (not into another group: its edge is the place)
    for (const id of [mv.rest[k - 1], mv.rest[k]]) {
      const og = groupOf(id);
      if (id && (og === null || og === undefined || og === mv.own) && near[id] !== "ok") near[id] = g.status;
    } });
  const tok = o => Object.values(o).map(a => `<span class="tok">${esc(a)}</span>`).join(", ");
  const moving = id => mv && ((mv.kind === "step" && mv.key === id) || (mv.kind === "group" && L.groups[mv.key].members.includes(id)));
  const CK = L.checkpoints, ckOn = ui.checkpoints;
  const selCk = ui.sel && CK.steps[ui.sel];
  const withSel = new Set(selCk && selCk.mode === "together" ? selCk.via.map(v => v.step) : []);
  const measuredAt = id => !!(ui.steps && ui.steps.steps.some(r => r.step === id));   // values for this configuration
  const finals = finalSteps(L);                      // per checkpoint kind: the step after which it is final
  const ckPill = s => {                              // where the step's result meets the chart, or where its effect first does
    const c = CK.steps[s.id]; if (!ckOn || !c || !s.enabled) return "";
    if (c.mode === "alone") return c.direct.map(a => {   // one per kind it writes (notes.merge: notes and syllables)
      const r = ui.steps ? ui.steps.steps.find(x => x.step === s.id && x.artifact === a) : null;
      const head = r && ui.steps.headline[a], h = r && r.metrics[head];
      const fin = finals[a] === s.id, compare = esc((CK.markers.find(m => m.artifact === a) || {}).compare || a);
      const finNote = fin ? ` ${esc(a)} is final here: no later step changes it.` : "";
      const finTag = fin ? `<span class="fin">final</span>` : "";
      if (!h) return `<span class="ckpill${fin ? " final" : ""}" title="${compare} (not measured for this configuration yet: Measure, top right).${finNote}">${esc(a)} –${finTag}</span>`;
      const e = r.effect, d = e && e.mean;
      const tn = tone(e) ? " " + tone(e) : "";
      return `<span class="ckpill measured${tn}${fin ? " final" : ""}" data-line="${ui.steps.steps.indexOf(r)}" title="${compare}: ${esc(head)} over ${ui.steps.songs.length} songs${e ? `; ${fmtci(head, e)}, ${e.better} better, ${e.worse} worse than after ${esc(e.before_step)}${esc(noiseNote(e))}` : ""}.${finNote}\n\n${esc(allMetrics(r))}\n\nClick: its lines against the chart">`
        + `${esc(a)} <b>${fmtv(head, h.mean)}</b>${e ? ` <span class="d">${fmtd(head, d)}</span>` : ""}${finTag}</span>`;
    }).join("");
    if (c.mode === "together") return `<span class="ckpill joint" title="Nothing it writes is compared to the chart; its effect shows first at: ${esc(c.via.map(v => `${v.artifact} after ${v.step}`).join(", "))}. Explore it together with those steps.">explore with ${c.via.length}</span>`;
    return `<span class="ckpill unseen" title="Nothing it writes reaches a comparison with the chart">never compared</span>`;
  };
  const ckClass = s => { const c = CK.steps[s.id]; if (!ckOn || !c || !s.enabled) return "";
    return ` ck-${c.mode}${c.mode === "alone" && measuredAt(s.id) ? " ck-measured" : ""}${withSel.has(s.id) ? " ck-with" : ""}`; };
  const row = s => {
    const set = ui.overrides.some(o => slotOf(o)[0] === s.id);
    const range = !mv ? "" : moving(s.id) ? " moving" : near[s.id] ? ` near ${near[s.id]}` : " far";
    return `<li class="step d-${s.domain}${ckClass(s)}${s.enabled ? "" : " off"}${s.id === ui.sel ? " sel" : ""}${s.problems.length ? " bad" : ""}${range}" data-id="${esc(s.id)}">
      <span class="node"></span>
      <span class="name">${s.title ? `${esc(s.title)} <span class="sid">${esc(s.id)}</span>` : esc(s.id)}${s.use !== s.id ? ` <span class="swap">${esc(s.use)}</span>` : ""}</span>
      <span class="flow">${s.problems.length ? `<span class="tag bad">input missing</span>` : ""}${s.notes.length ? `<span class="tag warn">no effect</span>` : ""}
        ${overrideFor(s.id, "insert") ? `<span class="tag set">added</span>` : set ? `<span class="tag set">changed</span>` : ""}${s.enabled ? "" : `<span class="tag">off</span>`}
        ${(S.notes || {})[s.use] ? `<span class="memo" title="Notes on ${esc(s.use)}:\n${esc((S.notes[s.use] || "").slice(0, 400))}" aria-label="has notes"><i></i><i></i><i></i></span>` : ""}
        ${ui.dataflow ? `<span class="dflow">${tok(s.inputs) || "<span class='tok'>–</span>"}<span class="to">→</span>${tok(s.outputs)}</span>` : ""}</span>
      <span class="score">${ckPill(s)}</span></li>`;
  };
  let html = "", i = 0;
  while (i < L.steps.length) {
    const s = L.steps[i];
    if (s.group === null || s.group === undefined) { html += row(s); i++; continue; }
    const g = L.groups[s.group], members = L.steps.slice(i, i + g.members.length);
    html += `<li class="group d-${g.domain}${ui.selGroup === s.group ? " sel" : ""}${mv && mv.kind === "group" && mv.key === s.group ? " moving" : ""}" data-g="${s.group}">
      <div class="ghead" title="Drag to move the ${esc(g.family)} steps together"><span class="grip"></span><span>${esc(g.family)}</span>
        <span class="muted">${members.length} steps</span></div>
      <ol>${members.map(row).join("")}</ol></li>`;
    i += g.members.length;
  }
  $("#chain").innerHTML = html;
  $("#chain").classList.toggle("placing", !!mv);
  $("#domains").innerHTML = L.domains.map(d => `<span class="d-${d}"><i></i>${d}</span>`).join("");
  $("#ck-legend").hidden = !ckOn;
  $("#ck-legend").innerHTML = `<span><i class="ckd"></i>result comparable to the chart: tune alone</span>
    <span><i class="ckd measured"></i>measured for this configuration</span>
    <span><i class="ckj"></i>seen only further on: explore with those steps (grid)</span>
    <span><span class="fin">final</span> the last step that changes it</span>`;
  $("#toggle-ck").checked = ckOn; $("#toggle-flow").checked = !!ui.dataflow;
  renderPalette();
  $$("#chain .step").forEach(li => li.addEventListener("pointerdown", e => {
    const pill = e.target.closest(".ckpill[data-line]");           // a measured value: its lines against the chart
    if (pill && e.button === 0) { e.preventDefault(); openLines(ui.steps.steps[+pill.dataset.line]); return; }
    pointerDown(e, {kind: "step", key: li.dataset.id, el: li});
  }));
  $$("#chain .ghead").forEach(h => h.addEventListener("pointerdown", e => pointerDown(e, {kind: "group", key: +h.parentElement.dataset.g, el: h.parentElement})));
  placeSlots();
}

// gap k sits right before mv.rest[k] (the last one after all); before or after another group: at its edge
export function slotGeometry(mv = mover()) {
  if (!mv) return [];
  const L = ui.layout, wrap = $(".chain-wrap").getBoundingClientRect(), R = mv.rest;
  const groupOf = id => (L.steps.find(s => s.id === id) || {}).group;
  const rowEl = id => $(`#chain .step[data-id="${CSS.escape(id)}"]`);
  const edge = (id, top) => {
    const g = groupOf(id), el = rowEl(id);
    if (g !== null && g !== undefined && g !== mv.own) {
      const on = L.order.filter(x => L.groups[g].members.includes(x));
      if ((top && on[0] === id) || (!top && on[on.length - 1] === id)) { const r = el.closest(".group").getBoundingClientRect(); return top ? r.top : r.bottom; }
    }
    const r = el.getBoundingClientRect(); return top ? r.top : r.bottom;
  };
  return mv.gaps.map((g, k) => ({k, ...g, y: (k < R.length ? edge(R[k], true) : edge(R[R.length - 1], false)) - wrap.top}));
}
export function placeSlots() {
  const box = $("#slots"); box.innerHTML = "";
  for (const g of slotGeometry()) {
    if (g.status === "here") continue;
    const d = document.createElement("div");
    d.className = `slot ${g.status}`; d.style.top = g.y + "px";
    d.onmouseenter = () => showDrop(g); d.onmouseleave = () => hideDrop();
    if (fits(g)) d.onclick = () => placeAt(mover(), g.k);
    box.appendChild(d);
  }
}
export function whyNot(why) {                              // "x: input 'notes' needs notes, not provided ..." in a few words
  const m = (why || "").match(/^([\w.]+): input '\w+' needs (.+?), not provided/);
  if (!m) return why || "an input would be missing";
  const mv = mover(), self = mv && (mv.key === m[1] || (mv.kind === "group" && ui.layout.groups[mv.key].members.includes(m[1])));
  return self ? `${m[1]} needs ${m[2]} first` : `${m[1]} would lose ${m[2]}`;
}
export function dropLabel(g) {
  return g.status === "ok" ? "fits here" : g.status === "unused" ? "runs here, but nothing reads its output"
    : g.status === "here" ? "where it is" : g.status === "stuck" ? g.why : whyNot(g.why);
}
export function showDrop(g) { const d = $("#drop"); d.hidden = false; d.className = `drop ${g.status}`; d.style.top = g.y + "px"; $("span", d).textContent = dropLabel(g); }
export function hideDrop() { $("#drop").hidden = true; }
export function placeAt(mv, k) {
  const R = mv.rest, pos = (id) => k < R.length ? `${id}.before=${R[k]}` : `${id}.after=${R[R.length - 1]}`;
  if (mv.kind === "step") return setOverride(mv.key, "after", pos(mv.key));
  if (mv.kind === "module") return setOverride(mv.key, "insert", k < R.length ? `+${mv.key}@before=${R[k]}` : `+${mv.key}@after=${R[R.length - 1]}`);
  const m = ui.layout.groups[mv.key].members;        // the group: its first step to the place, the rest behind it
  setOverrides(m.map((id, i) => [id, "after", i ? `${id}.after=${m[i - 1]}` : pos(id)]));
}

// pointer drag: lift a step, a group or a module; the range is tinted, the rail shows the places,
// the lifted thing says whether it fits where it is
export let drag = null;
export function pointerDown(e, what) {
  if (e.button !== 0) return;
  e.stopPropagation();
  drag = {...what, x0: e.clientX, y0: e.clientY, live: false};
  window.addEventListener("pointermove", pointerMove); window.addEventListener("pointerup", pointerUp);
  window.addEventListener("pointercancel", cancelDrag);
  e.preventDefault();
}
export function select(what) {
  ui.sel = what.kind === "step" ? what.key : null;
  ui.selGroup = what.kind === "group" ? what.key : null;
  ui.placing = what.kind === "module" ? what.key : null;
}
export function pointerMove(e) {
  if (!drag) return;
  if (!drag.live) {
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 5) return;
    if (drag.kind === "step" && !ui.layout.steps.find(s => s.id === drag.key).enabled) return;
    if (drag.kind === "module" && !(ui.layout.modules.find(m => m.use === drag.key) || {}).gaps) return;
    drag.live = true; select(drag); ui.showPlaces = true; renderChain(); if (drag.kind !== "module") renderInspector();
    const src = drag.kind === "step" ? $(`#chain .step[data-id="${CSS.escape(drag.key)}"]`)
      : drag.kind === "group" ? $(`#chain .group[data-g="${drag.key}"]`) : drag.el;
    const r = src.getBoundingClientRect(), w = $(".chain-wrap").getBoundingClientRect();
    drag.ghost = document.createElement("div"); drag.ghost.className = "ghost";
    drag.ghost.innerHTML = `<span class="gname">${esc(drag.kind === "group" ? ui.layout.groups[drag.key].family + " (group)" : drag.key)}</span><span class="gwhy"></span>`;
    Object.assign(drag.ghost.style, {left: (w.left + 40) + "px", width: (w.width - 56) + "px", top: (e.clientY - 17) + "px"});
    document.body.appendChild(drag.ghost); document.body.classList.add("dragging");
    drag.slots = slotGeometry(); drag.wrapTop = w.top; drag.wrap = w;
  }
  drag.ghost.style.top = (e.clientY - 17) + "px";
  const inside = e.clientX > drag.wrap.left - 40 && e.clientX < drag.wrap.right + 40;
  const y = e.clientY - drag.wrapTop;
  drag.target = inside && drag.slots.length ? drag.slots.reduce((a, b) => Math.abs(b.y - y) < Math.abs(a.y - y) ? b : a, drag.slots[0]) : null;
  if (drag.target) showDrop(drag.target); else hideDrop();
  drag.ghost.className = `ghost ${drag.target ? drag.target.status : "away"}`;
  $(".gwhy", drag.ghost).textContent = drag.target ? dropLabel(drag.target) : "drop it on the pipeline";
}
export function pointerUp() {
  if (!drag) return;
  const d = drag, mv = d.live ? mover() : null; cancelDrag();
  if (!d.live) {                                     // a click: select (again: deselect)
    const same = (d.kind === "step" && ui.sel === d.key) || (d.kind === "group" && ui.selGroup === d.key) || (d.kind === "module" && ui.placing === d.key);
    if (same) select({}); else select(d);
    if (d.kind !== "module") ui.showPlaces = false;
    renderChain(); if (d.kind !== "module") renderInspector(); else renderPalette();
    return;
  }
  if (d.target && fits(d.target) && mv) placeAt(mv, d.target.k);
  else { if (d.target && d.target.status !== "here") toast(`Can't go there: ${dropLabel(d.target)}`);
         if (d.kind === "module") ui.placing = null;
         renderChain(); renderPalette(); }
}
export function cancelDrag() {
  if (!drag) return;
  if (drag.ghost) drag.ghost.remove();
  window.removeEventListener("pointermove", pointerMove); window.removeEventListener("pointerup", pointerUp);
  window.removeEventListener("pointercancel", cancelDrag);
  document.body.classList.remove("dragging"); hideDrop();
  if (drag.live && drag.kind !== "module") { ui.showPlaces = false; }
  drag = null;
}
window.addEventListener("resize", () => ui.layout && placeSlots());
$(".chain-pane").addEventListener("scroll", () => ui.layout && placeSlots());

$("#toggle-ck").onchange = e => { ui.checkpoints = e.target.checked; renderChain(); };
$("#toggle-flow").onchange = e => { ui.dataflow = e.target.checked; renderChain(); };
$("#toggle-modules").onclick = () => { ui.modulesOpen = !ui.modulesOpen; renderPalette(); };
