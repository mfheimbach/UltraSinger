// UltraSinger workbench. The pipeline is the bench: compose a configuration (move, switch, swap, set values),
// run it against the reference, tune a step, review its lines. Results, reports and the plan open in a sheet.
// No logic of its own: every view is /api/*, every action a CLI command started by the server.
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const when = t => new Date(t * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});

let plan = null, run = {active: null, bars: null, runs: [], results: []};
const ui = {base: "", overrides: [], layout: null, sel: null, selGroup: null, placing: null, size: 3, exp: null,
            groups: new Set(), drawer: false, awaitReview: null};

async function get(url) { const r = await fetch(url); if (!r.ok) throw new Error((await r.json()).error || r.status); return r; }
async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json", "X-Ultrasinger": "1"}, body: JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 4500); }

// ---------------------------------------------------------------- overrides
// Each change fills one slot per step: its position, on/off, engine, one parameter, or its insertion. A new
// change of the same slot replaces the old override; a change back to the configuration's value drops it.
const slotOf = o => {
  if (o.startsWith("-")) return [o.slice(1), "enabled"];
  if (o.startsWith("+")) { const m = o.match(/^\+([\w.]+)(?:#([\w.]+))?/); return m ? [m[2] || m[1], "insert"] : [null, null]; }
  const m = o.match(/^([\w.]+)\.(\w+)=/);
  return m ? [m[1], m[2] === "before" ? "after" : m[2]] : [null, null];
};
const overrideFor = (step, slot) => ui.overrides.find(o => { const [s, k] = slotOf(o); return s === step && k === slot; });
function setOverrides(changes) {                    // [[step, slot, override | null], ...] as one change
  const before = [...ui.overrides];
  for (const [step, slot, value] of changes) {
    ui.overrides = ui.overrides.filter(o => { const [s, k] = slotOf(o); return !(s === step && k === slot); });
    if (value !== null) ui.overrides.push(value);
  }
  loadLayout(before);
}
const setOverride = (step, slot, value) => setOverrides([[step, slot, value]]);
function baseOverrides() {
  if (!ui.base) return [];
  const [e, c] = ui.base.split("/"); return [...plan.experiments[e].overrides[c]];
}
async function loadLayout(fallback = null) {
  try { ui.layout = await post("/api/pipeline", {overrides: ui.overrides}); }
  catch (e) { toast(e.message); if (fallback) ui.overrides = fallback; return; }
  if (ui.sel && !ui.layout.steps.some(s => s.id === ui.sel)) ui.sel = null;
  if (ui.selGroup !== null && !ui.layout.groups[ui.selGroup]) ui.selGroup = null;
  ui.placing = null;
  render();
}
const sameSet = (a, b) => a.length === b.length && [...a].sort().join("\n") === [...b].sort().join("\n");
function savedAs() {                                 // [experiment, configuration] holding exactly these overrides
  for (const [e, x] of Object.entries(plan.experiments))
    for (const [c, ov] of Object.entries(x.overrides)) if (sameSet(ov, ui.overrides)) return [e, c];
  return null;
}

// ---------------------------------------------------------------- render
function render() { renderHeader(); renderChain(); renderInspector(); }

function renderHeader() {
  const opts = [["", "config.yaml"]];
  for (const [e, x] of Object.entries(plan.experiments)) for (const c of x.configs) opts.push([`${e}/${c}`, `${e} / ${c}`]);
  $("#base").innerHTML = opts.map(([v, t]) => `<option value="${esc(v)}"${v === ui.base ? " selected" : ""}>${esc(t)}</option>`).join("");
  const n = ui.overrides.length, changed = !sameSet(ui.overrides, baseOverrides());
  $("#changes").textContent = changed ? `${n} override${n === 1 ? "" : "s"}, changed` : n ? `${n} override${n === 1 ? "" : "s"}` : "";
}
$("#base").onchange = e => { ui.base = e.target.value; ui.overrides = baseOverrides(); ui.sel = null; ui.selGroup = null; loadLayout(); };

// what is being placed: the selected step, the selected group, or a module from the palette
function mover() {
  const L = ui.layout;
  if (ui.placing) { const m = L.modules.find(x => x.use === ui.placing); return m && m.gaps ? {kind: "module", key: m.use, gaps: m.gaps, rest: L.order, own: null} : null; }
  if (ui.selGroup !== null) { const g = L.groups[ui.selGroup]; if (!g || !g.gaps) return null;
    return {kind: "group", key: ui.selGroup, gaps: g.gaps, rest: L.order.filter(id => !g.members.includes(id)), own: ui.selGroup}; }
  const s = L.steps.find(x => x.id === ui.sel && x.enabled);
  return s ? {kind: "step", key: s.id, gaps: s.gaps, rest: L.order.filter(id => id !== s.id), own: s.group} : null;
}
const fits = g => g.status === "ok" || g.status === "unused";
// what a step works on, by its family: the colour of its node and its group (validated palette, fixed order)
const DOMAIN = {separate: "audio", prepare: "audio", tempo: "audio", key: "audio", transcribe: "lyrics", words: "lyrics",
                lyrics: "lyrics", syllables: "syllables", segment: "syllables", pitch: "pitch", notes: "notes", write: "output"};
const domainOf = id => DOMAIN[id.split(".")[0]] || "other";

function renderChain() {
  const L = ui.layout, mv = mover();
  $("#alerts").innerHTML = (L.problems.length ? `<div class="alert bad"><b>Does not run.</b><ul>${L.problems.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : "")
    + (L.notes.length ? `<div class="alert warn"><b>No effect.</b><ul>${L.notes.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : "");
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
  const row = s => {
    const set = ui.overrides.some(o => slotOf(o)[0] === s.id);
    const range = !mv ? "" : moving(s.id) ? " moving" : near[s.id] ? ` near ${near[s.id]}` : " far";
    return `<li class="step d-${domainOf(s.id)}${s.enabled ? "" : " off"}${s.id === ui.sel ? " sel" : ""}${s.problems.length ? " bad" : ""}${range}" data-id="${esc(s.id)}">
      <span class="node"></span>
      <span class="name">${esc(s.id)}${s.use !== s.id ? ` <span class="swap">${esc(s.use)}</span>` : ""}</span>
      <span class="flow">${s.problems.length ? `<span class="tag bad">input missing</span>` : ""}${s.notes.length ? `<span class="tag warn">no effect</span>` : ""}
        ${overrideFor(s.id, "insert") ? `<span class="tag set">added</span>` : set ? `<span class="tag set">changed</span>` : ""}${s.enabled ? "" : `<span class="tag">off</span>`}
        ${tok(s.inputs) || "<span class='tok'>–</span>"}<span class="to">→</span>${tok(s.outputs)}</span></li>`;
  };
  let html = "", i = 0;
  while (i < L.steps.length) {
    const s = L.steps[i];
    if (s.group === null || s.group === undefined) { html += row(s); i++; continue; }
    const g = L.groups[s.group], members = L.steps.slice(i, i + g.members.length);
    html += `<li class="group d-${domainOf(g.family)}${ui.selGroup === s.group ? " sel" : ""}${mv && mv.kind === "group" && mv.key === s.group ? " moving" : ""}" data-g="${s.group}">
      <div class="ghead" title="Drag to move the ${esc(g.family)} steps together"><span class="grip"></span><span>${esc(g.family)}</span>
        <span class="muted">${members.length} steps</span></div>
      <ol>${members.map(row).join("")}</ol></li>`;
    i += g.members.length;
  }
  $("#chain").innerHTML = html;
  $("#chain").classList.toggle("placing", !!mv);
  $("#domains").innerHTML = ["audio", "lyrics", "syllables", "pitch", "notes", "output"].map(d => `<span class="d-${d}"><i></i>${d}</span>`).join("");
  $$("#chain .step").forEach(li => li.addEventListener("pointerdown", e => pointerDown(e, {kind: "step", key: li.dataset.id, el: li})));
  $$("#chain .ghead").forEach(h => h.addEventListener("pointerdown", e => pointerDown(e, {kind: "group", key: +h.parentElement.dataset.g, el: h.parentElement})));
  placeSlots();
}

// gap k sits right before mv.rest[k] (the last one after all); before or after another group: at its edge
function slotGeometry(mv = mover()) {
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
function placeSlots() {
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
function whyNot(why) {                              // "x: input 'notes' needs notes, not provided ..." in a few words
  const m = (why || "").match(/^([\w.]+): input '\w+' needs (.+?), not provided/);
  if (!m) return why || "an input would be missing";
  const mv = mover(), self = mv && (mv.key === m[1] || (mv.kind === "group" && ui.layout.groups[mv.key].members.includes(m[1])));
  return self ? `${m[1]} needs ${m[2]} first` : `${m[1]} would lose ${m[2]}`;
}
function dropLabel(g) {
  return g.status === "ok" ? "fits here" : g.status === "unused" ? "runs here, but nothing reads its output"
    : g.status === "here" ? "where it is" : g.status === "stuck" ? g.why : whyNot(g.why);
}
function showDrop(g) { const d = $("#drop"); d.hidden = false; d.className = `drop ${g.status}`; d.style.top = g.y + "px"; $("span", d).textContent = dropLabel(g); }
function hideDrop() { $("#drop").hidden = true; }
function placeAt(mv, k) {
  const R = mv.rest, pos = (id) => k < R.length ? `${id}.before=${R[k]}` : `${id}.after=${R[R.length - 1]}`;
  if (mv.kind === "step") return setOverride(mv.key, "after", pos(mv.key));
  if (mv.kind === "module") return setOverride(mv.key, "insert", k < R.length ? `+${mv.key}@before=${R[k]}` : `+${mv.key}@after=${R[R.length - 1]}`);
  const m = ui.layout.groups[mv.key].members;        // the group: its first step to the place, the rest behind it
  setOverrides(m.map((id, i) => [id, "after", i ? `${id}.after=${m[i - 1]}` : pos(id)]));
}

// pointer drag: lift a step, a group or a module; the range is tinted, the rail shows the places,
// the lifted thing says whether it fits where it is
let drag = null;
function pointerDown(e, what) {
  if (e.button !== 0) return;
  e.stopPropagation();
  drag = {...what, x0: e.clientX, y0: e.clientY, live: false};
  window.addEventListener("pointermove", pointerMove); window.addEventListener("pointerup", pointerUp);
  window.addEventListener("pointercancel", cancelDrag);
  e.preventDefault();
}
function select(what) {
  ui.sel = what.kind === "step" ? what.key : null;
  ui.selGroup = what.kind === "group" ? what.key : null;
  ui.placing = what.kind === "module" ? what.key : null;
}
function pointerMove(e) {
  if (!drag) return;
  if (!drag.live) {
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 5) return;
    if (drag.kind === "step" && !ui.layout.steps.find(s => s.id === drag.key).enabled) return;
    if (drag.kind === "module" && !(ui.layout.modules.find(m => m.use === drag.key) || {}).gaps) return;
    drag.live = true; select(drag); renderChain(); if (drag.kind !== "module") renderInspector();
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
function pointerUp() {
  if (!drag) return;
  const d = drag; cancelDrag();
  if (!d.live) {                                     // a click: select (again: deselect)
    const same = (d.kind === "step" && ui.sel === d.key) || (d.kind === "group" && ui.selGroup === d.key) || (d.kind === "module" && ui.placing === d.key);
    if (same) select({}); else select(d);
    renderChain(); if (d.kind !== "module") renderInspector(); else renderPalette();
    return;
  }
  const mv = mover();
  if (d.target && fits(d.target)) placeAt(mv, d.target.k);
  else { if (d.target && d.target.status !== "here") toast(`Can't go there: ${dropLabel(d.target)}`);
         if (d.kind === "module") { ui.placing = null; renderChain(); renderPalette(); } }
}
function cancelDrag() {
  if (!drag) return;
  if (drag.ghost) drag.ghost.remove();
  window.removeEventListener("pointermove", pointerMove); window.removeEventListener("pointerup", pointerUp);
  window.removeEventListener("pointercancel", cancelDrag);
  document.body.classList.remove("dragging"); hideDrop(); drag = null;
}
window.addEventListener("resize", () => ui.layout && placeSlots());
$(".chain-pane").addEventListener("scroll", () => ui.layout && placeSlots());

// ---------------------------------------------------------------- inspector
const running = () => !!run.active;
function sizes(planN) { return [...plan.songs_choices.map(n => [String(n), String(n)]), ["", `all ${planN ?? ""}`.trim()]]; }
function seg(name, choices, value) {
  return `<span class="seg" data-seg="${name}">${choices.map(([v, t]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${String(v) === String(value)}">${esc(t)}</button>`).join("")}</span>`;
}
function bindSeg(el, onPick) { $$("button", el).forEach(b => b.onclick = () => { onPick(b.dataset.v); }); }
function resultRows(rows) {
  return rows.length ? `<ul class="list">${rows.map(r => `<li data-path="${esc(r.path)}"><span class="tag">${esc(r.kind)}</span>
    <span class="what" title="${esc(r.name)}">${esc(r.name)}${r.songs ? ` <span class="muted">(${r.songs} songs)</span>` : ""}</span><span class="when">${when(r.time)}</span></li>`).join("")}</ul>`
    : `<p class="hint">Nothing yet.</p>`;
}
function bindResults(el) { $$("li[data-path]", el).forEach(li => li.onclick = () => openResult(li.dataset.path)); }
const tok = o => Object.values(o).map(a => `<code>${esc(a)}</code>`).join(", ") || "–";

function renderInspector() {
  const s = ui.layout.steps.find(x => x.id === ui.sel);
  if (s) return renderStep(s);
  if (ui.selGroup !== null) return renderGroup(ui.layout.groups[ui.selGroup]);
  const el = $("#inspector"), L = ui.layout, saved = savedAs();
  const exps = Object.entries(plan.experiments).filter(([, x]) => x.configs.length && x.reference);
  if (!ui.exp || !exps.some(([e]) => e === ui.exp)) ui.exp = saved && plan.experiments[saved[0]].reference ? saved[0] : (exps[0] || [null])[0];
  const exp = plan.experiments[ui.exp] || {}, inExp = saved && saved[0] === ui.exp ? saved[1] : null;
  const isRef = inExp && inExp === exp.reference;
  const reviews = run.results.filter(r => r.kind === "review");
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

    <h3>Run against the reference</h3>
    <div class="field"><span>Experiment</span><select id="exp">${exps.map(([e, x]) => `<option value="${esc(e)}"${e === ui.exp ? " selected" : ""}>${esc(e)} (reference: ${esc(x.reference)})</option>`).join("")}</select></div>
    <div class="field"><span>Songs</span>${seg("size", sizes(exp.songs && exp.songs.n), ui.size)}</div>
    ${inExp ? `<div class="field"><span>Saved as</span><span><code>${esc(inExp)}</code></span></div>`
            : `<div class="field"><span>Save as</span><input id="cname" placeholder="name in ${esc(ui.exp)}" pattern="[A-Za-z0-9_.\\-]+"></div>`}
    <div class="actions"><button class="go" id="run" ${running() || L.problems.length || isRef ? "disabled" : ""}>${inExp ? "Run" : "Save and run"}</button>
      <span class="hint">${isRef ? "This is the reference itself." : running() ? "Another run is active." : `With ${esc(exp.reference)} on the same songs; charts computed before are reused.`}</span></div>

    <h3>Add a module</h3>
    <p class="hint">Not in this pipeline yet. Drag one onto the pipeline, or click it and then a mark on the rail. Switched-off steps are in the pipeline, hollow.</p>
    <ul class="palette" id="palette"></ul>

    <h3>Results</h3>
    <div id="cfg-results">${resultRows(run.results.filter(r => (r.kind === "experiment" && r.experiment === ui.exp) || r.kind === "review").slice(0, 8))}</div>
    <div class="actions"><button class="quiet" id="all-results">All results</button></div>`;
  $$(".chip button", el).forEach(b => b.onclick = () => { const before = [...ui.overrides]; ui.overrides.splice(+b.dataset.i, 1); loadLayout(before); });
  if ($("#reset", el)) $("#reset", el).onclick = () => { ui.overrides = baseOverrides(); loadLayout(); };
  $("#exp", el).onchange = e => { ui.exp = e.target.value; renderInspector(); };
  bindSeg($("[data-seg=size]", el), v => { ui.size = v; renderInspector(); });
  $("#run", el).onclick = () => runConfiguration(inExp);
  $("#review", el).onclick = async () => { ui.awaitReview = Date.now() / 1000; await start({cmd: "review", overrides: ui.overrides}); };
  if ($("#last-review", el)) $("#last-review", el).onclick = () => openResult(reviews[0].path);
  $("#all-results", el).onclick = openResults;
  bindResults($("#cfg-results", el));
  renderPalette();
}
function renderPalette() {
  const el = $("#palette"); if (!el) return;
  el.innerHTML = ui.layout.modules.map(m => {
    const n = m.gaps ? m.gaps.filter(fits).length : 0;
    return `<li class="module d-${domainOf(m.use)}${ui.placing === m.use ? " placing" : ""}${n ? "" : " nofit"}" data-use="${esc(m.use)}">
      <span class="name"><i class="dot"></i>${esc(m.use)}</span><span class="flow">${tok(m.inputs)} <span class="to">→</span> ${tok(m.outputs)}</span>
      <span class="fit">${m.why ? esc(m.why) : n ? `fits in ${n} place${n > 1 ? "s" : ""}` : "fits nowhere in this pipeline (an input is missing)"}</span></li>`;
  }).join("") || `<li class="hint">Every module is in the pipeline.</li>`;
  $$("li.module", el).forEach(li => li.addEventListener("pointerdown", e => pointerDown(e, {kind: "module", key: li.dataset.use, el: li})));
}

async function runConfiguration(inExp) {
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
  await start({cmd: "exp", name: ui.exp, configs: [name], songs: ui.size});
  render();
}

function renderGroup(g) {
  const el = $("#inspector"), places = (g.gaps || []).filter(fits).length;
  el.innerHTML = `
    <div class="head"><h2>${esc(g.family)} group</h2><span class="grow"></span><button class="quiet" id="close-step" title="Esc">Close</button></div>
    <p class="hint">Its steps stay together: a step moves within the group, the group moves as a whole.
      ${places ? `The group fits in ${places} other place${places > 1 ? "s" : ""}: the marks on the rail. Click one or drag the group by its name.` : "The group fits nowhere else."}</p>
    <ul class="list">${g.members.map(m => `<li data-step="${esc(m)}"><span></span><span class="what">${esc(m)}</span><span></span></li>`).join("")}</ul>`;
  $("#close-step", el).onclick = () => { ui.selGroup = null; renderChain(); renderInspector(); };
  $$("li[data-step]", el).forEach(li => li.onclick = () => { select({kind: "step", key: li.dataset.step}); renderChain(); renderInspector(); });
}

// tuning: a group's own ranges and stops live in experiments.yaml (tuning: groups:), the configuration's are the default
const edits = {};                                    // group name -> {spaces, trials, patience} not saved yet
function tuningOf(g) { return edits[g.name] || {spaces: {...g.spaces}, trials: g.trials, patience: g.patience}; }
function parseValues(text) { return text.split(",").map(x => x.trim()).filter(Boolean).map(x => { try { return JSON.parse(x); } catch { return x; } }); }
async function saveGroup(name) {
  const t = edits[name]; if (!t) return true;
  try { await post("/api/tuning/group", {name, ...t}); delete edits[name]; await reloadPlan(); return true; }
  catch (e) { toast(e.message); return false; }
}

function renderStep(s) {
  const el = $("#inspector"), d = ui.layout.defaults[s.id] || {enabled: true, use: s.use};
  const groups = plan.groups.filter(g => g.params.some(p => p.startsWith(s.id + ".")) || g.with.some(w => w.startsWith(s.id + ".")));
  const tuned = run.results.filter(r => r.kind === "tuning" && (r.groups || []).some(n => groups.some(g => g.name === n))).slice(0, 6);
  const others = (s.gaps || []).filter(fits).length, added = overrideFor(s.id, "insert");
  const kv = o => Object.entries(o).map(([k, v]) => `<code>${esc(v)}</code>${k !== v ? ` <span class="muted">${esc(k)}</span>` : ""}`).join("<br>") || "–";
  const fmt = v => typeof v === "string" ? v : typeof v === "number" && !Number.isInteger(v) ? String(+v.toFixed(4)) : JSON.stringify(v);
  const space = sp => !sp ? "no range" : Array.isArray(sp) ? sp.map(fmt).join(" | ") : `${fmt(sp.low)} … ${fmt(sp.high)}${sp.log ? " (log)" : ""}`;
  const T = plan.tuning;
  const rangeCell = (g, k) => {
    const t = tuningOf(g), own = t.spaces[k], sp = own || g.config_spaces[k];
    if (!sp) return `<span class="muted">no range in config.yaml</span>`;
    const input = Array.isArray(sp)
      ? `<input class="vals" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.map(fmt).join(", "))}">`
      : `<input class="lo" type="number" step="any" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.low)}"><span class="muted">…</span><input class="hi" type="number" step="any" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.high)}">${sp.log ? `<span class="muted">log</span>` : ""}`;
    return `<span class="range">${input}${own ? `<button class="x" data-g="${esc(g.name)}" data-unset="${esc(k)}" title="Back to config.yaml's range: ${esc(space(g.config_spaces[k]))}">×</button>` : ""}</span>`;
  };
  el.innerHTML = `
    <div class="head"><h2>${esc(s.id)}</h2><span class="grow"></span><button class="quiet" id="close-step" title="Esc">Close</button></div>
    <div class="actions">
      ${added ? `<button class="quiet danger" id="remove">Remove module</button>` : `<label class="switch"><input type="checkbox" id="on" ${s.enabled ? "checked" : ""}> runs</label>`}
      ${s.alternatives.length > 1 ? `<select id="use" title="engine">${s.alternatives.map(a => `<option${a === s.use ? " selected" : ""}>${esc(a)}</option>`).join("")}</select>` : ""}
    </div>
    <p class="hint">${!s.enabled ? "Switched off." : others ? `Fits in ${others} other place${others > 1 ? "s" : ""}: the tinted steps and the marks on the rail. Click a mark or drag the step.` : "Fits nowhere else."}
      ${s.group !== null && s.group !== undefined ? ` It stays with the ${esc(ui.layout.groups[s.group].family)} group.` : ""}
      ${s.use !== d.use ? " A swapped engine takes its values from config.yaml." : ""}</p>
    ${[...s.problems.map(p => `<div class="alert bad">${esc(p)}</div>`), ...s.notes.map(p => `<div class="alert warn">${esc(p)}</div>`)].join("")}
    <dl class="io"><dt>reads</dt><dd>${kv(s.inputs)}</dd><dt>writes</dt><dd>${kv(s.outputs)}</dd></dl>

    <h3>Values</h3>
    ${s.params.length ? `<table class="params">${s.params.map(p => {
      const set = overrideFor(s.id, p.name);
      return `<tr class="${set ? "set" : ""}"><td title="${esc(p.doc || "")}">${esc(p.name)}</td>
        <td class="v"><input data-p="${esc(p.name)}" value="${esc(fmt(p.value))}"></td>
        <td class="x">${set ? `<button data-reset="${esc(p.name)}" title="Back to config.yaml">×</button>` : ""}</td></tr>`;
    }).join("")}</table>` : `<p class="hint">No values.</p>`}

    <h3>Tune</h3>
    ${groups.length ? `${groups.map(g => { const t = tuningOf(g); return `
      <div class="tgroup${edits[g.name] ? " dirty" : ""}">
        <label class="tname"><input type="checkbox" value="${esc(g.name)}" ${ui.groups.has(g.name) ? "checked" : ""}> <b>${esc(g.name)}</b>
          ${g.with.length ? `<span class="muted">with ${esc(g.with.join(" "))}</span>` : ""}</label>
        <table class="params">${g.params.map(k => `<tr><td>${esc(k.startsWith(s.id + ".") ? k.slice(s.id.length + 1) : k)}</td><td class="r">${rangeCell(g, k)}</td></tr>`).join("")}</table>
        <div class="stops">
          <label>at most <input type="number" min="1" data-g="${esc(g.name)}" data-stop="trials" value="${esc(t.trials ?? "")}" placeholder="${esc(T.trials)}"> trials</label>
          <label>stop after <input type="number" min="1" data-g="${esc(g.name)}" data-stop="patience" value="${esc(t.patience ?? "")}"
            placeholder="${esc(T.patience)}+"> without a gain</label>
        </div>
        ${edits[g.name] ? `<div class="actions"><button class="quiet" data-save="${esc(g.name)}">Save to the plan</button><button class="quiet" data-drop="${esc(g.name)}">Undo</button></div>` : ""}
      </div>`; }).join("")}
      <p class="hint">Ranges and stops are kept per group in experiments.yaml; empty stops use the plan's
        (${esc(T.trials)} trials; stop after ${esc(T.patience)} without a gain of ${esc(T.min_gain)}, or ${esc(T.patience_per_dim)} per searched value). Grid search when every value is a list and fits the trials.</p>
      <div class="field"><span>Songs</span>${seg("tsize", sizes(plan.tuning_songs), ui.size)}</div>
      <div class="actions"><button class="go" id="tune" ${running() ? "disabled" : ""}>Tune</button>
        <span class="hint">${running() ? "Another run is active." : "Tunes config.yaml's values (not these overrides); unsaved ranges are saved first; adopting stays a separate step."}</span></div>`
    : `<p class="hint">No tuning group covers this step (experiments.yaml, tuning: groups).</p>`}
    ${tuned.length ? `<h3>Tuning results</h3><div id="step-results">${resultRows(tuned)}</div>` : ""}`;
  $("#close-step", el).onclick = () => { ui.sel = null; renderChain(); renderInspector(); };
  if ($("#on", el)) $("#on", el).onchange = e => setOverride(s.id, "enabled", e.target.checked === d.enabled ? null : `${s.id}.enabled=${e.target.checked}`);
  if ($("#remove", el)) $("#remove", el).onclick = () => setOverrides(ui.overrides.filter(o => slotOf(o)[0] === s.id).map(o => [s.id, slotOf(o)[1], null]));
  if ($("#use", el)) $("#use", el).onchange = e => setOverride(s.id, "use", e.target.value === d.use ? null : `${s.id}.use=${e.target.value}`);
  $$("input[data-p]", el).forEach(inp => {
    const commit = () => { const p = s.params.find(x => x.name === inp.dataset.p); if (inp.value === fmt(p.value)) return;
      setOverride(s.id, p.name, `${s.id}.${p.name}=${inp.value}`); };
    inp.onkeydown = e => { if (e.key === "Enter") commit(); if (e.key === "Escape") { inp.value = fmt(s.params.find(x => x.name === inp.dataset.p).value); inp.blur(); } };
    inp.onblur = commit;
  });
  $$("button[data-reset]", el).forEach(b => b.onclick = () => setOverride(s.id, b.dataset.reset, null));
  const edit = (name, f) => { const g = plan.groups.find(x => x.name === name); edits[name] = tuningOf(g); f(edits[name], g); renderStep(s); };
  $$(".range input", el).forEach(inp => inp.onchange = () => edit(inp.dataset.g, (t, g) => {
    const k = inp.dataset.k, cur = t.spaces[k] || g.config_spaces[k];
    if (inp.classList.contains("vals")) t.spaces[k] = parseValues(inp.value);
    else t.spaces[k] = {...cur, [inp.classList.contains("lo") ? "low" : "high"]: inp.value === "" ? cur[inp.classList.contains("lo") ? "low" : "high"] : +inp.value};
  }));
  $$("button[data-unset]", el).forEach(b => b.onclick = () => edit(b.dataset.g, t => { delete t.spaces[b.dataset.unset]; }));
  $$("input[data-stop]", el).forEach(inp => inp.onchange = () => edit(inp.dataset.g, t => { t[inp.dataset.stop] = inp.value === "" ? null : +inp.value; }));
  $$("button[data-save]", el).forEach(b => b.onclick = async () => { if (await saveGroup(b.dataset.save)) { toast(`Saved ${b.dataset.save}`); renderStep(s); } });
  $$("button[data-drop]", el).forEach(b => b.onclick = () => { delete edits[b.dataset.drop]; renderStep(s); });
  $$(".tname input", el).forEach(c => c.onchange = () => { c.checked ? ui.groups.add(c.value) : ui.groups.delete(c.value); });
  if ($("[data-seg=tsize]", el)) bindSeg($("[data-seg=tsize]", el), v => { ui.size = v; renderStep(s); });
  if ($("#tune", el)) $("#tune", el).onclick = async () => {
    const picked = groups.filter(g => ui.groups.has(g.name)).map(g => g.name);
    if (!picked.length) return toast("Tick one or more groups");
    for (const n of picked) if (!(await saveGroup(n))) return;
    start({cmd: "tune", groups: picked, songs: ui.size});
  };
  if ($("#step-results", el)) bindResults($("#step-results", el));
}
document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  if (drag) return cancelDrag();
  if (!$("#sheet").hidden) return closeSheet();
  if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
  if (ui.sel || ui.selGroup !== null || ui.placing) { select({}); renderChain(); renderInspector(); }
});

async function start(body) {
  try { const r = await post("/api/start", body); toast(`Started: us ${r.command.join(" ")}`); await refresh(); }
  catch (e) { toast(e.message); }
}

// ---------------------------------------------------------------- run strip and drawer
function bar(frac) {
  return frac === null || frac === undefined ? `<div class="track pulse"></div>`
    : `<div class="track"><div class="fill${frac >= 1 ? " full" : ""}" style="width:${Math.round(frac * 100)}%"></div></div>`;
}
function renderStrip() {
  const a = run.active, el = $("#strip");
  if (!a) {
    const last = run.runs[0];
    el.innerHTML = `<span class="dot"></span><span>No run active.</span>${last ? `<span class="muted">Last: ${esc(last.name)}</span>` : ""}<span class="grow"></span>
      ${last ? `<button class="quiet" id="last-log">Log</button>` : ""}`;
    if (last) $("#last-log").onclick = () => openLog(last.path, last.name);
    if (ui.drawer) toggleDrawer(false);
    return;
  }
  const top = (run.bars || [])[0];
  el.innerHTML = `<span class="dot on"></span><span class="cmd" title="us ${esc((a.command || []).join(" "))}">us ${esc((a.command || []).join(" "))}</span>
    ${top ? bar(top[0]) + `<span class="eta" title="${esc(top[2])}">${esc(top[1])} · ${esc(top[2])}</span>` : `<span class="muted">starting</span>`}
    <span class="grow"></span>
    <button class="quiet" id="details">${ui.drawer ? "Hide details" : "Details"}</button>
    <button class="quiet" id="stop">Stop</button><button class="quiet danger" id="stop-now">Stop now</button>`;
  $("#details").onclick = () => toggleDrawer(!ui.drawer);
  $("#stop").onclick = () => stop(false); $("#stop-now").onclick = () => stop(true);
  if (ui.drawer) renderDrawer();
}
function toggleDrawer(open) { ui.drawer = open; $("#drawer").hidden = !open; if (open) renderDrawer(); if (run.active) $("#details").textContent = open ? "Hide details" : "Details"; }
async function renderDrawer() {
  const a = run.active, el = $("#drawer"); if (!a) return;
  const bars = (run.bars || []).map(([f, n, t]) => `<div class="barrow">${bar(f)}<span>${esc(n)}</span><span class="bartext" title="${esc(t)}">${esc(t)}</span></div>`).join("");
  let log = "";
  if (a.log) try { log = colourLog(await (await get(`/api/log?path=${encodeURIComponent(a.log)}&n=80`)).text()); } catch (e) { log = esc(e.message); }
  const pre = $("pre.log", el), atEnd = !pre || pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
  el.innerHTML = `<div class="bars">${bars}</div><pre class="log">${log}</pre>`;
  const p2 = $("pre.log", el); if (atEnd) p2.scrollTop = p2.scrollHeight;
}
const colourLog = t => t.split("\n").map(l => / (ERROR|CRITICAL) /.test(l) ? `<span class="e">${esc(l)}</span>` : / WARNING /.test(l) ? `<span class="w">${esc(l)}</span>` : esc(l)).join("\n");
async function stop(now) {
  if (now && !confirm("Stop the run and its workers at once?")) return;
  try { await post("/api/stop", {now}); toast(now ? "Stopped" : "Stopping after the running songs"); } catch (e) { toast(e.message); }
}

// ---------------------------------------------------------------- sheet: results, reports, logs, the plan
function openSheet(title, body, actions = "") {
  $("#sheet-title").textContent = title; $("#sheet-body").innerHTML = body; $("#sheet-actions").innerHTML = actions;
  $("#sheet").hidden = false; $("#sheet-close").focus();
}
function closeSheet() {
  if (planEdit && planDirty() && !confirm("Drop the unsaved changes to the plan?")) return;
  planEdit = false; $("#sheet").hidden = true;
}
$("#sheet-close").onclick = closeSheet;
$("#sheet").onclick = e => { if (e.target.id === "sheet") closeSheet(); };

let kindFilter = "all";
function openResults() {
  const kinds = ["all", ...new Set(run.results.map(r => r.kind))];
  const rows = run.results.filter(r => kindFilter === "all" || r.kind === kindFilter);
  openSheet("Results", `<div class="filters">${kinds.map(k => `<button aria-pressed="${k === kindFilter}" data-k="${k}">${k}</button>`).join("")}</div>${resultRows(rows)}`);
  $$(".filters button").forEach(b => b.onclick = () => { kindFilter = b.dataset.k; openResults(); });
  bindResults($("#sheet-body"));
}
$("#open-results").onclick = openResults;

async function openResult(path) {
  const r = run.results.find(x => x.path === path) || {name: path, kind: ""};
  const url = `/api/file?path=${encodeURIComponent(path)}`;
  const back = `<button class="quiet" id="back">All results</button>`;
  if (path.endsWith(".html")) {
    openSheet(r.name, `<iframe src="${url}"></iframe>`, `<a class="quiet" href="${url}" target="_blank" rel="noopener">Open in a tab</a>${back}`);
  } else {
    let body; try { const t = await (await get(url)).text(); body = path.endsWith(".md") ? md(t) : `<pre class="log">${esc(t)}</pre>`; }
    catch (e) { body = `<p class="muted">${esc(e.message)}</p>`; }
    let actions = back;
    if (r.kind === "tuning") actions = `<a class="quiet" href="${url.replace("report.md", "candidate.yaml")}" target="_blank">candidate.yaml</a>` + actions;
    if (r.kind === "experiment" && Object.keys(plan.metric_variants).length)
      actions = `<button class="quiet" id="rescore" title="The stored charts under every metric variant of the plan">Rescore with metric variants</button>` + actions;
    openSheet(r.name, body, actions);
    if ($("#rescore")) $("#rescore").onclick = () => start({cmd: "rescore", name: r.experiment});
  }
  $("#back").onclick = openResults;
}
async function openLog(path, name) {
  try { openSheet(name, `<pre class="log" style="max-height:none">${colourLog(await (await get(`/api/log?path=${encodeURIComponent(path)}&n=400`)).text())}</pre>`); }
  catch (e) { toast(e.message); }
}

// the plan as text: check, save (old file kept), reload
let planEdit = false, planVersion = null, planLoaded = "";
const planDirty = () => planEdit && $("#plan-text") && $("#plan-text").value !== planLoaded;
async function openPlan() {
  let r; try { r = await (await get("/api/plan/text")).json(); } catch (e) { return toast(e.message); }
  planVersion = r.version; planLoaded = r.text; planEdit = true;
  openSheet(r.path, `<div id="plan-msg"></div><textarea id="plan-text" spellcheck="false" wrap="off"></textarea>
    <p class="muted">Ctrl+S saves. Saving checks every experiment configuration and tuning group first and keeps the previous file
      under results/plans/. A run already going keeps the plan it started with.</p>`,
    `<span id="plan-state" class="muted"></span><button class="quiet" id="plan-check">Check</button><button class="go" id="plan-save">Save</button>`);
  const t = $("#plan-text"); t.value = r.text; planState();
  t.oninput = planState;
  t.onkeydown = e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); planSave(); }
    if (e.key === "Tab") { e.preventDefault(); document.execCommand("insertText", false, "  "); }
  };
  $("#plan-check").onclick = planCheck; $("#plan-save").onclick = planSave;
}
$("#open-plan").onclick = openPlan;
function planState() { $("#plan-state").textContent = planDirty() ? "Unsaved changes" : ""; }
function planMsg(kind, text) { $("#plan-msg").innerHTML = text ? `<div class="alert ${kind}">${esc(text)}</div>` : ""; }
function markLine(msg) {
  const m = msg.match(/line (\d+)/); if (!m) return;
  const t = $("#plan-text"), lines = t.value.split("\n"), n = +m[1] - 1;
  const start = lines.slice(0, n).join("\n").length + (n ? 1 : 0), lh = parseFloat(getComputedStyle(t).lineHeight) || 19;
  t.focus(); t.setSelectionRange(start, start + (lines[n] || "").length); t.scrollTop = Math.max(0, n * lh - t.clientHeight / 2);
}
async function planCheck() {
  try { await post("/api/plan/check", {text: $("#plan-text").value}); planMsg("good", "Every configuration and tuning group builds and runs."); }
  catch (e) { planMsg("bad", e.message); markLine(e.message); }
}
async function planSave() {
  try { const r = await post("/api/plan/save", {text: $("#plan-text").value, version: planVersion});
        planVersion = r.version; planLoaded = $("#plan-text").value; planState(); planMsg("good", "Saved. The previous file is under results/plans/.");
        await reloadPlan(); render(); }
  catch (e) { planMsg("bad", e.message); markLine(e.message); }
}
window.addEventListener("beforeunload", e => { if (planDirty()) e.preventDefault(); });

// ---------------------------------------------------------------- markdown (the reports' subset)
function md(text) {
  const inline = s => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const out = [], lines = text.split("\n"); let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (/^#{1,3} /.test(l)) { const n = l.match(/^#+/)[0].length; out.push(`<h${n}>${inline(l.slice(n + 1))}</h${n}>`); i++; }
    else if (l.startsWith("|")) {
      const rows = []; while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
      const cells = r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      const body = rows.filter((r, k) => !(k === 1 && /^\|[\s|:-]+\|$/.test(r)));
      out.push("<table>" + body.map((r, k) => "<tr>" + cells(r).map(c => k ? `<td>${inline(c)}</td>` : `<th>${inline(c)}</th>`).join("") + "</tr>").join("") + "</table>");
    } else if (/^- /.test(l)) {
      const items = []; while (i < lines.length && /^- /.test(lines[i])) items.push(lines[i++].slice(2));
      out.push("<ul>" + items.map(x => `<li>${inline(x)}</li>`).join("") + "</ul>");
    } else if (l.trim() === "") { i++; }
    else { const p = []; while (i < lines.length && lines[i].trim() && !/^(#|\||- )/.test(lines[i])) p.push(lines[i++]); out.push(`<p>${inline(p.join(" "))}</p>`); }
  }
  return `<div class="md">${out.join("")}</div>`;
}

// ---------------------------------------------------------------- loop
async function reloadPlan() { plan = await (await get("/api/plan")).json(); }
let wasActive = null;
async function refresh() {
  try { run = await (await get("/api/state")).json(); } catch (e) { $("#strip").innerHTML = `<span class="dot"></span><span>Server not reachable.</span>`; return; }
  renderStrip();
  if (ui.awaitReview) {                              // the review started here is written: show it
    const r = run.results.find(x => x.kind === "review" && x.time >= ui.awaitReview - 2);
    if (r) { ui.awaitReview = null; openResult(r.path); if (!ui.sel && ui.selGroup === null) renderInspector(); }
  }
  const active = !!run.active;
  if (active !== wasActive && ui.layout && !drag) renderInspector();           // run buttons follow the lock; results appear
  wasActive = active;
}
(async () => {
  await reloadPlan();
  await refresh();
  await loadLayout();
  setInterval(refresh, 2000);
})();
