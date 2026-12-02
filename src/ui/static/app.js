// UltraSinger workbench. The pipeline is the bench: compose a configuration (move, switch, swap, set values),
// run it against the reference, tune a step, review its lines. Results, reports and the plan open in a sheet.
// No logic of its own: every view is /api/*, every action a CLI command started by the server.
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const when = t => new Date(t * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});

let plan = null, run = {active: null, bars: null, runs: [], results: []};
const ui = {base: "", overrides: [], layout: null, sel: null, size: 3, exp: null, groups: new Set(), drawer: false};

async function get(url) { const r = await fetch(url); if (!r.ok) throw new Error((await r.json()).error || r.status); return r; }
async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json", "X-Ultrasinger": "1"}, body: JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 4500); }

// ---------------------------------------------------------------- overrides
// Each change fills one slot per step: its position, on/off, engine, or one parameter. A new change of the
// same slot replaces the old override; a change back to the configuration's value drops it.
const slotOf = o => {
  if (o.startsWith("-")) return [o.slice(1), "enabled"];
  const m = o.match(/^([\w.]+)\.(\w+)=/);
  return m ? [m[1], m[2] === "before" ? "after" : m[2]] : [null, null];
};
const overrideFor = (step, slot) => ui.overrides.find(o => { const [s, k] = slotOf(o); return s === step && k === slot; });
function setOverride(step, slot, value) {
  const before = [...ui.overrides];
  ui.overrides = ui.overrides.filter(o => { const [s, k] = slotOf(o); return !(s === step && k === slot); });
  if (value !== null) ui.overrides.push(value);
  loadLayout(before);
}
function baseOverrides() {
  if (!ui.base) return [];
  const [e, c] = ui.base.split("/"); return [...plan.experiments[e].overrides[c]];
}
async function loadLayout(fallback = null) {
  try { ui.layout = await post("/api/pipeline", {overrides: ui.overrides}); }
  catch (e) { toast(e.message); if (fallback) ui.overrides = fallback; return; }
  if (ui.sel && !ui.layout.steps.some(s => s.id === ui.sel)) ui.sel = null;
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
$("#base").onchange = e => { ui.base = e.target.value; ui.overrides = baseOverrides(); ui.sel = null; loadLayout(); };

function renderChain() {
  const L = ui.layout;
  $("#alerts").innerHTML = (L.problems.length ? `<div class="alert bad"><b>Does not run.</b><ul>${L.problems.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : "")
    + (L.notes.length ? `<div class="alert warn"><b>No effect.</b><ul>${L.notes.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : "");
  const tok = o => Object.values(o).map(a => `<span class="tok">${esc(a)}</span>`).join(", ");
  $("#chain").innerHTML = L.steps.map(s => {
    const set = ui.overrides.some(o => slotOf(o)[0] === s.id);
    return `<li class="step${s.enabled ? "" : " off"}${s.id === ui.sel ? " sel" : ""}${s.problems.length ? " bad" : ""}" data-id="${esc(s.id)}">
      <span class="node"></span>
      <span class="name">${esc(s.id)}${s.use !== s.id ? ` <span class="swap">${esc(s.use)}</span>` : ""}</span>
      <span class="flow">${s.problems.length ? `<span class="tag bad">input missing</span>` : ""}${s.notes.length ? `<span class="tag warn">no effect</span>` : ""}
        ${set ? `<span class="tag set">changed</span>` : ""}${s.enabled ? "" : `<span class="tag">off</span>`}
        ${tok(s.inputs) || "<span class='tok'>–</span>"}<span class="to">→</span>${tok(s.outputs)}</span></li>`;
  }).join("");
  $$("#chain .step").forEach(li => li.addEventListener("pointerdown", e => pointerDown(e, li)));
  placeSlots();
}

// where the selected step could go: gap k sits right before the k-th other enabled step (the last one after all)
function slotGeometry() {
  const s = ui.layout.steps.find(x => x.id === ui.sel && x.enabled); if (!s) return [];
  const rest = ui.layout.order.filter(id => id !== s.id), wrap = $(".chain-wrap").getBoundingClientRect();
  const row = id => $(`#chain .step[data-id="${CSS.escape(id)}"]`).getBoundingClientRect();
  return s.gaps.map((g, k) => ({k, ...g, y: (k < rest.length ? row(rest[k]).top : row(rest[rest.length - 1]).bottom) - wrap.top}));
}
function placeSlots() {
  const box = $("#slots"); box.innerHTML = "";
  for (const g of slotGeometry()) {
    if (g.status === "here") continue;
    const d = document.createElement("div");
    d.className = `slot ${g.status}`; d.style.top = g.y + "px";
    d.onmouseenter = () => showDrop(g); d.onmouseleave = () => hideDrop();
    if (g.status !== "no") d.onclick = () => moveTo(g.k);
    box.appendChild(d);
  }
}
function whyNot(why) {                              // "x: input 'notes' needs notes, not provided ..." in a few words
  const m = (why || "").match(/^([\w.]+): input '\w+' needs (.+?), not provided/);
  if (!m) return why || "an input would be missing";
  return m[1] === ui.sel ? `needs ${m[2]} first` : `${m[1]} would lose ${m[2]}`;
}
function dropLabel(g) {
  return g.status === "ok" ? "move here" : g.status === "unused" ? "runs here, but nothing reads its output"
    : g.status === "here" ? "where it is" : whyNot(g.why);
}
function showDrop(g) { const d = $("#drop"); d.hidden = false; d.className = `drop ${g.status}`; d.style.top = g.y + "px"; $("span", d).textContent = dropLabel(g); }
function hideDrop() { $("#drop").hidden = true; }
function moveTo(k) {
  const s = ui.layout.steps.find(x => x.id === ui.sel), rest = ui.layout.order.filter(id => id !== s.id);
  setOverride(s.id, "after", k < rest.length ? `${s.id}.before=${rest[k]}` : `${s.id}.after=${rest[rest.length - 1]}`);
}

// pointer drag: lift a step, the rail shows its sockets, the line shows where it would land and why not
let drag = null;
function pointerDown(e, li) {
  if (e.button !== 0) return;
  const id = li.dataset.id, step = ui.layout.steps.find(s => s.id === id);
  drag = {id, li, x0: e.clientX, y0: e.clientY, live: false, enabled: step.enabled};
  window.addEventListener("pointermove", pointerMove); window.addEventListener("pointerup", pointerUp);
  window.addEventListener("pointercancel", cancelDrag);
  e.preventDefault();
}
function pointerMove(e) {
  if (!drag) return;
  if (!drag.live) {
    if (!drag.enabled || Math.abs(e.clientY - drag.y0) < 5) return;
    drag.live = true; ui.sel = drag.id; renderChain(); renderInspector();
    drag.li = $(`#chain .step[data-id="${CSS.escape(drag.id)}"]`); drag.li.classList.add("lifted");
    const r = drag.li.getBoundingClientRect();
    drag.ghost = drag.li.cloneNode(true); drag.ghost.classList.remove("lifted", "sel"); drag.ghost.classList.add("ghost");
    Object.assign(drag.ghost.style, {left: (r.left + 24) + "px", width: (r.width - 24) + "px", top: r.top + "px"});
    drag.dy = e.clientY - r.top; document.body.appendChild(drag.ghost); document.body.classList.add("dragging");
    drag.slots = slotGeometry(); drag.wrapTop = $(".chain-wrap").getBoundingClientRect().top;
  }
  drag.ghost.style.top = (e.clientY - drag.dy) + "px";
  const y = e.clientY - drag.wrapTop;
  drag.target = drag.slots.reduce((a, b) => Math.abs(b.y - y) < Math.abs(a.y - y) ? b : a, drag.slots[0]);
  showDrop(drag.target);
  drag.ghost.className = `step ghost ${drag.target.status}`;            // the lifted step says whether it fits there
  $(".flow", drag.ghost).textContent = dropLabel(drag.target);
}
function pointerUp() {
  if (!drag) return;
  const d = drag; cancelDrag();
  if (!d.live) { ui.sel = ui.sel === d.id ? null : d.id; renderChain(); renderInspector(); return; }
  if (d.target && (d.target.status === "ok" || d.target.status === "unused")) moveTo(d.target.k);
  else if (d.target && d.target.status === "no") toast(`${d.id} can't go there: ${whyNot(d.target.why)}`);
}
function cancelDrag() {
  if (!drag) return;
  if (drag.ghost) drag.ghost.remove();
  if (drag.li) drag.li.classList.remove("lifted");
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

function renderInspector() {
  const s = ui.layout.steps.find(x => x.id === ui.sel);
  if (s) return renderStep(s);
  const el = $("#inspector"), L = ui.layout, saved = savedAs();
  const exps = Object.entries(plan.experiments).filter(([, x]) => x.configs.length && x.reference);
  if (!ui.exp || !exps.some(([e]) => e === ui.exp)) ui.exp = saved && plan.experiments[saved[0]].reference ? saved[0] : (exps[0] || [null])[0];
  const exp = plan.experiments[ui.exp] || {}, inExp = saved && saved[0] === ui.exp ? saved[1] : null;
  const isRef = inExp && inExp === exp.reference;
  el.innerHTML = `
    <div class="head"><h2>${esc(ui.base ? ui.base.replace("/", " / ") : "config.yaml")}</h2></div>
    <p class="hint">${L.problems.length ? "Does not run: fix the steps marked red." : "Runs."} Click a step to change it, or drag it to another place.</p>
    <div class="chips">${ui.overrides.map((o, i) => `<span class="chip"><code>${esc(o)}</code><button data-i="${i}" title="Remove">×</button></span>`).join("")
      || `<span class="muted">No overrides: config.yaml as it is.</span>`}</div>
    ${sameSet(ui.overrides, baseOverrides()) ? "" : `<div class="actions"><button class="quiet" id="reset">Undo all changes</button></div>`}

    <h3>Run against the reference</h3>
    <div class="field"><span>Experiment</span><select id="exp">${exps.map(([e, x]) => `<option value="${esc(e)}"${e === ui.exp ? " selected" : ""}>${esc(e)} (reference: ${esc(x.reference)})</option>`).join("")}</select></div>
    <div class="field"><span>Songs</span>${seg("size", sizes(exp.songs && exp.songs.n), ui.size)}</div>
    ${inExp ? `<div class="field"><span>Saved as</span><span><code>${esc(inExp)}</code></span></div>`
            : `<div class="field"><span>Save as</span><input id="cname" placeholder="name in ${esc(ui.exp)}" pattern="[A-Za-z0-9_.\\-]+"></div>`}
    <div class="actions"><button class="go" id="run" ${running() || L.problems.length || isRef ? "disabled" : ""}>${inExp ? "Run" : "Save and run"}</button>
      <span class="hint">${isRef ? "This is the reference itself." : running() ? "Another run is active." : `With ${esc(exp.reference)} on the same songs; charts computed before are reused.`}</span></div>

    <h3>Review line by line</h3>
    <p class="hint">Where this configuration loses note score, on 3 train songs in different languages.</p>
    <div class="actions"><button class="quiet" id="review" ${L.problems.length ? "disabled" : ""}>Review</button></div>

    <h3>Results</h3>
    <div id="cfg-results">${resultRows(run.results.filter(r => (r.kind === "experiment" && r.experiment === ui.exp) || r.kind === "review").slice(0, 8))}</div>
    <div class="actions"><button class="quiet" id="all-results">All results</button></div>`;
  $$(".chip button", el).forEach(b => b.onclick = () => { const before = [...ui.overrides]; ui.overrides.splice(+b.dataset.i, 1); loadLayout(before); });
  if ($("#reset", el)) $("#reset", el).onclick = () => { ui.overrides = baseOverrides(); loadLayout(); };
  $("#exp", el).onchange = e => { ui.exp = e.target.value; renderInspector(); };
  bindSeg($("[data-seg=size]", el), v => { ui.size = v; renderInspector(); });
  $("#run", el).onclick = () => runConfiguration(inExp);
  $("#review", el).onclick = () => start({cmd: "review", overrides: ui.overrides});
  $("#all-results", el).onclick = openResults;
  bindResults($("#cfg-results", el));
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

function renderStep(s) {
  const el = $("#inspector"), d = ui.layout.defaults[s.id] || {enabled: true, use: s.use};
  const groups = plan.groups.filter(g => g.params.some(p => p.startsWith(s.id + ".")) || g.with.some(w => w.startsWith(s.id + ".")));
  const tuned = run.results.filter(r => r.kind === "tuning" && (r.groups || []).some(n => groups.some(g => g.name === n))).slice(0, 6);
  const others = (s.gaps || []).filter(g => g.status === "ok" || g.status === "unused").length;
  const kv = o => Object.entries(o).map(([k, v]) => `<code>${esc(v)}</code>${k !== v ? ` <span class="muted">${esc(k)}</span>` : ""}`).join("<br>") || "–";
  const fmt = v => typeof v === "string" ? v : typeof v === "number" && !Number.isInteger(v) ? String(+v.toFixed(4)) : JSON.stringify(v);
  const space = sp => !sp ? "" : Array.isArray(sp) ? sp.map(fmt).join(" | ") : `${sp.low} … ${sp.high}${sp.log ? " (log)" : ""}`;
  el.innerHTML = `
    <div class="head"><h2>${esc(s.id)}</h2><span class="grow"></span><button class="quiet" id="close-step" title="Esc">Close</button></div>
    <div class="actions">
      <label class="switch"><input type="checkbox" id="on" ${s.enabled ? "checked" : ""}> runs</label>
      ${s.alternatives.length > 1 ? `<select id="use" title="engine">${s.alternatives.map(a => `<option${a === s.use ? " selected" : ""}>${esc(a)}</option>`).join("")}</select>` : ""}
    </div>
    <p class="hint">${!s.enabled ? "Switched off." : others ? `Fits in ${others} other place${others > 1 ? "s" : ""}: the marks on the rail. Click one or drag the step.` : "Fits nowhere else."}
      ${s.use !== d.use ? " A swapped engine takes its values from config.yaml." : ""}</p>
    ${[...s.problems.map(p => `<div class="alert bad">${esc(p)}</div>`), ...s.notes.map(p => `<div class="alert warn">${esc(p)}</div>`)].join("")}
    <dl class="io"><dt>reads</dt><dd>${kv(s.inputs)}</dd><dt>writes</dt><dd>${kv(s.outputs)}</dd></dl>

    <h3>Values</h3>
    ${s.params.length ? `<table class="params">${s.params.map(p => {
      const set = overrideFor(s.id, p.name);
      return `<tr class="${set ? "set" : ""}"><td title="${esc(p.doc || "")}">${esc(p.name)}<span class="sp">${esc(space(p.space))}</span></td>
        <td class="v"><input data-p="${esc(p.name)}" value="${esc(fmt(p.value))}"></td>
        <td class="x">${set ? `<button data-reset="${esc(p.name)}" title="Back to config.yaml">×</button>` : ""}</td></tr>`;
    }).join("")}</table>` : `<p class="hint">No values.</p>`}

    <h3>Tune</h3>
    ${groups.length ? `<div class="checklist">${groups.map(g => `<label><input type="checkbox" value="${esc(g.name)}" ${ui.groups.has(g.name) ? "checked" : ""}>
        <span>${esc(g.name)} <span class="muted">${esc(g.params.length)} value${g.params.length > 1 ? "s" : ""}${g.with.length ? `, with ${esc(g.with.join(" "))}` : ""}</span></span></label>`).join("")}</div>
      <div class="field"><span>Songs</span>${seg("tsize", sizes(plan.tuning_songs), ui.size)}</div>
      <div class="actions"><button class="go" id="tune" ${running() ? "disabled" : ""}>Tune</button>
        <span class="hint">${running() ? "Another run is active." : "Tunes config.yaml's values (not these overrides); adopt stays a separate step."}</span></div>`
    : `<p class="hint">No tuning group covers this step (experiments.yaml, tuning: groups).</p>`}
    ${tuned.length ? `<h3>Tuning results</h3><div id="step-results">${resultRows(tuned)}</div>` : ""}`;
  $("#close-step", el).onclick = () => { ui.sel = null; renderChain(); renderInspector(); };
  $("#on", el).onchange = e => setOverride(s.id, "enabled", e.target.checked === d.enabled ? null : `${s.id}.enabled=${e.target.checked}`);
  if ($("#use", el)) $("#use", el).onchange = e => setOverride(s.id, "use", e.target.value === d.use ? null : `${s.id}.use=${e.target.value}`);
  $$("input[data-p]", el).forEach(inp => {
    const commit = () => { const p = s.params.find(x => x.name === inp.dataset.p); if (inp.value === fmt(p.value)) return;
      setOverride(s.id, p.name, `${s.id}.${p.name}=${inp.value}`); };
    inp.onkeydown = e => { if (e.key === "Enter") commit(); if (e.key === "Escape") { inp.value = fmt(s.params.find(x => x.name === inp.dataset.p).value); inp.blur(); } };
    inp.onblur = commit;
  });
  $$("button[data-reset]", el).forEach(b => b.onclick = () => setOverride(s.id, b.dataset.reset, null));
  $$(".checklist input", el).forEach(c => c.onchange = () => { c.checked ? ui.groups.add(c.value) : ui.groups.delete(c.value); });
  if ($("[data-seg=tsize]", el)) bindSeg($("[data-seg=tsize]", el), v => { ui.size = v; renderStep(s); });
  if ($("#tune", el)) $("#tune", el).onclick = () => {
    const picked = groups.filter(g => ui.groups.has(g.name)).map(g => g.name);
    if (!picked.length) return toast("Tick one or more groups");
    start({cmd: "tune", groups: picked, songs: ui.size});
  };
  if ($("#step-results", el)) bindResults($("#step-results", el));
}
document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  if (drag) return cancelDrag();
  if (!$("#sheet").hidden) return closeSheet();
  if (ui.sel && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { ui.sel = null; renderChain(); renderInspector(); }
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
