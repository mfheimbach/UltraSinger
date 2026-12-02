// UltraSinger workbench: reads /api/*, starts runs through /api/start. No logic beyond showing and asking.
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
let plan = null, state = null, logPath = null, kindFilter = "all", openedPath = null;

async function get(url) { const r = await fetch(url); if (!r.ok) throw new Error((await r.json()).error || r.status); return r; }
async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json", "X-Ultrasinger": "1"},
                              body: JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 4000); }
const when = t => new Date(t * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});

// ---- tabs
function showTab(name) {
  document.querySelectorAll("nav button").forEach(x => x.setAttribute("aria-selected", x.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(s => s.hidden = s.id !== "tab-" + name);
  history.replaceState(null, "", "#" + name);
}
document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
const TABS = ["runs", "pipeline", "plan", "results", "metrics"];
const fromHash = () => { if (TABS.includes(location.hash.slice(1))) showTab(location.hash.slice(1)); };
window.addEventListener("hashchange", fromHash); fromHash();

// ---- markdown (the reports' subset: headings, tables, lists, paragraphs, `code`, **bold**)
function md(text) {
  const inline = s => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const out = []; const lines = text.split("\n"); let i = 0;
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

// ---- runs tab
function barRows(bars) {
  return `<div class="bars">${bars.map(([frac, nums, text]) => {
    const track = frac === null ? `<div class="track pulse"></div>`
      : `<div class="track"><div class="fill${frac >= 1 ? " full" : ""}" style="width:${Math.round(frac * 100)}%"></div></div>`;
    return `<div class="barrow">${track}<span>${esc(nums)}</span><span class="bartext" title="${esc(text)}">${esc(text)}</span></div>`;
  }).join("")}</div>`;
}
function renderActive() {
  const a = state.active, el = $("#active-body");
  if (!a) { el.innerHTML = `<span class="muted">No run active.</span>`; return; }
  el.innerHTML = `<div><b>us ${esc((a.command || []).join(" "))}</b> <span class="muted">pid ${a.pid} · since ${esc(a.started)}</span></div>
    ${state.bars ? barRows(state.bars) : `<p class="muted">no progress yet</p>`}
    <button class="btn secondary" id="stop">Stop</button> <button class="btn danger" id="stop-now">Stop now</button>
    <span class="hint">Stop: running songs finish, the store is saved. Stop now: at once. Rerun the same command to resume.</span>`;
  $("#stop").onclick = () => stop(false); $("#stop-now").onclick = () => stop(true);
  if (a.log && logPath !== a.log) logPath = a.log;
}
async function stop(now) {
  if (now && !confirm("Stop the run and its workers at once?")) return;
  try { await post("/api/stop", {now}); toast(now ? "stopped" : "stopping after the running songs"); } catch (e) { toast(e.message); }
}
async function renderLog() {
  let box = $("#logbox");
  if (!logPath) { if (box) box.remove(); return; }
  if (!box) { box = document.createElement("div"); box.id = "logbox"; $("#active").appendChild(box); }
  try {
    const t = await (await get(`/api/log?path=${encodeURIComponent(logPath)}&n=120`)).text();
    const html = t.split("\n").map(l => / (ERROR|CRITICAL) /.test(l) ? `<span class="e">${esc(l)}</span>`
      : / WARNING /.test(l) ? `<span class="w">${esc(l)}</span>` : esc(l)).join("\n");
    const atEnd = box.firstChild && box.firstChild.scrollTop + box.firstChild.clientHeight >= box.firstChild.scrollHeight - 20;
    box.innerHTML = `<h2 style="margin-top:12px">Log <span class="muted">${esc(logPath)}</span></h2><pre class="log">${html}</pre>`;
    const pre = $("pre.log", box); if (atEnd || !box.dataset.seen) pre.scrollTop = pre.scrollHeight; box.dataset.seen = 1;
  } catch (e) { box.innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
}
function renderRuns() {
  $("#runs").innerHTML = state.runs.map(r => `<li data-path="${esc(r.path)}"${r.path === logPath ? ' class="sel"' : ""}>${esc(r.name)}</li>`).join("")
    || `<li class="muted">none yet</li>`;
  $("#runs").querySelectorAll("li[data-path]").forEach(li => li.onclick = () => { logPath = li.dataset.path; renderRuns(); renderLog(); });
}
function fillForms() {
  const exps = Object.keys(plan.experiments), sizes = [...plan.songs_choices.map(n => [n, `${n} songs`]), ["", "plan's size"]];
  document.querySelectorAll("select[name=name]").forEach(s => s.innerHTML = exps.map(n => `<option>${esc(n)}</option>`).join(""));
  document.querySelectorAll("select.sizes").forEach(s => s.innerHTML = sizes.map(([v, t]) => `<option value="${v}">${t}</option>`).join(""));
  $("#groups").innerHTML = plan.groups.map(g => `<label><input type="checkbox" value="${esc(g.name)}"> ${esc(g.name)}
     ${g.with.length ? `<span class="tag">with ${esc(g.with.join(" "))}</span>` : ""}</label>`).join("");
  $("#variants").innerHTML = Object.entries(plan.metric_variants).map(([n, v]) =>
    `<label title="${esc(JSON.stringify(v))}"><input type="checkbox" value="${esc(n)}"> ${esc(n)}</label>`).join("") || `<span class="muted">none declared</span>`;
  const songs = () => { const f = $("#song-filter").value.toLowerCase();
    $("#songs").innerHTML = plan.train.filter(s => s.toLowerCase().includes(f)).slice(0, 300)
      .map(s => `<label><input type="checkbox" value="${esc(s)}"> ${esc(s)}</label>`).join("") || `<span class="muted">no train songs (catalog?)</span>`; };
  $("#song-filter").oninput = songs; songs();
  const hint = () => { const e = plan.experiments[$("#form-exp select[name=name]").value];
    $("[data-hint=exp]").textContent = e ? `${e.songs.split}, ${e.songs.n ?? "all"} songs · ${e.configs.join(", ") || "replicates"}` : ""; };
  $("#form-exp select[name=name]").onchange = hint; hint();
}
const ticked = el => [...el.querySelectorAll("input:checked")].map(i => i.value);
async function start(body) {
  try { const r = await post("/api/start", body); toast(`started: us ${r.command.join(" ")}`); logPath = r.log; refresh(); }
  catch (e) { toast(e.message); }
}
$("#form-exp").onsubmit = e => { e.preventDefault(); const f = e.target; start({cmd: "exp", name: f.elements.name.value, songs: f.elements.songs.value}); };
$("#form-tune").onsubmit = e => { e.preventDefault(); const g = ticked($("#groups"));
  if (!g.length) return toast("tick one or more groups"); start({cmd: "tune", groups: g, songs: e.target.elements.songs.value}); };
$("#form-rescore").onsubmit = e => { e.preventDefault(); start({cmd: "rescore", name: e.target.elements.name.value, variants: ticked($("#variants"))}); };
$("#form-review").onsubmit = e => { e.preventDefault(); start({cmd: "review", review_songs: ticked($("#songs"))}); };

// ---- results tab
function renderResults() {
  const kinds = ["all", ...new Set(state.results.map(r => r.kind))];
  $("#kinds").innerHTML = kinds.map(k => `<button aria-pressed="${k === kindFilter}" data-k="${k}">${k}</button>`).join("");
  $("#kinds").querySelectorAll("button").forEach(b => b.onclick = () => { kindFilter = b.dataset.k; renderResults(); });
  const rows = state.results.filter(r => kindFilter === "all" || r.kind === kindFilter);
  $("#results").innerHTML = rows.map(r => `<li data-path="${esc(r.path)}"${r.path === openedPath ? ' class="sel"' : ""}>
    <span class="kind">${r.kind}</span><span>${esc(r.name)}</span><span class="time">${when(r.time)}</span></li>`).join("") || `<li class="muted">nothing yet</li>`;
  $("#results").querySelectorAll("li[data-path]").forEach(li => li.onclick = () => openResult(li.dataset.path));
  $("#rescores").innerHTML = state.results.filter(r => r.kind === "rescore").map(r =>
    `<li data-path="${esc(r.path)}"><span>${esc(r.name)}</span><span class="time">${when(r.time)}</span></li>`).join("") || `<li class="muted">none yet</li>`;
  $("#rescores").querySelectorAll("li[data-path]").forEach(li => li.onclick = () => { showTab("results"); openResult(li.dataset.path); });
}
async function openResult(path) {
  openedPath = path; renderResults();
  const v = $("#viewer"), url = `/api/file?path=${encodeURIComponent(path)}`;
  if (path.endsWith(".html")) { v.innerHTML = `<p><a href="${url}" target="_blank" rel="noopener">open in its own tab</a></p><iframe src="${url}"></iframe>`; return; }
  try { const t = await (await get(url)).text(); v.innerHTML = path.endsWith(".md") ? md(t) : `<pre class="log">${esc(t)}</pre>`;
    if (path.startsWith("tuning/")) v.insertAdjacentHTML("beforeend", `<p><a href="/api/file?path=${encodeURIComponent(path.replace("report.md", "candidate.yaml"))}" target="_blank">candidate.yaml</a></p>`); }
  catch (e) { v.innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
}

// ---- metrics tab
function renderMetrics() {
  const kv = o => `<table class="kv">${Object.entries(o).map(([k, v]) => `<tr><td>${esc(k)}</td><td><code>${esc(JSON.stringify(v))}</code></td></tr>`).join("")}</table>`;
  const withParams = Object.fromEntries(Object.entries(plan.metrics).filter(([, v]) => Object.keys(v).length));
  $("#metric-params").innerHTML = `<p>objective: <code>${esc(JSON.stringify(plan.objective))}</code></p>` + kv(withParams)
    + `<p class="hint">Families without parameters: ${esc(Object.keys(plan.metrics).filter(k => !(k in withParams)).join(", "))}.</p>`;
  $("#metric-variants").innerHTML = Object.keys(plan.metric_variants).length ? kv(plan.metric_variants) : `<p class="muted">none declared</p>`;
}

// ---- pipeline tab: the configuration's steps; moves, switches and engine swaps become overrides
let pl = {overrides: [], layout: null, sel: null, base: ""};
const kindOf = (o, step) => {                       // which override slot an override fills for a step
  if (o === "-" + step) return "enabled";
  const m = o.match(/^([\w.]+)\.(after|before|enabled|use)=/);
  return m && m[1] === step ? (m[2] === "before" ? "after" : m[2]) : null;
};
function setOverride(step, kind, value) {          // replace the step's override of that kind (null: drop it)
  const before = [...pl.overrides];
  pl.overrides = pl.overrides.filter(o => kindOf(o, step) !== kind);
  if (value !== null) pl.overrides.push(value);
  loadLayout(before);
}
async function loadLayout(fallback = null) {
  try { pl.layout = await post("/api/pipeline", {overrides: pl.overrides}); }
  catch (e) { toast(e.message); if (fallback) { pl.overrides = fallback; renderPipeline(); } return; }
  if (pl.sel && !pl.layout.steps.some(s => s.id === pl.sel)) pl.sel = null;
  renderPipeline();
}
function fillPipelineBase() {
  const opts = [["", "the configuration (config.yaml)"]];
  for (const [e, x] of Object.entries(plan.experiments))
    for (const c of x.configs) opts.push([`${e}/${c}`, `${e} · ${c}`]);
  $("#pl-base").innerHTML = opts.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
  $("#pl-base").value = opts.some(([v]) => v === pl.base) ? pl.base : "";
  $("#pl-save select[name=experiment]").innerHTML = Object.entries(plan.experiments).filter(([, x]) => x.configs.length)
    .map(([e]) => `<option>${esc(e)}</option>`).join("");
}
$("#pl-base").onchange = e => { pl.base = e.target.value; const [ex, c] = pl.base.split("/");
  pl.overrides = pl.base ? [...plan.experiments[ex].overrides[c]] : []; pl.sel = null; loadLayout(); };
$("#pl-reset").onclick = () => { pl.overrides = pl.base ? [...plan.experiments[pl.base.split("/")[0]].overrides[pl.base.split("/")[1]]] : []; loadLayout(); };

function renderPipeline() {
  const L = pl.layout; if (!L) return;
  $("#pl-overrides").innerHTML = pl.overrides.map((o, i) => `<span class="chip">${esc(o)}<button data-i="${i}" title="remove">×</button></span>`).join("")
    || `<span class="muted">no overrides: the configuration as it is</span>`;
  $("#pl-overrides").querySelectorAll("button").forEach(b => b.onclick = () => { const before = [...pl.overrides];
    pl.overrides.splice(+b.dataset.i, 1); loadLayout(before); });
  $("#pl-problems").innerHTML = (L.problems.length ? `<div class="alert bad"><b>Does not run:</b><pre>${esc(L.problems.join("\n"))}</pre></div>` : "")
    + (L.notes.length ? `<div class="alert warn"><b>No effect:</b><pre>${esc(L.notes.join("\n"))}</pre></div>` : "");
  const sel = L.steps.find(s => s.id === pl.sel && s.enabled), gaps = sel ? sel.gaps : null;
  const gap = i => { const g = gaps[i]; return g ? `<li class="gap ${g.status}" data-gap="${i}" title="${g.status === "no" ? "an input would be missing" :
    g.status === "here" ? "where it is now" : (g.after ? "after " + g.after : "at the start") + (g.status === "unused" ? ": nothing reads its output" : "")}"></li>` : ""; };
  // gap k: before the k-th other enabled step (the last one: after all); the selected step's own gap is
  // the step itself, so a gap always sits right where the step would land
  let html = "", k = 0, n = 0;
  for (const s of L.steps) {
    if (gaps && s.enabled && s.id !== pl.sel) { if (gaps[k].status !== "here") html += gap(k); k++; }
    const eng = s.alternatives.length > 1 ? `<span class="badge eng" title="engines: ${esc(s.alternatives.join(", "))}">${s.alternatives.length} engines</span>` : "";
    const io = `${Object.values(s.inputs).join(", ") || "–"} → ${Object.values(s.outputs).join(", ")}`;
    html += `<li class="step${s.enabled ? "" : " off"}${s.id === pl.sel ? " sel" : ""}" data-id="${esc(s.id)}" draggable="${s.enabled}">
      <span class="n">${s.enabled ? ++n : ""}</span>
      <span><span class="name">${esc(s.id)}</span>${s.use !== s.id ? ` <span class="use">→ ${esc(s.use)}</span>` : ""}<span class="io">${esc(io)}</span></span>
      <span>${s.problems.length ? `<span class="badge bad">missing input</span>` : ""}${s.notes.length ? `<span class="badge warn">no effect</span>` : ""}${eng}
        ${s.enabled ? "" : `<span class="badge eng">off</span>`}</span></li>`;
  }
  if (gaps && gaps[k] && gaps[k].status !== "here") html += gap(k);
  $("#pl-steps").innerHTML = html;
  $("#pl-steps").querySelectorAll(".step").forEach(li => {
    li.onclick = () => { pl.sel = pl.sel === li.dataset.id ? null : li.dataset.id; renderPipeline(); };
    li.ondragstart = e => { pl.sel = li.dataset.id; e.dataTransfer.setData("text/plain", li.dataset.id); e.dataTransfer.effectAllowed = "move";
      setTimeout(renderPipeline, 0); };
  });
  $("#pl-steps").querySelectorAll(".gap.ok, .gap.unused").forEach(g => {
    g.onclick = () => moveTo(+g.dataset.gap);
    g.ondragover = e => { e.preventDefault(); g.classList.add("drop"); };
    g.ondragleave = () => g.classList.remove("drop");
    g.ondrop = e => { e.preventDefault(); moveTo(+g.dataset.gap); };
  });
  renderDetail();
}
function moveTo(i) {                                 // land right before the next other step (the last gap: after all)
  const s = pl.layout.steps.find(x => x.id === pl.sel), rest = pl.layout.order.filter(id => id !== s.id);
  setOverride(s.id, "after", i < rest.length ? `${s.id}.before=${rest[i]}` : `${s.id}.after=${rest[rest.length - 1]}`);
}
function renderDetail() {
  const s = pl.layout.steps.find(x => x.id === pl.sel), el = $("#pl-detail");
  if (!s) { el.innerHTML = `<p class="muted">Click a step (or drag it): the gaps show where it can go.</p>`; return; }
  const d = pl.layout.defaults[s.id] || {enabled: true, use: s.use};
  const kv = o => Object.entries(o).map(([k, v]) => `${esc(k)}: ${esc(v)}`).join("<br>") || "–";
  const okGaps = (s.gaps || []).filter(g => g.status === "ok" || g.status === "unused").length;
  el.innerHTML = `<h2>${esc(s.id)}</h2>
    <label><input type="checkbox" id="pl-on" ${s.enabled ? "checked" : ""}> runs</label>
    ${s.alternatives.length > 1 ? `<label>Engine <select id="pl-use">${s.alternatives.map(a => `<option${a === s.use ? " selected" : ""}>${esc(a)}</option>`).join("")}</select></label>` : ""}
    <dl><dt>stage</dt><dd>${esc(s.use)}</dd><dt>reads</dt><dd>${kv(s.inputs)}</dd><dt>writes</dt><dd>${kv(s.outputs)}</dd></dl>
    ${s.enabled ? `<p class="hint">${okGaps ? `${okGaps} other place${okGaps > 1 ? "s" : ""} where it runs: click a coloured gap or drag the step there.` : "It can run nowhere else."}</p>`
                : `<p class="hint">Switched off: switch it on to see where it can go.</p>`}
    ${[...s.problems.map(p => `<div class="alert bad">${esc(p)}</div>`), ...s.notes.map(p => `<div class="alert warn">${esc(p)}</div>`)].join("")}`;
  $("#pl-on").onchange = e => setOverride(s.id, "enabled", e.target.checked === d.enabled ? null : (e.target.checked ? `${s.id}.enabled=true` : `-${s.id}`));
  if ($("#pl-use")) $("#pl-use").onchange = e => setOverride(s.id, "use", e.target.value === d.use ? null : `${s.id}.use=${e.target.value}`);
}
$("#pl-save").onsubmit = async e => {
  e.preventDefault(); const f = e.target;
  if (pl.layout && pl.layout.problems.length && !confirm("This configuration does not run (missing inputs). Add it anyway?")) return;
  try { await ensurePlanText(); const r = await post("/api/plan/add", {text: $("#plan-text").value, experiment: f.elements.experiment.value,
          name: f.elements.cname.value, overrides: pl.overrides});
        $("#plan-text").value = r.text; planDirty(); showTab("plan"); planMsg("warn", `Added ${f.elements.cname.value} to ${f.elements.experiment.value}: check and save.`);
        const at = r.text.indexOf(`${f.elements.cname.value}: [`); if (at >= 0) selectText(at, r.text.indexOf("\n", at));
  } catch (err) { toast(err.message); }
};

// ---- plan tab: experiments.yaml as text
let planVersion = null, planLoaded = "";
function planMsg(kind, text) { $("#plan-msg").innerHTML = text ? `<div class="alert ${kind}"><pre>${esc(text)}</pre></div>` : ""; }
function planDirty() { const d = $("#plan-text").value !== planLoaded; $("#plan-state").textContent = d ? "unsaved changes" : "saved"; return d; }
async function loadPlanText() {
  const r = await (await get("/api/plan/text")).json();
  planVersion = r.version; planLoaded = r.text; $("#plan-text").value = r.text; $("#plan-name").textContent = r.path; planDirty(); planMsg();
}
async function ensurePlanText() { if (planVersion === null) await loadPlanText(); }
function selectText(start, end) {                   // select and scroll it into the middle of the box
  const t = $("#plan-text"), line = t.value.slice(0, start).split("\n").length - 1;
  const lh = parseFloat(getComputedStyle(t).lineHeight) || 19;
  t.focus(); t.setSelectionRange(start, end); t.scrollTop = Math.max(0, line * lh - t.clientHeight / 2);
}
function markLine(msg) {                            // a YAML error names its line: select it
  const m = msg.match(/line (\d+)/); if (!m) return;
  const lines = $("#plan-text").value.split("\n"), n = +m[1] - 1;
  const start = lines.slice(0, n).join("\n").length + (n ? 1 : 0);
  selectText(start, start + (lines[n] || "").length);
}
async function planCheck() {
  try { await post("/api/plan/check", {text: $("#plan-text").value}); planMsg("good", "OK: every configuration and tuning group builds and type-checks."); return true; }
  catch (e) { planMsg("bad", e.message); markLine(e.message); return false; }
}
async function planSave() {
  try { const r = await post("/api/plan/save", {text: $("#plan-text").value, version: planVersion});
        planVersion = r.version; planLoaded = $("#plan-text").value; planDirty(); planMsg("good", "Saved (the previous file is under results/plans/).");
        plan = await (await get("/api/plan")).json(); fillForms(); renderMetrics(); fillPipelineBase(); loadLayout(); }
  catch (e) { planMsg("bad", e.message); markLine(e.message); }
}
$("#plan-check").onclick = planCheck;
$("#plan-save").onclick = planSave;
$("#plan-reload").onclick = async () => { if (planDirty() && !confirm("Drop the unsaved changes?")) return; await loadPlanText(); };
$("#plan-text").oninput = planDirty;
$("#plan-text").onkeydown = e => {
  if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); planSave(); }
  if (e.key === "Tab") { e.preventDefault(); document.execCommand("insertText", false, "  "); }
};
window.addEventListener("beforeunload", e => { if (planVersion !== null && planDirty()) e.preventDefault(); });

// ---- loop
async function refresh() {
  try { state = await (await get("/api/state")).json(); $("#status").textContent = state.active ? "run active" : "idle"; }
  catch (e) { $("#status").textContent = "server not reachable"; return; }
  renderActive(); renderRuns(); renderResults(); renderLog();
  for (const id of ["#form-exp", "#form-tune"]) {               // one locked run at a time
    const b = $(id + " button[type=submit]"); b.disabled = !!state.active;
    b.title = state.active ? "another run is active" : "";
  }
}
(async () => {
  plan = await (await get("/api/plan")).json();
  fillForms(); renderMetrics(); fillPipelineBase(); loadLayout(); loadPlanText();
  await refresh(); setInterval(refresh, 2000);
})();
