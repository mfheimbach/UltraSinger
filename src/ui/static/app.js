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
const fromHash = () => { if (["runs", "results", "metrics"].includes(location.hash.slice(1))) showTab(location.hash.slice(1)); };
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
  fillForms(); renderMetrics(); await refresh(); setInterval(refresh, 2000);
})();
