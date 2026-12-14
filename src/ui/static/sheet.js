// The places other than the bench (nav.js): Results (graphs, lines, history, reports, logs) and the plan
// editor (evaluation/plan.py); songs.js and lab.js draw Songs and Metrics into the same area.
import {$, $$, LOWER_BETTER, SHARE, esc, fmtci, fmtd, fmtv, get, post, toast, tone} from "./api.js";
import {bindResults, resultRows, start} from "./configuration.js";
import {reloadPlan} from "./main.js";
import {render} from "./pipeline.js";
import {guard, registerPlace, showPlace} from "./nav.js";
import {colourLog} from "./runs.js";
import {bindReportSongs, reportSongs} from "./songlines.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- a place: its title, actions, body
const SUBS = {results: [["graphs", "Graphs"], ["lines", "Lines"], ["history", "History"]]};
export function openSheet(title, body, actions = "", wide = false, place = "results", sub = null) {
  if (!showPlace(place, sub)) return false;
  $("#sheet-title").textContent = title; $("#sheet-body").innerHTML = body; $("#sheet-actions").innerHTML = actions;
  $(".sheet-panel").classList.toggle("wide", wide);
  $("#sheet-body").classList.toggle("flush", wide === "flush");
  const subs = SUBS[place], el = $("#sheet-sub");
  el.hidden = !subs;
  el.innerHTML = subs ? subs.map(([k, label]) => `<button data-sub="${k}" aria-pressed="${k === sub}">${label}</button>`).join("") : "";
  $$("button[data-sub]", el).forEach(b => b.onclick = () => openResultsPlace(b.dataset.sub));
  return true;
}
export function closeSheet() { showPlace("bench"); }
guard((from, to) => from !== "plan" || to === "plan" || !planEdit || !planDirty() || confirm("Drop the unsaved changes to the plan?"));

export function openResultsPlace(sub) {
  if (sub === "lines") return openLines();
  if (sub === "history") return openResults();
  return openStepReport();
}
registerPlace("results", openResultsPlace);
registerPlace("plan", () => openPlan());

export let kindFilter = "all";
export function openResults() {
  const kinds = ["all", ...new Set(S.run.results.map(r => r.kind))];
  const rows = S.run.results.filter(r => kindFilter === "all" || r.kind === kindFilter);
  openSheet("Results", `<div class="filters">${kinds.map(k => `<button aria-pressed="${k === kindFilter}" data-k="${k}">${k}</button>`).join("")}</div>${resultRows(rows)}`, "", false, "results", "history");
  $$(".filters button").forEach(b => b.onclick = () => { kindFilter = b.dataset.k; openResults(); });
  bindResults($("#sheet-body"));
}

export async function openResult(path) {
  const r = S.run.results.find(x => x.path === path) || {name: path, kind: ""};
  const url = `/api/file?path=${encodeURIComponent(path)}`;
  const back = `<button class="quiet" id="back">All results</button>`;
  if (path.endsWith(".html")) {
    openSheet(r.name, `<iframe src="${url}"></iframe>`, `<a class="quiet" href="${url}" target="_blank" rel="noopener">Open in a tab</a>${back}`, "flush", "results", "history");
  } else {
    let body; try { const t = await (await get(url)).text(); body = path.endsWith(".md") ? md(t) : `<pre class="log">${esc(t)}</pre>`; }
    catch (e) { body = `<p class="muted">${esc(e.message)}</p>`; }
    if (r.kind === "experiment") body = (await reportSongs(path)) + `<h3>Report</h3>` + body;   // songs first: each opens its lines
    let actions = back;
    if (r.kind === "tuning") actions = `<a class="quiet" href="${url.replace("report.md", "candidate.yaml")}" target="_blank">candidate.yaml</a>` + actions;
    if (r.kind === "experiment" && Object.keys(S.plan.metric_variants).length)
      actions = `<button class="quiet" id="rescore" title="The stored charts under every metric variant of the plan">Rescore with metric variants</button>` + actions;
    openSheet(r.name, body, actions, r.kind === "experiment", "results", "history");
    if (r.kind === "experiment") bindReportSongs($("#sheet-body"), r.experiment);
    if ($("#rescore")) $("#rescore").onclick = () => start({cmd: "rescore", name: r.experiment});
  }
  $("#back").onclick = openResults;
}
export async function openLog(path, name) {
  try { openSheet(name, `<pre class="log" style="max-height:none">${colourLog(await (await get(`/api/log?path=${encodeURIComponent(path)}&n=400`)).text())}</pre>`, "", false, "results", "history"); }
  catch (e) { toast(e.message); }
}

// the plan as text: check, save (old file kept), reload
export let planEdit = false, planVersion = null, planLoaded = "";
export const planDirty = () => planEdit && $("#plan-text") && $("#plan-text").value !== planLoaded;
export async function openPlan() {
  let r; try { r = await (await get("/api/plan/text")).json(); } catch (e) { return toast(e.message); }
  planVersion = r.version; planLoaded = r.text; planEdit = true;
  openSheet(r.path, `<div id="plan-msg"></div><textarea id="plan-text" spellcheck="false" wrap="off"></textarea>
    <p class="muted">Ctrl+S saves. Saving checks every experiment configuration and tuning group first and keeps the previous file
      under results/plans/. A run already going keeps the plan it started with.</p>`,
    `<span id="plan-state" class="muted"></span><button class="quiet" id="plan-check">Check</button><button class="go" id="plan-save">Save</button>`, false, "plan");
  const t = $("#plan-text"); t.value = r.text; planState();
  t.oninput = planState;
  t.onkeydown = e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); planSave(); }
    if (e.key === "Tab") { e.preventDefault(); document.execCommand("insertText", false, "  "); }
  };
  $("#plan-check").onclick = planCheck; $("#plan-save").onclick = planSave;
}
export function planState() { $("#plan-state").textContent = planDirty() ? "Unsaved changes" : ""; }
export function planMsg(kind, text) { $("#plan-msg").innerHTML = text ? `<div class="alert ${kind}">${esc(text)}</div>` : ""; }
export function markLine(msg) {
  const m = msg.match(/line (\d+)/); if (!m) return;
  const t = $("#plan-text"), lines = t.value.split("\n"), n = +m[1] - 1;
  const start = lines.slice(0, n).join("\n").length + (n ? 1 : 0), lh = parseFloat(getComputedStyle(t).lineHeight) || 19;
  t.focus(); t.setSelectionRange(start, start + (lines[n] || "").length); t.scrollTop = Math.max(0, n * lh - t.clientHeight / 2);
}
export async function planCheck() {
  try { await post("/api/plan/check", {text: $("#plan-text").value}); planMsg("good", "Every configuration and tuning group builds and runs."); }
  catch (e) { planMsg("bad", e.message); markLine(e.message); }
}
export async function planSave() {
  try { const r = await post("/api/plan/save", {text: $("#plan-text").value, version: planVersion});
        planVersion = r.version; planLoaded = $("#plan-text").value; planState(); planMsg("good", "Saved. The previous file is under results/plans/.");
        await reloadPlan(); render(); }
  catch (e) { planMsg("bad", e.message); markLine(e.message); }
}
window.addEventListener("beforeunload", e => { if (planDirty()) e.preventDefault(); });

// ---------------------------------------------------------------- markdown (the reports' subset)
export function md(text) {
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

// the step report: per checkpoint kind, its headline metric after every step that writes it (each song and
// the mean), the step's effect on the arrow; notes and the written chart share one panel (both note score)
// ---------------------------------------------------------------- lines: a measured step against the chart, line by line
// (evaluation/lines.py draws them from what the step wrote, stored while measuring: no run)
export const ART = {words: "words", lyrics: "found lyrics", syllables: "syllables", pitch: "pitch curve", notes: "notes", "file.txt": "written chart"};
export const linesUrl = r => `/api/lines?o=${encodeURIComponent(JSON.stringify(ui.overrides))}&pos=${r.position}&step=${encodeURIComponent(r.step)}`;
const lineName = r => `${ART[r.artifact] || r.artifact} after ${r.step}`;
export function openLines(r) {
  const st = ui.steps;
  if (!st || !st.songs.length) {
    return openSheet("Lines", `<p class="lead">No measured steps in this configuration yet.</p><p class="hint">The lines of every step come with a
      measurement: press Measure (top right). Each step's lines then open here, also by clicking its value on the bench.</p>`, "", false, "results", "lines");
  }
  r = r || [...st.steps].reverse().find(x => x.artifact === "file.txt") || st.steps[st.steps.length - 1];
  const opt = (x, i) => { const head = st.headline[x.artifact], m = x.metrics[head];
    return `<option value="${i}"${x === r ? " selected" : ""}>${esc(lineName(x))}: ${fmtv(head, m && m.mean)}</option>`; };
  openSheet("Lines", `<iframe id="lines-frame" title="lines" src="${linesUrl(r)}"></iframe>`,
    `<label class="pick">Checkpoint <select id="lines-pick">${st.steps.map(opt).join("")}</select></label>
     <a class="quiet" id="lines-tab" href="${linesUrl(r)}" target="_blank" rel="noopener">Open in a tab</a>
     `, "flush", "results", "lines");
  $("#lines-pick").onchange = e => {                 // replace, not navigate: Back still closes the sheet
    const x = st.steps[+e.target.value]; $("#lines-frame").contentWindow.location.replace(linesUrl(x)); $("#lines-tab").href = linesUrl(x); };
}

const srMetric = {};                                  // per checkpoint kind: the metric the graph shows
export function openStepReport() {
  const st = ui.steps;
  if (!st || !st.songs.length) {
    return openSheet("Graphs", `<p class="lead">No measured steps in this configuration yet.</p><p class="hint">Measure (top right) scores every step
      against the chart; the graphs of every checkpoint and metric then show here.</p>`, "", false, "results", "graphs");
  }
  const CK = ui.layout.checkpoints, kinds = [];
  for (const r of st.steps) { const k = r.artifact === "file.txt" ? "notes" : r.artifact; if (!kinds.includes(k)) kinds.push(k); }
  const compare = a => (CK.markers.find(m => m.artifact === a) || {}).compare || "";
  const panel = kind => {
    const rows = st.steps.filter(r => (r.artifact === "file.txt" ? "notes" : r.artifact) === kind);
    const names = [...new Set(rows.flatMap(r => Object.keys(r.metrics)))].sort((a, b) => a === st.headline[kind] ? -1 : b === st.headline[kind] ? 1 : a.localeCompare(b));
    const head = names.includes(srMetric[kind]) ? srMetric[kind] : st.headline[kind], share = SHARE.test(head);
    const vals = rows.flatMap(r => Object.values((r.metrics[head] || {songs: {}}).songs)).filter(v => isFinite(v));
    if (!vals.length) return "";
    let lo = Math.min(...vals), hi = Math.max(...vals);
    const span = Math.max(hi - lo, share ? 0.02 : 1), stepv = [0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100]
      .map(x => share ? x : x * 10).find(x => span / x <= 4) || span / 4;
    lo = Math.floor((lo - stepv * 0.3) / stepv) * stepv; hi = Math.ceil((hi + stepv * 0.3) / stepv) * stepv;   // round ticks
    if (share) { lo = Math.max(0, lo); hi = Math.min(1, hi); }
    const W = Math.max(560, Math.min(rows.length * 120 + 120, 1080)), H = rows.length > 1 ? 240 : 180, L = 52, PADX = 64, R = 12, T = 22, B = 58;
    const X = i => L + PADX + (rows.length > 1 ? i * (W - L - R - 2 * PADX) / (rows.length - 1) : (W - L - R - 2 * PADX) / 2);
    const Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
    const ticks = []; for (let v = lo; v <= hi + 1e-9; v += stepv) ticks.push(v);
    const line = song => rows.map((r, i) => { const v = (r.metrics[head] || {songs: {}}).songs[song]; return isFinite(v) ? `${X(i).toFixed(1)},${Y(v).toFixed(1)}` : null; }).filter(Boolean).join(" ");
    const eff = i => {                              // a step's change on this metric: mean over songs against the step before
      if (i === 0) return null;
      const a = rows[i].metrics[head], b = rows[i - 1].metrics[head]; if (!a || !b) return null;
      const d = Object.keys(a.songs).filter(sg => isFinite(a.songs[sg]) && isFinite(b.songs[sg])).map(sg => a.songs[sg] - b.songs[sg]);
      return d.length ? d.reduce((x, y) => x + y, 0) / d.length : null;
    };
    const better = d => Math.abs(d) < 5e-4 ? "" : (d > 0) !== LOWER_BETTER.test(head) ? "up" : "down";
    const mean = rows.map((r, i) => { const m = r.metrics[head]; return m && m.mean !== null ? [X(i), Y(m.mean), m.mean, r] : null; });
    const svg = `<svg class="steplines" width="${W}" height="${H}" role="img" aria-label="${esc(head)} after each step">
      ${ticks.map(v => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/><text class="ax" x="${L - 6}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${fmtv(head, v)}</text>`).join("")}
      ${st.songs.map(sg => `<polyline class="song" points="${line(sg)}"><title>${esc(sg)}</title></polyline>`).join("")}
      <polyline class="mean" points="${mean.filter(Boolean).map(m => `${m[0].toFixed(1)},${m[1].toFixed(1)}`).join(" ")}"/>
      ${mean.map((m, i) => !m ? "" : `<circle class="meanpt" cx="${m[0].toFixed(1)}" cy="${m[1].toFixed(1)}" r="4.5"><title>${esc(m[3].step)}: ${fmtv(head, m[2])}</title></circle>
        <text class="val" x="${m[0].toFixed(1)}" y="${(m[1] - 10).toFixed(1)}" text-anchor="middle">${fmtv(head, m[2])}</text>
        ${eff(i) !== null ? `<text class="eff ${better(eff(i))}" x="${((m[0] + X(i - 1)) / 2).toFixed(1)}" y="${(H - B + 30).toFixed(1)}" text-anchor="middle">${fmtd(head, eff(i))}</text>` : ""}
        <text class="stepname" x="${m[0].toFixed(1)}" y="${(H - B + 16).toFixed(1)}" text-anchor="middle">${esc(m[3].step)}</text>`).join("")}
    </svg>`;
    return `<section class="sr"><h3>${esc(kind === "notes" ? "notes, then the written chart" : kind)}</h3>
      <p class="muted">${esc(compare(kind))}${kind === "notes" ? "; the written chart: " + esc(compare("file.txt")) : ""}. The number under an arrow is the step's change.</p>
      <div class="srbar"><label>Metric <select data-kind="${esc(kind)}">${names.map(m => `<option${m === head ? " selected" : ""}>${esc(m)}</option>`).join("")}</select></label>
        <span class="muted">Lines of:</span>${rows.map(r => `<button class="quiet small" data-line="${st.steps.indexOf(r)}">${esc(r.step)}</button>`).join("")}</div>
      <div class="srplot">${svg}</div></section>`;
  };
  const table = `<table class="srtab"><tr><th>step</th><th>checkpoint</th><th>value</th><th title="Against the previous step that wrote the same thing, same songs; ± the 95% interval (grey: within the songs' noise)">effect</th><th>songs better / worse</th></tr>${st.steps.map((r, i) => {
    const head = st.headline[r.artifact], m = r.metrics[head], e = r.effect;
    return `<tr class="pick" data-line="${i}" title="See its lines"><td>${esc(r.step)}</td><td>${esc(r.artifact)}</td><td class="num">${m ? fmtv(head, m.mean) : "–"} <span class="muted">${esc(head)}</span></td>
      <td class="num ${tone(e)}">${e ? fmtci(head, e) : ""}</td><td class="num">${e ? `${e.better} / ${e.worse}` : ""}</td></tr>`; }).join("")}</table>`;
  openSheet(`Step by step: ${ui.base ? ui.base.replace("/", " / ") : "config.yaml"}`,
    `<p class="muted">Every checkpoint after its step against the chart, on ${st.songs.length} songs (${esc(st.songs.join(", "))}).
      Thin lines are songs, the thick line their mean. Pick any metric of a checkpoint; a step's button (or row) opens its lines.</p>${kinds.map(panel).join("")}<h3>Every step</h3>${table}`,
    "", true, "results", "graphs");
  $$("#sheet-body select[data-kind]").forEach(sel => sel.onchange = () => { srMetric[sel.dataset.kind] = sel.value; const top = $("#sheet-body").scrollTop; openStepReport(); $("#sheet-body").scrollTop = top; });
  $$("#sheet-body [data-line]").forEach(b => b.onclick = () => openLines(st.steps[+b.dataset.line]));
}
