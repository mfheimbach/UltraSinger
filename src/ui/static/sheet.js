// The sheet over the bench: results, reports, logs, the plan editor (evaluation/plan.py).
import {$, $$, esc, get, post, toast} from "./api.js";
import {bindResults, resultRows, start} from "./configuration.js";
import {reloadPlan} from "./main.js";
import {render} from "./pipeline.js";
import {colourLog} from "./runs.js";
import {S} from "./state.js";

// ---------------------------------------------------------------- sheet: results, reports, logs, the plan
export function openSheet(title, body, actions = "") {
  $("#sheet-title").textContent = title; $("#sheet-body").innerHTML = body; $("#sheet-actions").innerHTML = actions;
  $("#sheet").hidden = false; $("#sheet-close").focus();
}
export function closeSheet() {
  if (planEdit && planDirty() && !confirm("Drop the unsaved changes to the plan?")) return;
  planEdit = false; $("#sheet").hidden = true;
}
$("#sheet-close").onclick = closeSheet;
$("#sheet").onclick = e => { if (e.target.id === "sheet") closeSheet(); };

export let kindFilter = "all";
export function openResults() {
  const kinds = ["all", ...new Set(S.run.results.map(r => r.kind))];
  const rows = S.run.results.filter(r => kindFilter === "all" || r.kind === kindFilter);
  openSheet("Results", `<div class="filters">${kinds.map(k => `<button aria-pressed="${k === kindFilter}" data-k="${k}">${k}</button>`).join("")}</div>${resultRows(rows)}`);
  $$(".filters button").forEach(b => b.onclick = () => { kindFilter = b.dataset.k; openResults(); });
  bindResults($("#sheet-body"));
}
$("#open-results").onclick = openResults;

export async function openResult(path) {
  const r = S.run.results.find(x => x.path === path) || {name: path, kind: ""};
  const url = `/api/file?path=${encodeURIComponent(path)}`;
  const back = `<button class="quiet" id="back">All results</button>`;
  if (path.endsWith(".html")) {
    openSheet(r.name, `<iframe src="${url}"></iframe>`, `<a class="quiet" href="${url}" target="_blank" rel="noopener">Open in a tab</a>${back}`);
  } else {
    let body; try { const t = await (await get(url)).text(); body = path.endsWith(".md") ? md(t) : `<pre class="log">${esc(t)}</pre>`; }
    catch (e) { body = `<p class="muted">${esc(e.message)}</p>`; }
    let actions = back;
    if (r.kind === "tuning") actions = `<a class="quiet" href="${url.replace("report.md", "candidate.yaml")}" target="_blank">candidate.yaml</a>` + actions;
    if (r.kind === "experiment" && Object.keys(S.plan.metric_variants).length)
      actions = `<button class="quiet" id="rescore" title="The stored charts under every metric variant of the plan">Rescore with metric variants</button>` + actions;
    openSheet(r.name, body, actions);
    if ($("#rescore")) $("#rescore").onclick = () => start({cmd: "rescore", name: r.experiment});
  }
  $("#back").onclick = openResults;
}
export async function openLog(path, name) {
  try { openSheet(name, `<pre class="log" style="max-height:none">${colourLog(await (await get(`/api/log?path=${encodeURIComponent(path)}&n=400`)).text())}</pre>`); }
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
