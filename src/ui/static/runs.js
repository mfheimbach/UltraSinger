// The run (evaluation/jobs.py): the strip at the bottom, its bars and log, stop.
import {$, esc, get, post, toast} from "./api.js";
import {running} from "./configuration.js";
import {openLog} from "./sheet.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- run strip and drawer
export function bar(frac) {
  return frac === null || frac === undefined ? `<div class="track pulse"></div>`
    : `<div class="track"><div class="fill${frac >= 1 ? " full" : ""}" style="width:${Math.round(frac * 100)}%"></div></div>`;
}
export function renderStrip() {
  const a = S.run.active, el = $("#strip");
  if (!a) {
    const last = S.run.runs[0];
    el.innerHTML = `<span class="dot"></span><span>No run active.</span>${last ? `<span class="muted">Last: ${esc(last.name)}</span>` : ""}<span class="grow"></span>
      ${last ? `<button class="quiet" id="last-log">Log</button>` : ""}`;
    if (last) $("#last-log").onclick = () => openLog(last.path, last.name);
    if (ui.drawer) toggleDrawer(false);
    return;
  }
  const top = (S.run.bars || [])[0];
  el.innerHTML = `<span class="dot on"></span><span class="cmd" title="us ${esc((a.command || []).join(" "))}">us ${esc((a.command || []).join(" "))}</span>
    ${top ? bar(top[0]) + `<span class="eta" title="${esc(top[2])}">${esc(top[1])} · ${esc(top[2])}</span>` : `<span class="muted">starting</span>`}
    <span class="grow"></span>
    <button class="quiet" id="details">${ui.drawer ? "Hide details" : "Details"}</button>
    <button class="quiet" id="stop">Stop</button><button class="quiet danger" id="stop-now">Stop now</button>`;
  $("#details").onclick = () => toggleDrawer(!ui.drawer);
  $("#stop").onclick = () => stop(false); $("#stop-now").onclick = () => stop(true);
  if (ui.drawer) renderDrawer();
}
export function toggleDrawer(open) { ui.drawer = open; $("#drawer").hidden = !open; if (open) renderDrawer(); if (S.run.active) $("#details").textContent = open ? "Hide details" : "Details"; }
export async function renderDrawer() {
  const a = S.run.active, el = $("#drawer"); if (!a) return;
  const bars = (S.run.bars || []).map(([f, n, t]) => `<div class="barrow">${bar(f)}<span>${esc(n)}</span><span class="bartext" title="${esc(t)}">${esc(t)}</span></div>`).join("");
  let log = "";
  if (a.log) try { log = colourLog(await (await get(`/api/log?path=${encodeURIComponent(a.log)}&n=80`)).text()); } catch (e) { log = esc(e.message); }
  const pre = $("pre.log", el), atEnd = !pre || pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
  el.innerHTML = `<div class="bars">${bars}</div><pre class="log">${log}</pre>`;
  const p2 = $("pre.log", el); if (atEnd) p2.scrollTop = p2.scrollHeight;
}
export const colourLog = t => t.split("\n").map(l => / (ERROR|CRITICAL) /.test(l) ? `<span class="e">${esc(l)}</span>` : / WARNING /.test(l) ? `<span class="w">${esc(l)}</span>` : esc(l)).join("\n");
export async function stop(now) {
  if (now && !confirm("Stop the run and its workers at once?")) return;
  try { await post("/api/stop", {now}); toast(now ? "Stopped" : "Stopping after the running songs"); } catch (e) { toast(e.message); }
}
