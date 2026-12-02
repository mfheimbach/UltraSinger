// The workbench's start and its refresh loop.
import {$, get} from "./api.js";
import {renderInspector} from "./configuration.js";
import {loadLayout} from "./overrides.js";
import {drag} from "./pipeline.js";
import {renderStrip} from "./runs.js";
import {openResult} from "./sheet.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- loop
export async function reloadPlan() { S.plan = await (await get("/api/plan")).json(); }
export let wasActive = null;
export async function refresh() {
  try { S.run = await (await get("/api/state")).json(); } catch (e) { $("#strip").innerHTML = `<span class="dot"></span><span>Server not reachable.</span>`; return; }
  renderStrip();
  if (ui.awaitReview) {                              // the review started here is written: show it
    const r = S.run.results.find(x => x.kind === "review" && x.time >= ui.awaitReview - 2);
    if (r) { ui.awaitReview = null; openResult(r.path); if (!ui.sel && ui.selGroup === null) renderInspector(); }
  }
  const active = !!S.run.active;
  if (active !== wasActive && ui.layout && !drag) renderInspector();           // run buttons follow the lock; results appear
  wasActive = active;
}
(async () => {
  await reloadPlan();
  await refresh();
  await loadLayout();
  setInterval(refresh, 2000);
})();
