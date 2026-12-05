// The workbench's start and its refresh loop.
import {$, get, toast} from "./api.js";
import {renderInspector} from "./configuration.js";
import {renderCTA, renderScoreboard} from "./measure.js";
import {loadLayout, loadSteps} from "./overrides.js";
import {drag} from "./pipeline.js";
import {renderStrip} from "./runs.js";
import "./nav.js";
import "./songs.js";
import "./lab.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- loop
export async function reloadPlan() { S.plan = await (await get("/api/plan")).json(); }
export let wasActive = null;
export async function refresh() {
  try { S.run = await (await get("/api/state")).json(); } catch (e) { $("#strip").innerHTML = `<span class="dot"></span><span>Server not reachable.</span>`; return; }
  renderStrip();
  const active = !!S.run.active;
  if (active !== wasActive && ui.layout && !drag) {                         // a run started or ended: buttons, values follow
    if (wasActive && !active) {
      await loadSteps();
      toast(ui.steps && ui.steps.songs.length ? "Run finished: the values are on the pipeline; click one (or a tile) for its lines." : "Run finished: see Results.");
    }
    renderCTA(); renderScoreboard(); renderInspector();
  }
  wasActive = active;
}
(async () => {
  await reloadPlan();
  try { S.notes = await (await get("/api/notes")).json(); } catch { S.notes = {}; }
  await refresh();
  await loadLayout();
  setInterval(refresh, 2000);
})();
