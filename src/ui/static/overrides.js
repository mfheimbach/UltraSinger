// Overrides: the grammar of pipeline.core.load_preset (step.after=, step.enabled=, step.use=, step.param=, +stage@,
// -step); the configuration on the bench is config.yaml plus this list.
import {post, toast} from "./api.js";
import {render} from "./pipeline.js";
import {loadRefSteps} from "./measure.js";
import {S, ui} from "./state.js";

// ---------------------------------------------------------------- overrides
// Each change fills one slot per step: its position, on/off, engine, one parameter, or its insertion. A new
// change of the same slot replaces the old override; a change back to the configuration's value drops it.
export const slotOf = o => {
  if (o.startsWith("-")) return [o.slice(1), "enabled"];
  if (o.startsWith("+")) { const m = o.match(/^\+([\w.]+)(?:#([\w.]+))?/); return m ? [m[2] || m[1], "insert"] : [null, null]; }
  const m = o.match(/^([\w.]+)\.(\w+)=/);
  return m ? [m[1], m[2] === "before" ? "after" : m[2]] : [null, null];
};
export const overrideFor = (step, slot) => ui.overrides.find(o => { const [s, k] = slotOf(o); return s === step && k === slot; });
export function setOverrides(changes) {                    // [[step, slot, override | null], ...] as one change
  const before = [...ui.overrides];
  for (const [step, slot, value] of changes) {
    ui.overrides = ui.overrides.filter(o => { const [s, k] = slotOf(o); return !(s === step && k === slot); });
    if (value !== null) ui.overrides.push(value);
  }
  loadLayout(before);
}
export const setOverride = (step, slot, value) => setOverrides([[step, slot, value]]);
export function baseOverrides() {
  if (!ui.base) return [];
  const [e, c] = ui.base.split("/"); return [...S.plan.experiments[e].overrides[c]];
}
export async function loadLayout(fallback = null) {
  try { ui.layout = await post("/api/pipeline", {overrides: ui.overrides}); }
  catch (e) { toast(e.message); if (fallback) ui.overrides = fallback; return; }
  if (ui.sel && !ui.layout.steps.some(s => s.id === ui.sel)) ui.sel = null;
  if (ui.selGroup !== null && !ui.layout.groups[ui.selGroup]) ui.selGroup = null;
  ui.placing = null;
  render();
  loadSteps();
}
let again = null;
export async function loadSteps() {                          // this configuration's measured steps (us exp --steps)
  const want = JSON.stringify(ui.overrides);
  clearTimeout(again);
  try {
    const r = await post("/api/steps", {overrides: ui.overrides});
    await loadRefSteps();
    if (JSON.stringify(ui.overrides) !== want) return;
    ui.steps = r; render();
    // the server scores stored steps again in the background after a metric change: ask until done
    if (r.rescoring || (ui.refSteps && ui.refSteps.rescoring)) again = setTimeout(loadSteps, 1500);
  } catch (e) { ui.steps = null; }
}
export const sameSet = (a, b) => a.length === b.length && [...a].sort().join("\n") === [...b].sort().join("\n");
export function savedAs() {                                 // [experiment, configuration] holding exactly these overrides
  for (const [e, x] of Object.entries(S.plan.experiments))
    for (const [c, ov] of Object.entries(x.overrides)) if (sameSet(ov, ui.overrides)) return [e, c];
  return null;
}
