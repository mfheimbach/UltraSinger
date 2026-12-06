// Measuring a configuration (us exp <experiment> --configs <name> --steps): the one main action of the bench.
// The header carries it (the button, the size, what is measured already); the scoreboard above the pipeline
// shows the target metrics of every checkpoint kind and opens the step-by-step report.
import {$, $$, SHARE, esc, fmtci, fmtd, fmtv, get, noiseNote, pairedDiff, post, toast, tone} from "./api.js";
import {start} from "./configuration.js";
import {reloadPlan} from "./main.js";
import {baseOverrides, sameSet, savedAs} from "./overrides.js";
import {render} from "./pipeline.js";
import {openLines, openStepReport} from "./sheet.js";
import {openSongs, setSize} from "./songs.js";
import {S, ui} from "./state.js";

export const LABEL = {word_acc: "word accuracy", lyrics_acc: "lyrics accuracy", syllable_start_score: "start timing",
                      pitch_acc: "pitch accuracy", pitch_both: "pitch, both ways", note_score: "note score"};
const KIND = {words: "words", lyrics: "lyrics", syllables: "syllables", pitch: "pitch", notes: "notes", "file.txt": "chart"};

// the experiment a measurement runs in: the one holding this configuration, else the first with a reference
export function experimentFor() {
  const saved = savedAs(), exps = Object.entries(S.plan.experiments).filter(([, x]) => x.reference);
  if (saved && S.plan.experiments[saved[0]].reference) return [saved[0], saved[1]];
  const pick = ui.exp && exps.some(([e]) => e === ui.exp) ? ui.exp : (exps.find(([e]) => e === "engines") || exps[0] || [null])[0];
  return [pick, null];
}
export function referenceOverrides() {
  const [e] = experimentFor(), x = S.plan.experiments[e];
  return x && x.overrides[x.reference] ? x.overrides[x.reference] : [];
}
export const isReference = () => sameSet(ui.overrides, referenceOverrides());
export const busy = () => !!S.run.active;

function ago(stamp) {
  const t = Date.parse((stamp || "").replace(" ", "T")); if (!isFinite(t)) return "";
  const m = Math.round((Date.now() - t) / 60000);
  return m < 1 ? "just now" : m < 60 ? `${m} min ago` : m < 48 * 60 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} days ago`;
}

export function renderCTA() {
  const el = $("#cta"); if (!el || !ui.layout) return;
  const st = ui.steps, n = st && st.songs.length;
  const [e] = experimentFor(), x = S.plan.experiments[e] || {};
  const pick = ui.pick ? ui.pick.size : 0;
  if (ui.size === "pick" && !pick) setSize(3);
  const sizes = [...(pick ? [["pick", `${pick} picked song${pick > 1 ? "s" : ""}`]] : []),
                 ...S.plan.songs_choices.map(v => [String(v), `${v} songs`]), ["", `all ${x.songs ? x.songs.n : ""} songs`], ["choose", "choose songs…"]];
  const status = busy() ? `<span class="status run">A run is going: see the bar at the bottom</span>`
    : n ? `<span class="status ok">Measured on ${n} song${n > 1 ? "s" : ""}, ${esc(ago(st.measured))}</span>`
    : `<span class="status todo">Not measured yet</span>`;
  const why = ui.layout.problems.length ? "Fix the steps marked red first" : busy() ? "Wait for the active run" : "";
  el.innerHTML = `${status}
    <span class="measure"><button class="go" id="measure-go" ${why ? `disabled title="${esc(why)}"` : ""}>${n ? "Measure again" : "Measure"}</button><select id="measure-size" aria-label="songs">${
      sizes.map(([v, t]) => `<option value="${esc(v)}"${String(ui.size) === v ? " selected" : ""}>${esc(t)}</option>`).join("")}</select></span>`;
  $("#measure-size").onchange = ev => {
    if (ev.target.value === "choose") { ev.target.value = String(ui.size); return openSongs(); }
    setSize(ev.target.value);
  };
  $("#measure-go").onclick = () => measure();
}

// measure this configuration: saved -> run it (with its reference); changed -> name it, save it, run it
export const sizeLabel = () => ui.size === "pick" && ui.pick && ui.pick.size ? `the ${ui.pick.size} picked songs` : `${ui.size || "all"} songs`;
export function runBody(exp, name) {                   // picked songs (Songs) or a number of them
  const body = {cmd: "exp", name: exp, configs: [name], steps: true};
  if (ui.size === "pick" && ui.pick && ui.pick.size) body.pick = [...ui.pick]; else body.songs = ui.size;
  return body;
}
export async function measure() {
  const [exp, name] = experimentFor();
  if (!exp) return toast("No experiment with a reference in the plan (experiments.yaml)");
  if (name) return start(runBody(exp, name));
  askName(exp);
}
function askName(exp) {
  const pop = $("#measure-pop"), x = S.plan.experiments[exp];
  pop.hidden = false;
  const exps = Object.entries(S.plan.experiments).filter(([, v]) => v.reference);
  pop.innerHTML = `<p><b>Name this configuration</b> to measure it. It is saved in experiments.yaml and measured next to the reference on the same songs.</p>
    <div class="field"><span>Name</span><input id="pop-name" placeholder="e.g. rosvot_late" autocomplete="off"></div>
    <div class="field"><span>Experiment</span><select id="pop-exp">${exps.map(([k, v]) => `<option value="${esc(k)}"${k === exp ? " selected" : ""}>${esc(k)} (reference: ${esc(v.reference)})</option>`).join("")}</select></div>
    <div class="actions"><button class="go" id="pop-go">Save and measure</button><button class="quiet" id="pop-cancel">Cancel</button></div>`;
  const input = $("#pop-name"); input.focus();
  const go = async () => {
    const nm = input.value.trim(), ex = $("#pop-exp").value;
    if (!/^[A-Za-z0-9_.\-]+$/.test(nm)) { input.focus(); return toast("A name of letters, digits, _ - ."); }
    try {
      const t = await (await get("/api/plan/text")).json();
      const added = await post("/api/plan/add", {text: t.text, experiment: ex, name: nm, overrides: ui.overrides});
      await post("/api/plan/save", {text: added.text, version: t.version});
      await reloadPlan(); ui.base = `${ex}/${nm}`; ui.exp = ex;
    } catch (err) { return toast(err.message); }
    pop.hidden = true; render();
    start(runBody(ex, nm));
  };
  $("#pop-go").onclick = go;
  input.onkeydown = ev => { if (ev.key === "Enter") go(); if (ev.key === "Escape") pop.hidden = true; };
  $("#pop-cancel").onclick = () => { pop.hidden = true; };
}

// the scoreboard: per checkpoint kind its last value (the target metrics), against the reference when changed
export function renderScoreboard() {
  const el = $("#scoreboard"); if (!el || !ui.layout) return;
  const st = ui.steps, kinds = [];
  for (const m of ui.layout.checkpoints.markers) if (!kinds.includes(m.artifact)) kinds.push(m.artifact);
  if (S.plan && S.plan.no_song_folder) {
    el.innerHTML = `<div class="empty"><div><b>First: your songs.</b> Choose the folder with your UltraStar songs (a .txt chart and its audio per song);
      every song gets a label (train, holdout, test) and measuring can start.</div><button class="go" id="sb-songs">Choose the song folder</button></div>`;
    $("#sb-songs").onclick = () => openSongs();
    return;
  }
  if (!st || !st.songs.length) {
    const ref = !isReference() && ui.refSteps && ui.refSteps.songs.length ? ui.refSteps : null;
    const rfin = ref ? [...ref.steps].reverse().find(r => r.artifact === "file.txt") : null;
    el.innerHTML = `<div class="empty"><div><b>How good is each step?</b> Measure this configuration and every step shows what it does to the
      result, against the original charts${kinds.length ? `: ${kinds.map(k => esc(KIND[k] || k)).join(", ")}` : ""}.
      ${rfin && rfin.metrics.note_score ? `<br>The reference scores <b>${fmtv("note_score", rfin.metrics.note_score.mean)}</b> (chart note score, ${ref.songs.length} songs): measuring this one compares the two step by step.` : ""}</div>
      <button class="go" id="sb-measure" ${ui.layout.problems.length || busy() ? "disabled" : ""}>Measure on ${esc(sizeLabel())}</button></div>`;
    $("#sb-measure").onclick = () => measure();
    return;
  }
  const ref = !isReference() && ui.refSteps && ui.refSteps.songs.length ? ui.refSteps : null;
  const tile = art => {
    const rows = st.steps.filter(r => r.artifact === art), head = st.headline[art];
    const last = rows[rows.length - 1], v = last && last.metrics[head] ? last.metrics[head].mean : null;
    const series = rows.map(r => r.metrics[head] ? r.metrics[head].mean : null).filter(x => x !== null);
    const lo = Math.min(...series), hi = Math.max(...series), W = 84, H = 22;
    const spark = series.length > 1 ? `<svg class="spark" width="${W}" height="${H}" aria-hidden="true"><polyline points="${series.map((x, i) =>
      `${(i / (series.length - 1) * (W - 4) + 2).toFixed(1)},${(H - 3 - (hi - lo > 1e-9 ? (x - lo) / (hi - lo) : 0.5) * (H - 6)).toFixed(1)}`).join(" ")}"/></svg>` : "";
    const rrow = ref ? [...ref.steps].reverse().find(r => r.artifact === art) : null;
    const pd = rrow && rrow.metrics[head] && last && last.metrics[head] ? pairedDiff(last.metrics[head].songs, rrow.metrics[head].songs) : null;
    const vs = pd ? `<span class="vs ${tone(pd)}" title="Paired over the ${pd.n} songs both measured${esc(noiseNote(pd))}">${fmtci(head, pd)} vs reference (${pd.n})</span>`
      : rrow && v !== null ? `<span class="vs" title="The reference was measured on other songs: measure both on the same songs to compare">no shared songs</span>` : "";
    return `<button class="tile" data-art="${esc(art)}" title="${esc(head)} after ${esc(last ? last.step : "")}; ${rows.length} step${rows.length > 1 ? "s" : ""} write ${esc(art)}. Click: its lines against the chart">
      <span class="k">${esc(KIND[art] || art)}</span><span class="v">${fmtv(head, v)}</span><span class="m">${esc(LABEL[head] || head)}</span>${spark}${vs}<span class="lk">See the lines</span></button>`;
  };
  el.innerHTML = `<div class="tiles">${kinds.filter(k => st.steps.some(r => r.artifact === k)).map(tile).join("")}</div>
    <button class="quiet" id="sb-report" title="Every checkpoint after each step, any of its metrics, per song">Graphs: every step</button>`;
  $$(".tile", el).forEach(t => t.onclick = () => openLines([...st.steps].reverse().find(r => r.artifact === t.dataset.art)));
  $("#sb-report").onclick = openStepReport;
}

export async function loadRefSteps() {              // the reference's measurement, for "vs reference"
  if (isReference()) { ui.refSteps = null; return; }
  try { ui.refSteps = await post("/api/steps", {overrides: referenceOverrides()}); } catch { ui.refSteps = null; }
}
