// A step or a group. A step's tabs: Measured (its checkpoint against the chart, evaluation/steps_report.py), Settings
// (config.yaml's stage table: engine, values, place), Tune (its tuning groups: ranges, stops; evaluation/tuning.py) and
// Notes (what we learned about the module: docs/modules/<stage>.md).
import {$, $$, SHARE, better, esc, fmtci, fmtd, fmtv, noiseNote, post, toast, tone, when} from "./api.js";
import {bindResults, bindSeg, renderInspector, resultRows, running, seg, sizes, start} from "./configuration.js";
import {reloadPlan} from "./main.js";
import {overrideFor, setOverride, setOverrides, slotOf} from "./overrides.js";
import {cancelDrag, drag, fits, renderChain, select} from "./pipeline.js";
import {stop} from "./runs.js";
import {md, openLines} from "./sheet.js";
import {openLab} from "./lab.js";
import {busy, measure, sizeLabel} from "./measure.js";
import {S, ui} from "./state.js";

export function renderGroup(g) {
  const el = $("#inspector"), places = (g.gaps || []).filter(fits).length;
  el.innerHTML = `
    <div class="head"><h2>${esc(g.family)} group</h2><span class="grow"></span><button class="quiet" id="close-step" title="Esc">Close</button></div>
    <p class="hint">Its steps stay together: a step moves within the group, the group moves as a whole.
      ${places ? `The group fits in ${places} other place${places > 1 ? "s" : ""}: the marks on the rail. Click one or drag the group by its name.` : "The group fits nowhere else."}</p>
    <ul class="list">${g.members.map(m => `<li data-step="${esc(m)}"><span></span><span class="what">${esc(m)}</span><span></span></li>`).join("")}</ul>`;
  $("#close-step", el).onclick = () => { ui.selGroup = null; renderChain(); renderInspector(); };
  $$("li[data-step]", el).forEach(li => li.onclick = () => { select({kind: "step", key: li.dataset.step}); renderChain(); renderInspector(); });
}

// tuning: a group's own ranges and stops live in experiments.yaml (tuning: groups:), the configuration's are the default
export const edits = {};                                    // group name -> {spaces, trials, patience} not saved yet
export function tuningOf(g) { return edits[g.name] || {spaces: {...g.spaces}, trials: g.trials, patience: g.patience}; }
export function parseValues(text) { return text.split(",").map(x => x.trim()).filter(Boolean).map(x => { try { return JSON.parse(x); } catch { return x; } }); }
export async function saveGroup(name) {
  const t = edits[name]; if (!t) return true;
  try { await post("/api/tuning/group", {name, ...t}); delete edits[name]; await reloadPlan(); return true; }
  catch (e) { toast(e.message); return false; }
}

function measuredHere(s, c) {                       // the step's checkpoint: before -> after, per song and every metric
  const st = ui.steps; if (!st || !st.songs.length) return "";
  const rows = st.steps.filter(r => r.step === s.id && c.direct.includes(r.artifact));
  if (!rows.length) return `<p class="hint">Not measured for this configuration yet.</p>`;
  return rows.map(r => {
    const before = r.effect ? st.steps.find(x => x.step === r.effect.before_step && x.artifact === r.artifact) : null;
    const main = st.headline[r.artifact], pick = (ui.mmetric || {})[r.artifact];
    const head = pick && r.metrics[pick] ? pick : main, h = r.metrics[head], b = before && before.metrics[head];
    const songs = Object.keys(h ? h.songs : {}).sort();
    const share = SHARE.test(head);                  // per song: from the previous step (ring) to this one (dot), zoomed to the data
    const all = songs.flatMap(sg => [h.songs[sg], b ? b.songs[sg] : null]).filter(v => v !== null && v !== undefined && isFinite(v));
    let lo = Math.min(...all), hi = Math.max(...all), pad = Math.max((hi - lo) * 0.15, share ? 0.01 : 0.5);
    lo -= pad; hi += pad; if (share) { lo = Math.max(0, lo); hi = Math.min(1, hi); }
    const W = 380, NL = 118, R = 14, X = v => NL + (v - lo) / (hi - lo) * (W - NL - R), rowH = 18;
    const ticks = Array.from({length: 4}, (_, i) => lo + i * (hi - lo) / 3);
    const dots = h && all.length ? `<svg class="arrows" width="${W}" height="${songs.length * rowH + 24}" role="img" aria-label="${esc(head)} per song">
        ${ticks.map(v => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="0" y2="${songs.length * rowH + 4}" class="grid"/><text x="${X(v).toFixed(1)}" y="${songs.length * rowH + 18}" text-anchor="middle">${fmtv(head, v)}</text>`).join("")}
        ${songs.map((sg, i) => { const y = i * rowH + 11, a = h.songs[sg], o = b ? b.songs[sg] : null;
          const has = o !== null && o !== undefined && isFinite(o), tone = !has ? "" : a > o + 1e-9 ? "up" : a < o - 1e-9 ? "down" : "";
          return `<g><title>${esc(sg)}: ${has ? fmtv(head, o) + " → " : ""}${fmtv(head, a)}</title>
            <text class="sg" x="0" y="${y + 4}">${esc(sg.length > 18 ? sg.slice(0, 17) + "…" : sg)}</text>
            ${has ? `<line class="arrow ${tone}" x1="${X(o).toFixed(1)}" x2="${X(a).toFixed(1)}" y1="${y}" y2="${y}"/><circle class="was" cx="${X(o).toFixed(1)}" cy="${y}" r="3"/>` : ""}
            <circle class="now ${tone}" cx="${X(a).toFixed(1)}" cy="${y}" r="4.5"/></g>`; }).join("")}</svg>` : "";
    const names = Object.keys(r.metrics).sort((x, y) => (x === head ? -1 : y === head ? 1 : x.localeCompare(y)));
    const mh = r.metrics[main], mb = before && before.metrics[main];
    return `<div class="measured"><div class="actions"><button class="go" data-line="${st.steps.indexOf(r)}">See the lines</button>
        ${["words", "lyrics", "syllables"].includes(r.artifact) ? `<button class="quiet" data-lab="${st.steps.indexOf(r)}" title="Edit how the text is parsed and scored, tried live on this step">Edit the scoring</button>` : ""}
        <span class="hint">line by line against the chart</span></div>
      <div class="mhead"><b>${esc(r.artifact)}</b> vs the chart, ${st.songs.length} song${st.songs.length > 1 ? "s" : ""}:
        ${mb ? `${fmtv(main, mb.mean)} after ${esc(r.effect.before_step)} → ` : ""}<b>${fmtv(main, mh && mh.mean)}</b> ${esc(main)}
        ${r.effect ? `<span class="delta ${tone(r.effect)}" title="${esc(noiseNote(r.effect).trim())}">${fmtci(main, r.effect)}</span>
          <span class="muted">(${r.effect.better} better, ${r.effect.worse} worse)</span>` : `<span class="muted">(the first ${esc(r.artifact)})</span>`}</div>
      <p class="hint mt">Per song: ${b ? "after the step before (ring) → after this one (dot)" : "after this step"}, <b>${esc(head)}</b>. Click a metric below to plot it.</p>
      ${dots}
      <table class="params mt">${names.map(m => { const v = r.metrics[m].mean, o = before && before.metrics[m] ? before.metrics[m].mean : null;
        const d = o === null || v === null ? null : v - o, good = d === null ? "" : better(m, o, v);
        return `<tr class="pick${m === head ? " set" : ""}" data-art="${esc(r.artifact)}" data-metric="${esc(m)}"><td>${esc(m)}</td><td class="num">${o !== null ? fmtv(m, o) : ""}</td><td class="num"><b>${fmtv(m, v)}</b></td>
          <td class="num delta ${good}">${d !== null ? fmtd(m, d) : ""}</td></tr>`; }).join("")}</table></div>`;
  }).join("");
}

function againstChart(s) {                          // the Measured tab: what the step does to the result
  const CK = ui.layout.checkpoints, c = CK.steps[s.id];
  if (!s.enabled) return `<p class="hint">Switched off: switch it on (above) to measure it.</p>`;
  if (!c) return "";
  const mk = a => CK.markers.find(m => m.artifact === a);
  if (c.mode === "alone") {
    const body = measuredHere(s, c);
    return `<p class="hint">Right after it: ${c.direct.map(a => esc(mk(a).compare)).join("; ")}. A step measured here can be tuned on its own.</p>
      ${body || `<div class="empty small"><div>Not measured for this configuration yet.</div>
        <button class="go" id="tab-measure" ${ui.layout.problems.length || busy() ? "disabled" : ""}>Measure on ${esc(sizeLabel())}</button></div>`}`;
  }
  if (c.mode === "together") return `<p class="hint">It writes nothing that can be compared to the chart (${esc(Object.values(s.outputs).join(", "))}).
      Its effect shows first at:</p><ul class="list">${c.via.map(v => `<li data-step="${esc(v.step)}"><span class="tag">${esc(v.artifact)}</span><span class="what">after ${esc(v.step)}</span><span></span></li>`).join("")}</ul>
      <p class="hint">Explore it together with those steps (grid style): their values on the pipeline move when this one changes.</p>`;
  return `<p class="hint">Nothing it writes reaches a comparison with the chart in this pipeline.</p>`;
}

function notesTab(s) {                              // what we learned about the module: docs/modules/<stage>.md
  const text = (S.notes || {})[s.use] || "", others = s.alternatives.filter(a => a !== s.use && (S.notes || {})[a]);
  if (ui.editNotes === s.use) return `<textarea id="notes-text" class="notes-edit" spellcheck="true" placeholder="What we learned about ${esc(s.use)}: results with date and evidence, pitfalls, ideas.">${esc(text)}</textarea>
      <div class="actions"><button class="go" id="notes-save">Save notes</button><button class="quiet" id="notes-cancel">Cancel</button>
      <span class="hint">Markdown, saved to docs/modules/${esc(s.use)}.md (in the repository).</span></div>`;
  return `${text ? `<div class="md notes-md">${md(text)}</div>` : `<p class="hint">No notes on ${esc(s.use)} yet.</p>`}
    <div class="actions"><button class="quiet" id="notes-edit">${text ? "Edit notes" : "Write notes"}</button></div>
    ${others.map(a => `<details class="other-notes"><summary>Notes on ${esc(a)} (another engine for this step)</summary><div class="md notes-md">${md(S.notes[a])}</div></details>`).join("")}`;
}

export function renderStep(s) {
  const el = $("#inspector"), d = ui.layout.defaults[s.id] || {enabled: true, use: s.use};
  const groups = S.plan.groups.filter(g => g.params.some(p => p.startsWith(s.id + ".")) || g.with.some(w => w.startsWith(s.id + ".")));
  const tuned = S.run.results.filter(r => r.kind === "tuning" && (r.groups || []).some(n => groups.some(g => g.name === n))).slice(0, 6);
  const others = (s.gaps || []).filter(fits).length, added = overrideFor(s.id, "insert");
  const kv = o => Object.entries(o).map(([k, v]) => `<code>${esc(v)}</code>${k !== v ? ` <span class="muted">${esc(k)}</span>` : ""}`).join("<br>") || "–";
  const fmt = v => typeof v === "string" ? v : typeof v === "number" && !Number.isInteger(v) ? String(+v.toFixed(4)) : JSON.stringify(v);
  const space = sp => !sp ? "no range" : Array.isArray(sp) ? sp.map(fmt).join(" | ") : `${fmt(sp.low)} … ${fmt(sp.high)}${sp.log ? " (log)" : ""}`;
  const T = S.plan.tuning;
  const hasNotes = !!(S.notes || {})[s.use];
  const tabs = [["measured", "Measured"], ["settings", "Settings"], ["tune", `Tune${groups.length ? ` (${groups.length})` : ""}`], ["notes", `Notes${hasNotes ? " •" : ""}`]];
  const tab = tabs.some(([k]) => k === ui.tab) ? ui.tab : "measured";
  const rangeCell = (g, k) => {
    const t = tuningOf(g), own = t.spaces[k], sp = own || g.config_spaces[k];
    if (!sp) return `<span class="muted">no range in config.yaml</span>`;
    const input = Array.isArray(sp)
      ? `<input class="vals" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.map(fmt).join(", "))}">`
      : `<input class="lo" type="number" step="any" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.low)}"><span class="muted">…</span><input class="hi" type="number" step="any" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.high)}">${sp.log ? `<span class="muted">log</span>` : ""}`;
    return `<span class="range">${input}${own ? `<button class="x" data-g="${esc(g.name)}" data-unset="${esc(k)}" title="Back to config.yaml's range: ${esc(space(g.config_spaces[k]))}">×</button>` : ""}</span>`;
  };
  const settings = `
    <p class="hint">${!s.enabled ? "Switched off." : others ? `Fits in ${others} other place${others > 1 ? "s" : ""}. Drag the step there, or
      <button class="link" id="show-places">${ui.showPlaces ? "hide the places" : "show the places"}</button> and click one.` : "Fits nowhere else."}
      ${s.group !== null && s.group !== undefined ? ` It stays with the ${esc(ui.layout.groups[s.group].family)} group.` : ""}
      ${s.use !== d.use ? " A swapped engine takes its values from config.yaml." : ""}</p>
    <dl class="io"><dt>reads</dt><dd>${kv(s.inputs)}</dd><dt>writes</dt><dd>${kv(s.outputs)}</dd></dl>
    <h3>Values</h3>
    ${s.params.length ? `<table class="params">${s.params.map(p => {
      const set = overrideFor(s.id, p.name);
      return `<tr class="${set ? "set" : ""}"><td title="${esc(p.doc || "")}">${esc(p.name)}${p.doc ? `<span class="sp">${esc(p.doc)}</span>` : ""}</td>
        <td class="v"><input data-p="${esc(p.name)}" value="${esc(fmt(p.value))}"></td>
        <td class="x">${set ? `<button data-reset="${esc(p.name)}" title="Back to config.yaml">×</button>` : ""}</td></tr>`;
    }).join("")}</table><p class="hint">A changed value is an override of this configuration (Measure to see its effect).</p>` : `<p class="hint">No values.</p>`}
    <p class="where muted"><code>${esc(s.file || s.use)}</code> · ${esc(s.resources.device || "cpu")}${s.resources.cache ? ", cached" : ""}</p>`;
  const tune = groups.length ? `${groups.map(g => { const t = tuningOf(g); return `
      <div class="tgroup${edits[g.name] ? " dirty" : ""}">
        <label class="tname"><input type="checkbox" value="${esc(g.name)}" ${ui.groups.has(g.name) ? "checked" : ""}> <b>${esc(g.name)}</b>
          ${g.with.length ? `<span class="muted">with ${esc(g.with.join(" "))}</span>` : ""}</label>
        <table class="params">${g.params.map(k => `<tr><td>${esc(k.startsWith(s.id + ".") ? k.slice(s.id.length + 1) : k)}</td><td class="r">${rangeCell(g, k)}</td></tr>`).join("")}</table>
        <div class="stops">
          <label>at most <input type="number" min="1" data-g="${esc(g.name)}" data-stop="trials" value="${esc(t.trials ?? "")}" placeholder="${esc(T.trials)}"> trials</label>
          <label>stop after <input type="number" min="1" data-g="${esc(g.name)}" data-stop="patience" value="${esc(t.patience ?? "")}"
            placeholder="${esc(T.patience)}+"> without a gain</label>
        </div>
        ${edits[g.name] ? `<div class="actions"><button class="quiet" data-save="${esc(g.name)}">Save to the plan</button><button class="quiet" data-drop="${esc(g.name)}">Undo</button></div>` : ""}
      </div>`; }).join("")}
      <div class="field"><span>Songs</span>${seg("tsize", sizes(S.plan.tuning_songs), ui.tuneSize)}</div>
      <div class="actions"><button class="go" id="tune" ${running() ? "disabled" : ""}>Tune the ticked groups</button></div>
      <p class="hint">${running() ? "Another run is active. " : ""}Tunes config.yaml's values (not this configuration's overrides); ranges and stops are kept per group
        in experiments.yaml (empty: ${esc(T.trials)} trials, stop after ${esc(T.patience)} without a gain). Adopting a result stays a separate step.</p>
      ${tuned.length ? `<h3>Tuning results</h3><div id="step-results">${resultRows(tuned)}</div>` : ""}`
    : `<p class="hint">No tuning group covers this step yet (experiments.yaml, tuning: groups; Plan in the header).</p>`;
  el.innerHTML = `
    <div class="head"><span class="dotd d-${s.domain}"><i></i></span><h2>${s.title ? `${esc(s.title)} <span class="sid">${esc(s.id)}</span>` : esc(s.id)}</h2><span class="grow"></span><button class="quiet" id="close-step" title="Esc">Close</button></div>
    <div class="actions top-actions">
      ${added ? `<button class="quiet danger" id="remove">Remove module</button>` : `<label class="switch"><input type="checkbox" id="on" ${s.enabled ? "checked" : ""}> runs</label>`}
      ${s.alternatives.length > 1 ? `<label class="eng">engine <select id="use">${s.alternatives.map(a => `<option${a === s.use ? " selected" : ""}>${esc(a)}</option>`).join("")}</select></label>` : `<span class="muted">${esc(s.use)}</span>`}
    </div>
    ${[...s.problems.map(p => `<div class="alert bad">${esc(p)}</div>`), ...s.notes.map(p => `<div class="alert warn">${esc(p)}</div>`)].join("")}
    <div class="tabs" role="tablist">${tabs.map(([k, t]) => `<button role="tab" data-tab="${k}" aria-selected="${k === tab}">${t}</button>`).join("")}</div>
    <div class="tabbody">${tab === "measured" ? againstChart(s) : tab === "settings" ? settings : tab === "tune" ? tune : notesTab(s)}</div>`;
  $$(".tabs button", el).forEach(b => b.onclick = () => { ui.tab = b.dataset.tab; renderStep(s); });
  $("#close-step", el).onclick = () => { ui.sel = null; ui.showPlaces = false; renderChain(); renderInspector(); };
  if ($("#on", el)) $("#on", el).onchange = e => setOverride(s.id, "enabled", e.target.checked === d.enabled ? null : `${s.id}.enabled=${e.target.checked}`);
  if ($("#remove", el)) $("#remove", el).onclick = () => setOverrides(ui.overrides.filter(o => slotOf(o)[0] === s.id).map(o => [s.id, slotOf(o)[1], null]));
  if ($("#use", el)) $("#use", el).onchange = e => setOverride(s.id, "use", e.target.value === d.use ? null : `${s.id}.use=${e.target.value}`);
  if ($("#tab-measure", el)) $("#tab-measure", el).onclick = () => measure();
  $$("button[data-line]", el).forEach(b => b.onclick = () => openLines(ui.steps.steps[+b.dataset.line]));
  $$("button[data-lab]", el).forEach(b => b.onclick = () => openLab(ui.steps.steps[+b.dataset.lab]));
  $$("tr[data-metric]", el).forEach(tr => tr.onclick = () => { ui.mmetric = {...(ui.mmetric || {}), [tr.dataset.art]: tr.dataset.metric}; renderStep(s); });
  if ($("#show-places", el)) $("#show-places", el).onclick = () => { ui.showPlaces = !ui.showPlaces; renderChain(); renderStep(s); };
  $$("li[data-step]", el).forEach(li => li.onclick = () => { select({kind: "step", key: li.dataset.step}); renderChain(); renderInspector(); });
  $$("input[data-p]", el).forEach(inp => {
    const commit = () => { const p = s.params.find(x => x.name === inp.dataset.p); if (inp.value === fmt(p.value)) return;
      setOverride(s.id, p.name, `${s.id}.${p.name}=${inp.value}`); };
    inp.onkeydown = e => { if (e.key === "Enter") commit(); if (e.key === "Escape") { inp.value = fmt(s.params.find(x => x.name === inp.dataset.p).value); inp.blur(); } };
    inp.onblur = commit;
  });
  $$("button[data-reset]", el).forEach(b => b.onclick = () => setOverride(s.id, b.dataset.reset, null));
  const edit = (name, f) => { const g = S.plan.groups.find(x => x.name === name); edits[name] = tuningOf(g); f(edits[name], g); renderStep(s); };
  $$(".range input", el).forEach(inp => inp.onchange = () => edit(inp.dataset.g, (t, g) => {
    const k = inp.dataset.k, cur = t.spaces[k] || g.config_spaces[k];
    if (inp.classList.contains("vals")) t.spaces[k] = parseValues(inp.value);
    else t.spaces[k] = {...cur, [inp.classList.contains("lo") ? "low" : "high"]: inp.value === "" ? cur[inp.classList.contains("lo") ? "low" : "high"] : +inp.value};
  }));
  $$("button[data-unset]", el).forEach(b => b.onclick = () => edit(b.dataset.g, t => { delete t.spaces[b.dataset.unset]; }));
  $$("input[data-stop]", el).forEach(inp => inp.onchange = () => edit(inp.dataset.g, t => { t[inp.dataset.stop] = inp.value === "" ? null : +inp.value; }));
  $$("button[data-save]", el).forEach(b => b.onclick = async () => { if (await saveGroup(b.dataset.save)) { toast(`Saved ${b.dataset.save}`); renderStep(s); } });
  $$("button[data-drop]", el).forEach(b => b.onclick = () => { delete edits[b.dataset.drop]; renderStep(s); });
  $$(".tname input", el).forEach(c => c.onchange = () => { c.checked ? ui.groups.add(c.value) : ui.groups.delete(c.value); });
  if ($("[data-seg=tsize]", el)) bindSeg($("[data-seg=tsize]", el), v => { ui.tuneSize = v; renderStep(s); });
  if ($("#tune", el)) $("#tune", el).onclick = async () => {
    const picked = groups.filter(g => ui.groups.has(g.name)).map(g => g.name);
    if (!picked.length) return toast("Tick one or more groups");
    for (const n of picked) if (!(await saveGroup(n))) return;
    start({cmd: "tune", groups: picked, songs: ui.tuneSize});
  };
  if ($("#step-results", el)) bindResults($("#step-results", el));
  if ($("#notes-edit", el)) $("#notes-edit", el).onclick = () => { ui.editNotes = s.use; renderStep(s); $("#notes-text").focus(); };
  if ($("#notes-cancel", el)) $("#notes-cancel", el).onclick = () => { ui.editNotes = null; renderStep(s); };
  if ($("#notes-save", el)) {
    const save = async () => {
      try { const r = await post("/api/notes", {stage: s.use, text: $("#notes-text").value});
            S.notes = {...S.notes, [s.use]: r.text}; if (!r.text) delete S.notes[s.use];
            ui.editNotes = null; toast(`Notes on ${s.use} saved`); renderChain(); renderStep(s); }
      catch (e) { toast(e.message); }
    };
    $("#notes-save", el).onclick = save;
    $("#notes-text", el).onkeydown = e => { if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); save(); } };
  }
}
document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  if (drag) return cancelDrag();
  if (!$("#sheet").hidden) return;                   // Esc belongs to the bench (places are left by the sidebar)
  if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
  if (ui.sel || ui.selGroup !== null || ui.placing) { select({}); ui.showPlaces = false; renderChain(); renderInspector(); }
});
