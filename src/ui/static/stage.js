// A step or a group (pipeline/config.py: config.yaml's stage table): on/off, engine, values; its tuning groups with
// their ranges and stops (evaluation/tuning.py, experiments.yaml tuning: groups).
import {$, $$, LOWER_BETTER, SHARE, esc, fmtd, fmtv, post, toast, when} from "./api.js";
import {bindResults, bindSeg, renderInspector, resultRows, running, seg, sizes, start} from "./configuration.js";
import {reloadPlan} from "./main.js";
import {overrideFor, setOverride, setOverrides, slotOf} from "./overrides.js";
import {cancelDrag, drag, fits, renderChain, select} from "./pipeline.js";
import {stop} from "./runs.js";
import {closeSheet} from "./sheet.js";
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
    const head = st.headline[r.artifact], h = r.metrics[head], b = before && before.metrics[head];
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
    return `<div class="measured"><div class="mhead"><b>${esc(r.artifact)}</b> vs the chart, ${st.songs.length} song${st.songs.length > 1 ? "s" : ""}:
        ${b ? `${fmtv(head, b.mean)} after ${esc(r.effect.before_step)} → ` : ""}<b>${fmtv(head, h && h.mean)}</b> ${esc(head)}
        ${r.effect ? `<span class="delta ${r.effect.mean > 5e-4 ? "up" : r.effect.mean < -5e-4 ? "down" : ""}">${fmtd(head, r.effect.mean)}</span>
          <span class="muted">(${r.effect.better} better, ${r.effect.worse} worse)</span>` : `<span class="muted">(the first ${esc(r.artifact)})</span>`}</div>
      ${dots}
      <table class="params mt">${names.map(m => { const v = r.metrics[m].mean, o = before && before.metrics[m] ? before.metrics[m].mean : null;
        const d = o === null || v === null ? null : v - o, good = d === null || Math.abs(d) < 1e-9 ? "" : (d > 0) !== LOWER_BETTER.test(m) ? "up" : "down";
        return `<tr${m === head ? ' class="set"' : ""}><td>${esc(m)}</td><td class="num">${o !== null ? fmtv(m, o) : ""}</td><td class="num"><b>${fmtv(m, v)}</b></td>
          <td class="num delta ${good}">${d !== null ? fmtd(m, d) : ""}</td></tr>`; }).join("")}</table></div>`;
  }).join("");
}

function optimisation(s) {                          // how to tune it: alone against a checkpoint, or jointly
  const CK = ui.layout.checkpoints, c = CK.steps[s.id]; if (!c || !s.enabled) return "";
  const mk = a => CK.markers.find(m => m.artifact === a);
  if (c.mode === "alone") {
    const m = c.direct.map(mk);
    return `<h3>Against the chart, right after it</h3><p class="hint">${m.map(x => esc(x.compare)).join("; ")}.
      Tune it on its own, one value group at a time.</p>${measuredHere(s, c)}`;
  }
  if (c.mode === "together") return `<h3>Optimisation: together (grid)</h3><p class="hint">It writes nothing comparable to the chart
      (${esc(Object.values(s.outputs).join(", "))}). Its effect shows first at ${c.via.map(v => `<b>${esc(v.artifact)}</b> after ${esc(v.step)}`).join(", ")}:
      explore it together with those steps (the steps with a dashed outline).</p>`;
  return `<h3>Optimisation</h3><p class="hint">Nothing it writes reaches a comparison with the chart in this pipeline.</p>`;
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
  const rangeCell = (g, k) => {
    const t = tuningOf(g), own = t.spaces[k], sp = own || g.config_spaces[k];
    if (!sp) return `<span class="muted">no range in config.yaml</span>`;
    const input = Array.isArray(sp)
      ? `<input class="vals" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.map(fmt).join(", "))}">`
      : `<input class="lo" type="number" step="any" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.low)}"><span class="muted">…</span><input class="hi" type="number" step="any" data-g="${esc(g.name)}" data-k="${esc(k)}" value="${esc(sp.high)}">${sp.log ? `<span class="muted">log</span>` : ""}`;
    return `<span class="range">${input}${own ? `<button class="x" data-g="${esc(g.name)}" data-unset="${esc(k)}" title="Back to config.yaml's range: ${esc(space(g.config_spaces[k]))}">×</button>` : ""}</span>`;
  };
  el.innerHTML = `
    <div class="head"><h2>${esc(s.id)}</h2><span class="grow"></span><button class="quiet" id="close-step" title="Esc">Close</button></div>
    <p class="where"><span class="d-${s.domain}"><i></i>${esc(s.domain)}</span> <code>${esc(s.file || s.use)}</code>
      <span class="muted">${esc(s.resources.device || "cpu")}${s.resources.cache ? ", cached" : ""}${s.resources.cache_code === "stage" ? " (by its own code)" : ""}</span></p>
    <div class="actions">
      ${added ? `<button class="quiet danger" id="remove">Remove module</button>` : `<label class="switch"><input type="checkbox" id="on" ${s.enabled ? "checked" : ""}> runs</label>`}
      ${s.alternatives.length > 1 ? `<select id="use" title="engine">${s.alternatives.map(a => `<option${a === s.use ? " selected" : ""}>${esc(a)}</option>`).join("")}</select>` : ""}
    </div>
    <p class="hint">${!s.enabled ? "Switched off." : others ? `Fits in ${others} other place${others > 1 ? "s" : ""}: the tinted steps and the marks on the rail. Click a mark or drag the step.` : "Fits nowhere else."}
      ${s.group !== null && s.group !== undefined ? ` It stays with the ${esc(ui.layout.groups[s.group].family)} group.` : ""}
      ${s.use !== d.use ? " A swapped engine takes its values from config.yaml." : ""}</p>
    ${[...s.problems.map(p => `<div class="alert bad">${esc(p)}</div>`), ...s.notes.map(p => `<div class="alert warn">${esc(p)}</div>`)].join("")}
    <dl class="io"><dt>reads</dt><dd>${kv(s.inputs)}</dd><dt>writes</dt><dd>${kv(s.outputs)}</dd></dl>
    ${optimisation(s)}

    <h3>Values</h3>
    ${s.params.length ? `<table class="params">${s.params.map(p => {
      const set = overrideFor(s.id, p.name);
      return `<tr class="${set ? "set" : ""}"><td title="${esc(p.doc || "")}">${esc(p.name)}</td>
        <td class="v"><input data-p="${esc(p.name)}" value="${esc(fmt(p.value))}"></td>
        <td class="x">${set ? `<button data-reset="${esc(p.name)}" title="Back to config.yaml">×</button>` : ""}</td></tr>`;
    }).join("")}</table>` : `<p class="hint">No values.</p>`}

    <h3>Tune</h3>
    ${groups.length ? `${groups.map(g => { const t = tuningOf(g); return `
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
      <p class="hint">Ranges and stops are kept per group in experiments.yaml; empty stops use the plan's
        (${esc(T.trials)} trials; stop after ${esc(T.patience)} without a gain of ${esc(T.min_gain)}, or ${esc(T.patience_per_dim)} per searched value). Grid search when every value is a list and fits the trials.</p>
      <div class="field"><span>Songs</span>${seg("tsize", sizes(S.plan.tuning_songs), ui.size)}</div>
      <div class="actions"><button class="go" id="tune" ${running() ? "disabled" : ""}>Tune</button>
        <span class="hint">${running() ? "Another run is active." : "Tunes config.yaml's values (not these overrides); unsaved ranges are saved first; adopting stays a separate step."}</span></div>`
    : `<p class="hint">No tuning group covers this step (experiments.yaml, tuning: groups).</p>`}
    ${tuned.length ? `<h3>Tuning results</h3><div id="step-results">${resultRows(tuned)}</div>` : ""}`;
  $("#close-step", el).onclick = () => { ui.sel = null; renderChain(); renderInspector(); };
  if ($("#on", el)) $("#on", el).onchange = e => setOverride(s.id, "enabled", e.target.checked === d.enabled ? null : `${s.id}.enabled=${e.target.checked}`);
  if ($("#remove", el)) $("#remove", el).onclick = () => setOverrides(ui.overrides.filter(o => slotOf(o)[0] === s.id).map(o => [s.id, slotOf(o)[1], null]));
  if ($("#use", el)) $("#use", el).onchange = e => setOverride(s.id, "use", e.target.value === d.use ? null : `${s.id}.use=${e.target.value}`);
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
  if ($("[data-seg=tsize]", el)) bindSeg($("[data-seg=tsize]", el), v => { ui.size = v; renderStep(s); });
  if ($("#tune", el)) $("#tune", el).onclick = async () => {
    const picked = groups.filter(g => ui.groups.has(g.name)).map(g => g.name);
    if (!picked.length) return toast("Tick one or more groups");
    for (const n of picked) if (!(await saveGroup(n))) return;
    start({cmd: "tune", groups: picked, songs: ui.size});
  };
  if ($("#step-results", el)) bindResults($("#step-results", el));
}
document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  if (drag) return cancelDrag();
  if (!$("#sheet").hidden) return closeSheet();
  if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
  if (ui.sel || ui.selGroup !== null || ui.placing) { select({}); renderChain(); renderInspector(); }
});
