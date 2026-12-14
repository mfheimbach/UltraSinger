// One song's stored runs (evaluation/song_runs.py): from an experiment report or the song list straight to a
// song's lines, without a new run. Every run stores its written chart, so its lines are always there; the
// checkpoints before it (words, syllables, pitch, notes) only for runs measured with --steps.
import {$, $$, esc, fmtd, fmtv, get, toast} from "./api.js";
import {start} from "./configuration.js";
import {openSheet} from "./sheet.js";
import {S} from "./state.js";

const ART = {words: "words", lyrics: "found lyrics", syllables: "syllables", pitch: "pitch curve", notes: "notes", "file.txt": "written chart"};
const linesUrl = (song, key, c) => `/api/song/lines?song=${encodeURIComponent(song)}&key=${key}`
  + (c && c.position !== null ? `&pos=${c.position}&step=${encodeURIComponent(c.step)}` : "");
const gainTone = g => g === null || g === undefined || Math.abs(g) < 5e-4 ? "" : g > 0 ? "up" : "down";

// the songs of an experiment report, worst first by the first configuration's gain; a cell opens that run's lines
export async function reportSongs(path) {
  let r; try { r = await (await get(`/api/report/songs?path=${encodeURIComponent(path)}`)).json(); }
  catch (e) { return `<p class="muted">Songs: ${esc(e.message)}</p>`; }
  if (!r.songs.length) return "";
  const cell = (row, lb) => {
    const c = row.cells[lb]; if (!c) return `<td></td>`;
    const v = lb === r.reference || c.gain === null ? fmtv("objective", c.objective) : fmtd("objective", c.gain);
    return `<td class="num run ${lb === r.reference ? "" : gainTone(c.gain)}" data-song="${esc(row.song)}" data-key="${esc(c.key)}" data-label="${esc(lb)}"
      title="${esc(lb)}: lines of this run${c.measured ? " (every step measured)" : " (the written chart; measure for the steps before it)"}">${v}${c.measured ? " <span class=\"muted\">·</span>" : ""}</td>`;
  };
  return `<section class="report-songs"><h3>Songs</h3>
    <p class="muted">Objective of ${esc(r.reference || "each configuration")}${r.reference ? ", the others as their gain over it" : ""}; worst first.
      Click a value for that song's lines in that run (· = every step measured).</p>
    <table class="songs runs"><tr><th>song</th>${r.labels.map(lb => `<th>${esc(lb)}</th>`).join("")}</tr>
    ${r.songs.map(row => `<tr><td class="nm"><a href="#" data-runs="${esc(row.song)}">${esc(row.song)}</a></td>${r.labels.map(lb => cell(row, lb)).join("")}</tr>`).join("")}</table></section>`;
}
export function bindReportSongs(el, experiment) {
  $$("td.run", el).forEach(td => td.onclick = () => openSongLines(td.dataset.song, td.dataset.key, {label: td.dataset.label, experiment}));
  $$("a[data-runs]", el).forEach(a => a.onclick = ev => { ev.preventDefault(); openSongRuns(a.dataset.runs); });
}

// a run's lines: the written chart, or any measured checkpoint; the song's other runs one pick away
export async function openSongLines(song, key, ctx = {}) {
  let cks = [], runs = [];
  try { cks = await (await get(`/api/song/checkpoints?song=${encodeURIComponent(song)}&key=${key}`)).json(); } catch (e) { return toast(e.message); }
  try { runs = (await (await get(`/api/song/runs?song=${encodeURIComponent(song)}`)).json()).runs; } catch { runs = []; }
  const at = cks.length - 1;                                   // the written chart first
  const measured = cks.length > 1;
  const runName = x => `${x.label || "?"} · ${x.created || ""}${x.objective !== null ? " · " + fmtv("objective", x.objective) : ""}${x.measured ? " · steps" : ""}`;
  const canMeasure = !measured && ctx.experiment && ctx.label && S.plan.experiments[ctx.experiment];
  openSheet(song, `<iframe id="song-frame" title="lines" src="${linesUrl(song, key, cks[at])}"></iframe>`,
    `<label class="pick">Run <select id="song-run">${runs.map(x => `<option value="${esc(x.key)}"${x.key === key ? " selected" : ""}>${esc(runName(x))}</option>`).join("")
      || `<option>${esc(key)}</option>`}</select></label>
     <label class="pick">Checkpoint <select id="song-ck">${cks.map((c, i) => `<option value="${i}"${i === at ? " selected" : ""}>${esc(ART[c.artifact] || c.artifact)} after ${esc(c.step)}</option>`).join("")}</select></label>
     ${canMeasure ? `<button class="quiet" id="song-measure" title="us exp ${esc(ctx.experiment)} --configs ${esc(ctx.label)} --steps --pick (this song): every step's lines, from the stored run where it can">Measure its steps</button>` : ""}
     <a class="quiet" id="song-tab" href="${linesUrl(song, key, cks[at])}" target="_blank" rel="noopener">Open in a tab</a>`, "flush", "results", "song");
  const show = c => { const u = linesUrl(song, key, c); $("#song-frame").contentWindow.location.replace(u); $("#song-tab").href = u; };
  $("#song-ck").onchange = e => show(cks[+e.target.value]);
  $("#song-run").onchange = e => { const x = runs.find(r => r.key === e.target.value); openSongLines(song, e.target.value, x ? {label: x.label} : {}); };
  if ($("#song-measure")) $("#song-measure").onclick = () =>
    start({cmd: "exp", name: ctx.experiment, configs: [ctx.label], steps: true, pick: [song]});
}

// every stored run of one song
export async function openSongRuns(song) {
  let r; try { r = await (await get(`/api/song/runs?song=${encodeURIComponent(song)}`)).json(); } catch (e) { return toast(e.message); }
  const rows = r.runs.map(x => `<tr class="pick" data-key="${esc(x.key)}" data-label="${esc(x.label || "")}"><td>${esc(x.created || "")}</td><td>${esc(x.label || "")}</td>
    <td class="muted cfg" title="${esc(x.config.join(" "))}">${esc(x.config.join(" ") || "config.yaml + working best")}</td>
    <td class="num">${fmtv("objective", x.objective)}</td><td>${x.measured ? "every step" : "chart"}</td></tr>`).join("");
  openSheet(song, r.runs.length ? `<p class="muted">Every stored run of this song (newest first). Click one for its lines.</p>
    <table class="songs runs"><tr><th>when</th><th>configuration</th><th>overrides</th><th>objective</th><th>lines</th></tr>${rows}</table>`
    : `<p class="lead">No stored run of this song yet.</p><p class="hint">Tick it in Songs and press "Measure these".</p>`, "", false, "results", "song");
  $$("tr[data-key]").forEach(tr => tr.onclick = () => openSongLines(song, tr.dataset.key, {label: tr.dataset.label}));
}
