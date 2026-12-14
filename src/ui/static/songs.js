// Songs: every song of the pool with its label (evaluation/labels.py: assigned by the seeded split, then kept;
// new songs get labels), the pool folder, burned songs; tick train songs to measure exactly those.
import {$, $$, esc, get, post, toast} from "./api.js";
import {measure, renderCTA} from "./measure.js";
import {registerPlace, showPlace} from "./nav.js";
import {openSheet} from "./sheet.js";
import {openSongRuns} from "./songlines.js";
import {S, ui} from "./state.js";

const SETS = ["train", "holdout", "test", "hard", "exclude"];
const SET_NAME = {train: "train", holdout: "holdout", test: "test", hard: "hard", exclude: "excluded"};
const view = {set: "train", q: "", edition: "", language: "", ticked: new Set()};
let data = null;

// the picks and the Measure size survive a reload (a convenience of this browser; the run itself is in the store)
try { ui.pick = new Set(JSON.parse(localStorage.getItem("us-pick") || "[]")); } catch { ui.pick = new Set(); }
try { const s = localStorage.getItem("us-size"); ui.size = s !== null ? s : ui.pick.size ? "pick" : ui.size; } catch { /* default */ }
if (ui.size === "pick" && !ui.pick.size) ui.size = "3";
export function savePick() { try { localStorage.setItem("us-pick", JSON.stringify([...ui.pick])); } catch { /* a convenience only */ } }
export function setSize(v) { ui.size = String(v); try { localStorage.setItem("us-size", ui.size); } catch { /* a convenience only */ } }

export async function openSongs() {
  try { data = await (await get("/api/songs")).json(); } catch (e) { return toast(e.message); }
  if (ui.pick.size) {                                  // picks that are no longer train songs fall away
    const train = new Set(data.songs.filter(r => r.split === "train" && r.present).map(r => r.name));
    ui.pick = new Set([...ui.pick].filter(n => train.has(n))); savePick();
  }
  draw();
}

function rows() {
  const q = view.q.trim().toLowerCase();
  return data.songs.filter(r => (view.set === "gone" ? !r.present : r.present && (view.set === "all" || r.split === view.set))
    && (!q || r.name.toLowerCase().includes(q)) && (!view.edition || r.edition === view.edition) && (!view.language || r.language === view.language));
}

function draw() {
  if (data.error && !data.pool) {
    openSheet("Songs", `<div id="songs-root"><p class="lead">Choose the folder with your songs.</p>
      <p class="hint">Point it at the folder that holds your UltraStar songs (one folder per collection, one per song with its .txt and audio).
      Every song there gets a label (train, holdout, test) by the seeded split; new songs added later get labels, the others keep theirs.</p>
      ${poolForm("")}</div>`, "", true, "songs");
    bindPool(); return;
  }
  const c = data.counts, gone = data.songs.filter(r => !r.present).length;
  const eds = [...new Set(data.songs.map(r => r.edition).filter(Boolean))].sort();
  const langs = [...new Set(data.songs.map(r => r.language).filter(Boolean))].sort();
  const list = rows(), picked = [...ui.pick];
  const chip = (k, label, n) => `<button class="setchip s-${k}" data-set="${k}" aria-pressed="${view.set === k}">${esc(label)} <b>${n}</b></button>`;
  const row = r => {
    const flags = [r.burned ? `<span class="flag burned" title="A decision was made on it: left out of later holdout scores">burned</span>` : "",
      r.by === "hand" ? `<span class="flag" title="Labelled by hand on ${esc(r.since)}">by hand</span>` : "",
      r.voice_in.length ? `<span class="flag warn" title="An artist of this song also has songs in ${esc(r.voice_in.join(", "))}: a voice should sit in one set">voice also in ${esc(r.voice_in.join(", "))}</span>` : ""].join("");
    return `<tr data-name="${esc(r.name)}" class="${ui.pick.has(r.name) ? "picked" : ""}">
      <td><input type="checkbox" data-tick="${esc(r.name)}" ${view.ticked.has(r.name) ? "checked" : ""} aria-label="tick ${esc(r.name)}"></td>
      <td class="nm">${r.split === "train" ? `<a href="#" data-runs="${esc(r.name)}" title="Its stored runs and their lines">${esc(r.name)}</a>` : esc(r.name)}${ui.pick.has(r.name) ? ` <span class="flag pick">measured</span>` : ""}</td>
      <td><select data-label="${esc(r.name)}" class="s-${r.split}">${SETS.map(k => `<option value="${k}"${k === r.split ? " selected" : ""}>${SET_NAME[k]}</option>`).join("")}</select></td>
      <td class="muted">${esc(r.edition)}</td><td class="muted">${esc(r.language)}</td><td>${flags}</td>
      <td class="muted note" title="${esc(r.note)}">${esc(r.note)}</td></tr>`;
  };
  const tickedTrain = [...view.ticked].filter(n => (data.songs.find(r => r.name === n) || {}).split === "train");
  openSheet("Songs", `<div id="songs-root">
    ${poolForm(data.pool)}
    <p class="hint">Labels come from the seeded split (by artist, balanced per collection) and stay with the songs: new songs get labels,
      nothing moves unless you change it here. Measuring uses train songs only; holdout and test are for decisions.
      Labels: <code>${esc(data.labels)}</code></p>
    <div class="setchips">${SETS.map(k => chip(k, SET_NAME[k], c[k] || 0)).join("")}${chip("all", "all", data.songs.filter(r => r.present).length)}
      ${gone ? chip("gone", "not in the pool", gone) : ""}
      <span class="grow"></span>${data.burned ? `<span class="muted">${data.burned} burned</span>
      <button class="quiet" id="unburn" title="The objective changed: no earlier decision holds, every song counts as unseen again">Unburn all</button>` : `<span class="muted">nothing burned</span>`}</div>
    <div class="songbar">
      <input id="song-q" type="search" placeholder="Find a song" value="${esc(view.q)}">
      <select id="song-ed"><option value="">every collection</option>${eds.map(e => `<option${e === view.edition ? " selected" : ""}>${esc(e)}</option>`).join("")}</select>
      <select id="song-lang"><option value="">every language</option>${langs.map(l => `<option${l === view.language ? " selected" : ""}>${esc(l)}</option>`).join("")}</select>
      <span class="muted">${list.length} shown</span><span class="grow"></span>
      <button class="quiet" id="tick-all">Tick the shown</button>
      ${view.ticked.size ? `<button class="quiet" id="tick-none">Untick (${view.ticked.size})</button>
        <label class="move">Move the ticked to <select id="move-to"><option value="">…</option>${SETS.map(k => `<option value="${k}">${SET_NAME[k]}</option>`).join("")}</select></label>` : ""}
    </div>
    <div class="songtable"><table class="songs"><thead><tr><th></th><th>song</th><th>label</th><th>collection</th><th>language</th><th></th><th>note</th></tr></thead>
      <tbody>${list.map(row).join("") || `<tr><td colspan="7" class="hint">No songs here.</td></tr>`}</tbody></table></div>
    </div>`,
    `<span class="muted">${picked.length ? `Measure runs on ${picked.length} picked song${picked.length > 1 ? "s" : ""}` : "Measure picks songs itself"}</span>
     ${tickedTrain.length ? `<button class="go" id="pick-ticked">Measure these ${tickedTrain.length}</button>` : ""}
     ${picked.length ? `<button class="quiet" id="pick-clear">Back to automatic</button>` : ""}`, false, "songs");
  bindPool();
  $$(".setchip").forEach(b => b.onclick = () => { view.set = b.dataset.set; draw(); });
  $("#song-q").oninput = e => { view.q = e.target.value; redrawKeepFocus("#song-q"); };
  $("#song-ed").onchange = e => { view.edition = e.target.value; draw(); };
  $("#song-lang").onchange = e => { view.language = e.target.value; draw(); };
  $$("input[data-tick]").forEach(cb => cb.onchange = () => { cb.checked ? view.ticked.add(cb.dataset.tick) : view.ticked.delete(cb.dataset.tick); draw(); });
  $("#tick-all").onclick = () => { list.forEach(r => view.ticked.add(r.name)); draw(); };
  if ($("#tick-none")) $("#tick-none").onclick = () => { view.ticked.clear(); draw(); };
  if ($("#move-to")) $("#move-to").onchange = e => e.target.value && relabel([...view.ticked], e.target.value, true);
  $$("a[data-runs]").forEach(a => a.onclick = ev => { ev.preventDefault(); openSongRuns(a.dataset.runs); });
  $$("select[data-label]").forEach(sel => sel.onchange = () => relabel([sel.dataset.label], sel.value, false));
  if ($("#unburn")) $("#unburn").onclick = async () => {
    if (!confirm(`Unburn all ${data.burned} songs? Do this when the objective changed: no earlier decision holds then.`)) return;
    try { const r = await post("/api/songs/unburn", {}); toast(`Unburned ${r.unburned} songs`); openSongs(); } catch (e) { toast(e.message); }
  };
  if ($("#pick-ticked")) $("#pick-ticked").onclick = () => {        // what the button says: pick them and measure
    ui.pick = new Set(tickedTrain); savePick(); setSize("pick"); view.ticked.clear(); showPlace("bench"); renderCTA(); measure();
  };
  if ($("#pick-clear")) $("#pick-clear").onclick = () => { ui.pick = new Set(); savePick(); if (ui.size === "pick") setSize(3); renderCTA(); draw(); };
}
function redrawKeepFocus(sel) {
  const el = $(sel), pos = el.selectionStart; draw(); const again = $(sel); again.focus(); again.setSelectionRange(pos, pos);
}

async function relabel(names, label, bulk) {
  const prot = names.filter(n => { const r = data.songs.find(x => x.name === n); return r && r.split !== label && (data.protected.includes(r.split) || data.protected.includes(label)); });
  if (prot.length && !confirm(`${prot.length} song${prot.length > 1 ? "s" : ""} move into or out of a decision set (holdout, test). Scores decided on them change meaning. Move anyway?`)) return draw();
  try {
    await post("/api/songs/label", {names, label});
    toast(`${names.length} song${names.length > 1 ? "s" : ""}: ${SET_NAME[label]}`);
    if (bulk) view.ticked.clear();
    if (label !== "train") { names.forEach(n => ui.pick.delete(n)); savePick(); if (!ui.pick.size && ui.size === "pick") setSize(3); renderCTA(); }
    openSongs();
  } catch (e) { toast(e.message); draw(); }
}

function poolForm(pool) {
  return `<div class="poolrow"><label for="pool-path">Song folder</label>
    <input id="pool-path" type="text" spellcheck="false" value="${esc(pool || "")}" placeholder="/home/you/songs">
    <button class="quiet" id="pool-set">Use this folder</button></div>`;
}
function bindPool() {
  $("#pool-set").onclick = async () => {
    const path = $("#pool-path").value.trim(); if (!path) return;
    try {
      const r = await post("/api/songs/pool", {path}); toast(`Song folder: ${r.pool}; new songs get labels`);
      if (S.plan) S.plan.no_song_folder = false;
      openSongs();
      const {render} = await import("./pipeline.js"); render();          // the bench stops asking for the folder
    }
    catch (e) { toast(e.message); }
  };
}
registerPlace("songs", () => openSongs());
