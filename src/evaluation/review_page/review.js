// Chart review page (inlined by evaluation/review.py). Each song is one timeline: time runs left to right,
// pitch bottom to top. Over a timeline the wheel zooms (around the cursor), dragging moves in time, a
// double click zooms in; sideways scrolling moves too. The map above shows every line's loss and the part
// in view (click or drag it to move there).
"use strict";
const root = document.querySelector('.viz-root'), info = document.getElementById('info');
const explain = JSON.parse(document.getElementById('explain').textContent);
const TERMS = ["start", "end", "pitch", "text", "missing", "extra"];
const TERM_OF = {overview: TERMS, start: ["start"], end: ["end"], pitch: ["pitch"], text: ["text"], missing: ["missing", "extra"]};
const ROW = 10, BAND = 40, AXIS = 20, PAD = 12, MIN = 8, MAX = 640;
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f1 = v => v.toFixed(1);
const songs = [...document.querySelectorAll('section.song')].map(el => ({
  el, d: JSON.parse(el.querySelector('script.song-data').textContent),
  tl: el.querySelector('.tl'), gutter: el.querySelector('.gutter'), mini: el.querySelector('.mini'), worst: el.querySelector('.worst')}));
let pxs = 70;                                       // pixels per second (the zoom)

const metric = () => root.dataset.metric;
const lineLoss = (ln, m) => TERM_OF[m].reduce((a, t) => a + (ln.loss[t] || 0), 0);

function noteSvg(n, X, Y, text) {
  const x0 = X(n.c[0]), x1 = Math.max(x0 + 2, X(n.c[1])), yc = Y(n.c[2]);
  const syl = text ? `<text class="m m-text syl${pxs >= 110 ? " zt" : ""}" x="${f1(x0)}" y="${f1(yc - 3)}">${esc(n.c[3])}</text>` : "";
  if (!n.o) return `<g class="n" data-tip="${esc(n.tip)}"><rect class="chart missing" x="${f1(x0)}" y="${f1(yc + 0.5)}" width="${f1(x1 - x0)}" height="${ROW - 1}" rx="2"/></g>${syl}`;
  const ox0 = X(n.o[0]), ox1 = Math.max(ox0 + 2, X(n.o[1])), yo = Y(n.o[2]);
  const ymr = yc + ROW / 2, ymo = yo + ROW / 2, inner = ROW * 0.56;
  const style = `--cs:${n.cost.start};--ce:${n.cost.end};--cp:${n.cost.pitch};--ct:${n.cost.text}`;
  return `<g class="n pair" style="${style}" data-tip="${esc(n.tip)}">`
    + `<rect class="chart" x="${f1(x0)}" y="${f1(yc + 0.5)}" width="${f1(x1 - x0)}" height="${ROW - 1}" rx="2"/>`
    + `<line class="link" x1="${f1(x0)}" y1="${f1(ymr)}" x2="${f1(ox0)}" y2="${f1(ymo)}"/>`
    + `<rect class="ours ${n.dom ? "dom dom-" + n.dom : "close"}" x="${f1(ox0)}" y="${f1(ymo - inner / 2)}" width="${f1(ox1 - ox0)}" height="${f1(inner)}" rx="1.5"/>`
    + `<rect class="hl" x="${f1(ox0)}" y="${f1(yo + 0.5)}" width="${f1(ox1 - ox0)}" height="${ROW - 1}" rx="2"/>`
    + `<line class="m m-start" x1="${f1(x0)}" y1="${f1(ymo)}" x2="${f1(ox0)}" y2="${f1(ymo)}"/>`
    + `<line class="m m-end" x1="${f1(x1)}" y1="${f1(ymo)}" x2="${f1(ox1)}" y2="${f1(ymo)}"/>`
    + `<line class="m m-pitch" x1="${f1((ox0 + ox1) / 2)}" y1="${f1(ymr)}" x2="${f1((ox0 + ox1) / 2)}" y2="${f1(ymo)}"/></g>`
    + syl + (text ? `<text class="m m-text" x="${f1(ox0)}" y="${f1(yo + ROW + 10)}">${esc(n.o[3])}</text>` : "");
}

function drawTimeline(s) {
  s.top = s.top || Object.fromEntries(Object.keys(TERM_OF).map(m => [m, Math.max(...s.d.lines.map(ln => lineLoss(ln, m)), 1e-9)]));
  const d = s.d, X = t => PAD + t * pxs, Y = p => BAND + (d.hi - p) * ROW;
  const W = Math.ceil(PAD * 2 + d.dur * pxs), H = BAND + (d.hi - d.lo + 1) * ROW + AXIS + 12, m = metric(), text = pxs >= 60;
  const out = [];
  d.lines.forEach((ln, k) => {                      // line bands: number, loss, words when they fit
    const x0 = X(ln.t0) - 3, x1 = X(ln.t1) + 3;
    out.push(`<rect class="lineband${k % 2 ? " odd" : ""}" data-k="${k}" x="${f1(x0)}" y="0" width="${f1(x1 - x0)}" height="${H - AXIS}"><title>line ${k + 1}: ${
      TERMS.filter(t => ln.loss[t] > 0).map(t => `${t} ${ln.loss[t].toFixed(2)}`).join(", ") || "no loss"} points</title></rect>`);
    out.push(`<line class="lsep" x1="${f1(x0)}" x2="${f1(x0)}" y1="0" y2="${H - AXIS}"/>`);
    const lab = `${k + 1}`, loss = lineLoss(ln, m), room = x1 - x0 - 8;
    out.push(`<text class="lnum" x="${f1(x0 + 4)}" y="13">${lab}<tspan dx="5" class="lpts">−${loss.toFixed(1)}</tspan></text>`);
    let bx = x0 + 4;                                 // the line's loss by term: a bar on the song's scale
    const full = Math.max(8, Math.min(90, room));
    for (const t of TERM_OF[m]) { const v = ln.loss[t] || 0; if (v <= 0) continue;
      const w = Math.max(1.5, v / s.top[m] * full); out.push(`<rect x="${f1(bx)}" y="17" width="${f1(w)}" height="5" rx="1" style="fill:var(--t-${t})"/>`); bx += w + 1; }
    if (room > 60) { const chars = Math.floor(room / 6.2), w = ln.words.length > chars ? ln.words.slice(0, chars - 1) + "…" : ln.words;
      out.push(`<text class="lwords" x="${f1(x0 + 4)}" y="34">${esc(w)}</text>`); }
  });
  for (let q = d.lo; q <= d.hi; q++) if ((q + 60) % 12 === 0) out.push(`<line class="gridl" x1="0" x2="${W}" y1="${f1(Y(q) + ROW)}" y2="${f1(Y(q) + ROW)}"/>`);
  for (const n of d.notes) out.push(noteSvg(n, X, Y, text));
  for (const e of d.extras) {
    const x0 = X(e.o[0]), y = Y(e.o[2]);
    out.push(`<g class="n" data-tip="${esc(e.tip)}"><rect class="ours extra" x="${f1(x0)}" y="${f1(y + ROW * 0.22)}" width="${f1(Math.max(2, X(e.o[1]) - x0))}" height="${f1(ROW * 0.56)}" rx="1.5"/></g>`
      + (text ? `<text class="m m-text" x="${f1(x0)}" y="${f1(y + ROW + 10)}">${esc(e.o[3])}</text>` : ""));
  }
  const step = [0.5, 1, 2, 5, 10, 20, 30, 60].find(v => v * pxs >= 70) || 60;   // time axis
  for (let t = 0; t <= d.dur; t += step) {
    out.push(`<line class="tick" x1="${f1(X(t))}" x2="${f1(X(t))}" y1="${H - AXIS}" y2="${H - AXIS + 5}"/>`
      + `<text x="${f1(X(t) + 2)}" y="${H - 5}">${t >= 60 ? `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, "0")}` : `${+t.toFixed(1)} s`}</text>`);
  }
  s.tl.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="notes of ${esc(d.title)}">${out.join("")}</svg>`;
  s.W = W;
  const g = [];                                     // the pitch names stay put while the timeline scrolls
  for (let q = d.lo; q <= d.hi; q++) if ((q + 60) % 12 === 0) g.push(`<text x="36" y="${f1(Y(q) + ROW - 2)}" text-anchor="end">C${Math.floor((q + 60) / 12) - 1}</text>`);
  s.gutter.innerHTML = `<svg width="40" height="${H}">${g.join("")}</svg>`;
}

function drawMini(s) {                              // every line's loss for the chosen term, and the part in view
  const d = s.d, m = metric(), cols = TERM_OF[m];
  const top = Math.max(...d.lines.map(ln => lineLoss(ln, m)), 1e-9), out = [];
  d.lines.forEach((ln, k) => {
    const x = ln.t0 / d.dur * 1000, w = Math.max(1.5, (ln.t1 - ln.t0) / d.dur * 1000 - 1);
    let y = 44;
    for (const t of cols) {
      const h = (ln.loss[t] || 0) / top * 40; if (h <= 0) continue;
      y -= h; out.push(`<rect x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(h)}" style="fill:var(--t-${t})" data-k="${k}"/>`);
    }
  });
  s.mini.innerHTML = `<svg viewBox="0 0 1000 44" preserveAspectRatio="none">${out.join("")}<rect class="view" x="0" y="0.5" width="10" height="43"/></svg>`;
  updateView(s);
}
function updateView(s) {
  const r = s.mini.querySelector('.view'); if (!r || !s.W) return;
  const toT = px => Math.max(0, (px - PAD) / pxs);
  const a = toT(s.tl.scrollLeft), b = toT(s.tl.scrollLeft + s.tl.clientWidth);
  r.setAttribute('x', f1(a / s.d.dur * 1000)); r.setAttribute('width', f1(Math.max(4, (Math.min(b, s.d.dur) - a) / s.d.dur * 1000)));
}
function drawWorst(s) {
  const m = metric(), ranked = s.d.lines.map((ln, k) => [k, lineLoss(ln, m)]).filter(x => x[1] > 0.005).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const big = k => TERM_OF[m].reduce((a, t) => (s.d.lines[k].loss[t] || 0) > (s.d.lines[k].loss[a] || 0) ? t : a, TERM_OF[m][0]);
  s.worst.innerHTML = ranked.length ? `worst lines: ${ranked.map(([k, v]) => `<button data-k="${k}" title="${esc(s.d.lines[k].words)} (mostly ${big(k)})"><i style="background:var(--t-${big(k)})"></i>line ${k + 1} · −${v.toFixed(1)}</button>`).join("")}`
    : "no loss here";
  s.worst.querySelectorAll('button').forEach(b => b.onclick = () => jump(s, +b.dataset.k));
}
function centreOn(s, t) { s.tl.scrollLeft = PAD + t * pxs - s.tl.clientWidth / 2; }
function jump(s, k) {
  const ln = s.d.lines[k], span = ln.t1 - ln.t0 + 1;
  if (span * pxs > s.tl.clientWidth * 0.9) setZoom(Math.max(MIN, s.tl.clientWidth * 0.8 / span));
  centreOn(s, (ln.t0 + ln.t1) / 2);
  const band = s.tl.querySelector(`.lineband[data-k="${k}"]`);
  if (band) { band.classList.add('flash'); setTimeout(() => band.classList.remove('flash'), 1400); }
  s.el.scrollIntoView({block: 'nearest', behavior: 'smooth'});
}

// zoom: every timeline at once; the anchor song keeps the time under the cursor (others their centre)
const slider = document.getElementById('zoom'), zval = document.getElementById('zval');
const toSlider = v => Math.log(v / MIN) / Math.log(MAX / MIN) * 1000, fromSlider = x => MIN * Math.pow(MAX / MIN, x / 1000);
let pending = null;
function setZoom(v, anchor = null, clientX = null) {
  v = Math.min(MAX, Math.max(MIN, v));
  const keep = songs.map(s => {
    const x = anchor === s && clientX !== null ? clientX - s.tl.getBoundingClientRect().left : s.tl.clientWidth / 2;
    return [x, (s.tl.scrollLeft + x - PAD) / pxs];
  });
  pxs = v; slider.value = toSlider(v); zval.textContent = `${Math.round(v)} px/s`;
  songs.forEach((s, i) => { drawTimeline(s); s.tl.scrollLeft = PAD + keep[i][1] * pxs - keep[i][0]; updateView(s); });
}
function zoomSoon(v, anchor, clientX) {             // one redraw per frame while the slider or the wheel moves
  pending = [v, anchor, clientX];
  requestAnimationFrame(() => { if (pending) { const p = pending; pending = null; setZoom(...p); } });
}
slider.addEventListener('input', () => zoomSoon(fromSlider(+slider.value)));
document.getElementById('zin').onclick = () => setZoom(pxs * 1.5);
document.getElementById('zout').onclick = () => setZoom(pxs / 1.5);
document.getElementById('zfit').onclick = () => setZoom(Math.min(...songs.map(s => (s.tl.clientWidth - 2 * PAD) / s.d.dur)));
songs.forEach(s => {
  s.tl.addEventListener('wheel', e => {             // the wheel zooms; sideways (or Shift + wheel) moves in time
    e.preventDefault();
    const k = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1, dx = e.deltaX * k, dy = e.deltaY * k;
    if (Math.abs(dx) > Math.abs(dy)) { s.tl.scrollLeft += dx; return; }
    if (e.shiftKey) { s.tl.scrollLeft += dy; return; }
    zoomSoon(pxs * Math.exp(-dy * 0.0018), s, e.clientX);
  }, {passive: false});
  s.tl.addEventListener('scroll', () => updateView(s));
  let pan = null;                                   // drag the timeline to move in time (a click on a note still selects it)
  s.tl.addEventListener('pointerdown', e => {
    if (e.button !== 0 || e.target.closest('g.n')) return;
    pan = {x: e.clientX, left: s.tl.scrollLeft, moved: false}; s.tl.setPointerCapture(e.pointerId);
  });
  s.tl.addEventListener('pointermove', e => {
    if (!pan) return;
    if (Math.abs(e.clientX - pan.x) > 3) { pan.moved = true; s.tl.classList.add('panning'); }
    s.tl.scrollLeft = pan.left - (e.clientX - pan.x);
  });
  const endPan = () => { pan = null; s.tl.classList.remove('panning'); };
  s.tl.addEventListener('pointerup', endPan); s.tl.addEventListener('pointercancel', endPan);
  s.tl.addEventListener('dblclick', e => { if (!e.target.closest('g.n')) setZoom(pxs * 2, s, e.clientX); });
  let dragging = false;
  const go = e => { const r = s.mini.getBoundingClientRect(); centreOn(s, (e.clientX - r.left) / r.width * s.d.dur); };
  s.mini.addEventListener('pointerdown', e => { dragging = true; s.mini.setPointerCapture(e.pointerId); go(e); });
  s.mini.addEventListener('pointermove', e => { if (dragging) go(e); });
  s.mini.addEventListener('pointerup', () => { dragging = false; });
});
document.addEventListener('keydown', e => {
  if (/INPUT|TEXTAREA/.test(document.activeElement.tagName)) return;
  if (e.key === '+' || e.key === '=') setZoom(pxs * 1.5);
  if (e.key === '-') setZoom(pxs / 1.5);
});

function setMetric(m) {
  root.dataset.metric = m;
  document.querySelectorAll('.chip[data-m]').forEach(c => c.setAttribute('aria-pressed', c.dataset.m === m));
  document.querySelector('.explain').textContent = explain[m];
  songs.forEach(s => { const left = s.tl.scrollLeft; drawTimeline(s); s.tl.scrollLeft = left; drawMini(s); drawWorst(s); });
}
document.querySelectorAll('.chip[data-m]').forEach(c => c.addEventListener('click', () => setMetric(c.dataset.m)));
document.addEventListener('click', e => {
  const g = e.target.closest('g.n');
  if (!g) return;
  document.querySelectorAll('g.n.sel').forEach(x => x.classList.remove('sel'));
  g.classList.add('sel'); info.textContent = g.dataset.tip;
});

// start: about 12 seconds in view
const width = songs.length ? songs[0].tl.clientWidth : 900;
pxs = Math.min(MAX, Math.max(MIN, width / 12));
slider.value = toSlider(pxs); zval.textContent = `${Math.round(pxs)} px/s`;
songs.forEach(s => drawTimeline(s));
setMetric('overview');
