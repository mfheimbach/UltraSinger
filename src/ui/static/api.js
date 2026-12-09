// The server: GET /api/*, POST with the workbench header (ui/server.py), and small helpers.

export const $ = (s, el = document) => el.querySelector(s);
export const $$ = (s, el = document) => [...el.querySelectorAll(s)];
export const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const when = t => new Date(t * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});

export async function get(url) { const r = await fetch(url); if (!r.ok) throw new Error((await r.json()).error || r.status); return r; }
export async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json", "X-Ultrasinger": "1"}, body: JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
export function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 4500); }

// a step value for people: shares (0..1) as points out of 100, the rest as they are
export const SHARE = /(_acc|_score|_ratio|_f1|_recall|_iou|^wer$|^cer$|_wer$|note_score.*|_sim|lyrics_found|voicing_false_alarm)$/;
export function fmtv(metric, v) {
  if (v === null || v === undefined || !isFinite(v)) return "–";
  return SHARE.test(metric) ? (v * 100).toFixed(1) : Math.abs(v) >= 100 ? v.toFixed(0) : (+v.toFixed(2)).toString();
}
export function fmtd(metric, d) {
  if (d === null || d === undefined || !isFinite(d)) return "";
  const x = SHARE.test(metric) ? d * 100 : d;
  return (x > 0 ? "+" : x < 0 ? "−" : "±") + Math.abs(x).toFixed(SHARE.test(metric) ? 1 : 2);
}
// a paired change over the songs both sides have: mean, half-width of the 95% t interval, songs
const T975 = [NaN, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.10, 2.09, 2.09,
  2.08, 2.07, 2.07, 2.06, 2.06, 2.06, 2.05, 2.05, 2.05, 2.04];
const tq = df => df < T975.length ? T975[df] : df < 60 ? 2.01 : df < 120 ? 1.99 : 1.96;
export function pairedDiff(after, before) {
  const d = Object.keys(after || {}).filter(s => before && s in before && isFinite(after[s]) && isFinite(before[s])).map(s => after[s] - before[s]);
  if (!d.length) return null;
  const mean = d.reduce((a, b) => a + b, 0) / d.length;
  const sd = d.length > 1 ? Math.sqrt(d.reduce((a, b) => a + (b - mean) ** 2, 0) / (d.length - 1)) : NaN;
  return {mean, half: d.length > 1 ? tq(d.length - 1) * sd / Math.sqrt(d.length) : null, n: d.length};
}
// "up"/"down" only when the change is larger than its noise (the interval leaves 0 out); "" inside the noise
export const tone = (e, lowerBetter = false) => {
  if (!e || e.mean === null || e.mean === undefined || Math.abs(e.mean) < 5e-4) return "";
  if (e.half !== null && e.half !== undefined && Math.abs(e.mean) <= e.half) return "noise";
  return (e.mean > 0) !== lowerBetter ? "up" : "down";
};
export function fmtci(metric, e) {
  if (!e || e.mean === null || e.mean === undefined) return "";
  const h = e.half === null || e.half === undefined ? "" : ` ±${(SHARE.test(metric) ? e.half * 100 : e.half).toFixed(SHARE.test(metric) ? 1 : 2)}`;
  return fmtd(metric, e.mean) + h;
}
export const noiseNote = e => !e ? "" : e.half === null || e.half === undefined ? " (one song: no noise estimate)"
  : Math.abs(e.mean) <= e.half ? ` (within the songs' noise: the 95% interval includes 0)` : ` (beyond the songs' noise, 95% interval)`;
export const LOWER_BETTER = /^(wer|cer|syllable_wer|note_missing|note_extra|voicing_false_alarm|pitch_err_semitones)$/;
// a bias is better closer to 0: its change judged on the size
export const better = (metric, before, after) => {
  const d = /_bias_ms$/.test(metric) ? Math.abs(before) - Math.abs(after) : LOWER_BETTER.test(metric) ? before - after : after - before;
  return Math.abs(d) < 1e-9 ? "" : d > 0 ? "up" : "down";
};

// per checkpoint kind (words, syllables, pitch curve, notes, the chart): the last enabled step that writes it,
// where it reaches its final form (pipeline/core.py: Pipeline.layout checkpoints)
export function finalSteps(layout) {
  const out = {};
  if (!layout) return out;
  for (const s of layout.steps) {
    const c = layout.checkpoints.steps[s.id];
    if (s.enabled && c && c.mode === "alone") for (const a of c.direct) out[a] = s.id;
  }
  return out;
}
// every metric of a measured checkpoint row, one per line (a tooltip)
export const allMetrics = r => Object.keys(r.metrics).sort().map(k => `${k}: ${fmtv(k, r.metrics[k] && r.metrics[k].mean)}`).join("\n");
