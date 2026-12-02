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
export const LOWER_BETTER = /^(wer|cer|syllable_wer|note_missing|note_extra|voicing_false_alarm|pitch_err_semitones)$/;
// a bias is better closer to 0: its change judged on the size
export const better = (metric, before, after) => {
  const d = /_bias_ms$/.test(metric) ? Math.abs(before) - Math.abs(after) : LOWER_BETTER.test(metric) ? before - after : after - before;
  return Math.abs(d) < 1e-9 ? "" : d > 0 ? "up" : "down";
};
