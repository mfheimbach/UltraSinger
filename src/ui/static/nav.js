// Places: the sidebar (Bench, Results, Metrics, Songs, Plan). One place at a time in the main area, or a
// place next to the bench (split). The browser's Back goes to the place before.
import {$, $$} from "./api.js";
import {gutter} from "./split.js";

export const nav = {place: "bench", sub: null, openers: {}, guards: [], noPush: false};

export function registerPlace(place, opener) { nav.openers[place] = opener; }
export function guard(fn) { nav.guards.push(fn); }        // fn(from, to) -> false keeps the place

export function showPlace(place, sub = null, push = true) {
  if (place !== nav.place && nav.guards.some(g => g(nav.place, place) === false)) return false;
  const changed = place !== nav.place || sub !== nav.sub;
  nav.place = place; nav.sub = sub;
  document.body.dataset.place = place;
  $("#sheet").hidden = place === "bench";
  $$("#side [data-place]").forEach(b => b.setAttribute("aria-current", b.dataset.place === place ? "page" : "false"));
  if (push && changed && !nav.noPush) history.pushState({place, sub}, "", `#${place}${sub ? "/" + sub : ""}`);
  nav.noPush = false;
  return true;
}

export function go(place, sub = null) {
  if (place === "bench") return showPlace("bench");
  const open = nav.openers[place];
  if (open) open(sub); else showPlace(place, sub);
}

window.addEventListener("popstate", e => {
  const st = e.state || {place: "bench"};
  if (st.place === nav.place && st.sub === nav.sub) return;
  if (nav.guards.some(g => g(nav.place, st.place) === false)) { history.pushState({place: nav.place, sub: nav.sub}, "", `#${nav.place}`); return; }
  nav.noPush = true;                                      // the opener redraws its place without a new entry
  go(st.place || "bench", st.sub);
});

$$("#side [data-place]").forEach(b => b.onclick = () => go(b.dataset.place));
gutter($("#views-gutter"), {container: () => $(".views"), key: "us-bench-w", prop: "--bench-w", def: 0.25, min: 0.15, max: 0.7});
try { document.body.classList.toggle("split", localStorage.getItem("us-split") === "1"); } catch { /* default */ }
$("#sheet-split").onclick = () => {
  const on = !document.body.classList.contains("split");
  document.body.classList.toggle("split", on);
  $("#sheet-split").textContent = on ? "Full width" : "Next to the bench";
  try { localStorage.setItem("us-split", on ? "1" : "0"); } catch { /* a convenience only */ }
};
$("#sheet-split").textContent = document.body.classList.contains("split") ? "Full width" : "Next to the bench";
history.replaceState({place: "bench", sub: null}, "", location.pathname);
document.body.dataset.place = "bench";
