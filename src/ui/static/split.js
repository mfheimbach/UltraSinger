// Movable borders: drag a gutter to resize the pane before it; the size (a share of the container) is
// kept per key in localStorage; a double click goes back to the default.

export function gutter(el, {container, key, prop, def, min = 0.15, max = 0.85}) {
  const box = () => (typeof container === "function" ? container() : container);
  const put = f => box()?.style.setProperty(prop, `${(100 * f).toFixed(2)}%`);
  let f = def;
  try { const v = parseFloat(localStorage.getItem(key)); if (v > 0 && v < 1) f = v; } catch { /* storage off */ }
  put(f);
  el.setAttribute("role", "separator");
  el.title = "Drag to resize; double click: back to the default";
  el.addEventListener("pointerdown", e => {
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    document.body.classList.add("resizing");
    const r = box().getBoundingClientRect();
    const move = ev => { f = Math.min(max, Math.max(min, (ev.clientX - r.left) / r.width)); put(f); };
    const up = () => {
      el.removeEventListener("pointermove", move);
      document.body.classList.remove("resizing");
      try { localStorage.setItem(key, String(f)); } catch { /* storage off */ }
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up, {once: true});
    el.addEventListener("pointercancel", up, {once: true});
  });
  el.addEventListener("dblclick", () => {
    f = def; put(f);
    try { localStorage.removeItem(key); } catch { /* storage off */ }
  });
}
