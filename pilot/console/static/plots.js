// Telemetry over time: limits on top, one measured quantity per panel below, all on one time axis.
// A panel has two sheets: the curves, drawn again only when data or window change, and what moves with the playhead.

import { clamp, color, h, icon, key, mark, num, sheet, tip } from "./dom.js";
import { Run } from "./store.js";

// role: whose number it is, which decides its color. fine: every 10 ms; otherwise one value per control interval, held until the next.
// pred: the MPC's prediction of the same quantity. limits: names in the run's limits, or numbers.
const PANELS = [
  { id: "speed", title: "Speed", unit: "m/s", d: 2, lines: [["v", "car", "", 1], ["v_plan", "planned", "plan", 1, "smooth"]], pred: "v" },
  { id: "e_y", title: "Lateral error", unit: "m", d: 3, lines: [["e_y", "car", "", 1]], pred: "e_y", limits: ["e_y"], least: 0.15 },
  { id: "steer", title: "Steering", unit: "rad", d: 3, lines: [["delta_cmd", "applied", "cmd"], ["delta_mpc", "MPC", "mpc"], ["delta", "wheels", "", 1]], limits: ["steer"], least: 0.1 },
  { id: "residual", title: "RL residual", unit: "rad", d: 3, lines: [["delta_policy", "asked for", "asked"], ["delta_res", "applied", "res"]], main: "delta_res", limits: ["residual"], least: 0.05 },
  { id: "accel", title: "Acceleration", unit: "m/s²", d: 2, lines: [["accel_cmd", "applied", "cmd"], ["a_mpc", "MPC", "mpc"], ["accel_applied", "car", "", 1]], limits: ["accel"], least: 1 },
  { id: "slip", title: "Sideslip", unit: "rad", d: 3, lines: [["slip", "car", "", 1]], pred: "slip", limits: ["slip"], least: 0.05 },
  { id: "yaw_rate", title: "Yaw rate", unit: "rad/s", d: 2, lines: [["yaw_rate", "car", "", 1]], pred: "yaw_rate", least: 0.5 },
  { id: "use_front", title: "Front tire use", unit: "of grip", d: 2, lines: [["tire_use_front", "car", "", 1]], limits: [1], range: [0, 1.05] },
  { id: "use_rear", title: "Rear tire use", unit: "of grip", d: 2, lines: [["tire_use_rear", "car", "", 1]], limits: [1], range: [0, 1.05] },
  { id: "alpha_front", title: "Front slip angle", unit: "rad", d: 3, lines: [["alpha_front", "car", "", 1]], pred: "alpha_front", limits: ["alpha_front"], least: 0.05 },
  { id: "alpha_rear", title: "Rear slip angle", unit: "rad", d: 3, lines: [["alpha_rear", "car", "", 1]], pred: "alpha_rear", limits: ["alpha_rear"], least: 0.05 },
  { id: "push_force", title: "Push, side force", unit: "N", d: 1, lines: [["push_force", "from outside", ""]], least: 20, push: true },
  { id: "push_moment", title: "Push, yaw moment", unit: "N m", d: 2, lines: [["push_moment", "from outside", ""]], least: 1, push: true },
  { id: "time", title: "Computing time", unit: "ms", d: 1, lines: [["act_ms", "controller", ""], ["solve_ms", "MPC solver", "mpc"]], limits: ["interval_ms"], range: [0, 5] },
  { id: "iterations", title: "Solver iterations", unit: "", d: 0, lines: [["solver_iterations", "OSQP", "mpc"]], range: [0, 50], off: true },
  { id: "slack", title: "Planned over slip limit", unit: "rad", d: 4, lines: [["slack_max", "largest", "mpc"]], range: [0, 0.01], off: true },
  { id: "a_lat", title: "Lateral acceleration", unit: "m/s²", d: 2, lines: [["a_lat", "car", "", 1]], limits: ["grip"], least: 1, off: true },
].map((p) => ({ limits: [], ...p, lines: p.lines.map(([name, label, role, fine, how]) => ({ name, label, role, fine: !!fine && how !== "smooth", smooth: how === "smooth" })), main: p.main ?? p.lines.find((l) => l[3])?.[0] ?? p.lines[0][0] }));

const TALL = 82, LANE = 13, AXIS = 19, LEVELS = [null, ["ink2", 3], ["warning", 7], ["critical", 11]];
const nice = (x) => { const p = 10 ** Math.floor(Math.log10(x)); return p * [1, 2, 5, 10].find((k) => k * p >= x * 0.999); };

export class Plots {
  constructor(root, app) {
    Object.assign(this, { root, app, win: null, hover: null, w: 0, stale: true });
    let off;
    try { off = JSON.parse(localStorage.getItem("console.panels.off")); } catch { /* not allowed or broken: the standard set */ }
    this.off = new Set(Array.isArray(off) ? off : PANELS.filter((p) => p.off).map((p) => p.id));
    this.panels = PANELS.map((def) => this.panel(def));
    this.lanes = h("canvas");
    this.lanesTop = h("canvas");
    this.span = [["Whole run", null], ["10 s", 10], ["3 s", 3], ["1 s", 1]].map(([text, s]) => h("button", { type: "button", onclick: () => this.zoomTo(s), data: { span: String(s) } }, text));
    const area = h("div", { class: "area" }, this.lanes, this.lanesTop);
    area.style.height = `${Run.lanes.length * LANE + AXIS}px`;
    root.replaceChildren(
      h("div", { class: "head" },
        h("div", { class: "tools" }, h("strong", {}, "Telemetry"), this.when = h("span", { class: "quiet" }), h("span", { class: "grow" }), ...this.span,
          h("details", {}, h("summary", { class: "button" }, "Plots"), h("div", {}, PANELS.map((p) => h("label", { class: "pair" }, h("input", { type: "checkbox", checked: !this.off.has(p.id), onchange: (e) => this.toggle(p.id, e.target.checked) }), p.title))))),
        h("div", { class: "row lanes" }, h("div", { class: "gutter" }, Run.lanes.map((l) => h("div", {}, l)), this.first = h("div", { class: "key", hidden: true }, mark("first"), "first violation")), area)),
      ...this.panels.map((p) => p.el));
    this.listen(area, null);
    for (const p of this.panels) this.listen(p.area, p);
    new ResizeObserver(() => { this.w = area.clientWidth; this.app.changed(); }).observe(area);
  }

  panel(def) {
    const p = { def, values: {}, base: h("canvas"), top: h("canvas") };
    p.rows = def.lines.map((l) => { const v = p.values[l.name] = h("span", { class: "val" }); return h("div", { class: "key" }, mark(l.role), h("span", {}, l.label), v); });
    p.area = h("div", { class: "area", role: "img", "aria-label": `${def.title} over time. The numbers are under "All numbers".` }, p.base, p.top);
    p.area.style.height = `${TALL}px`;
    p.el = h("div", { class: "row panel", hidden: true }, h("div", { class: "gutter" }, h("div", { class: "title" }, def.title, " ", h("span", { class: "unit" }, def.unit)), p.rows), p.area);
    return p;
  }

  toggle(id, on) {
    if (on) this.off.delete(id); else this.off.add(id);
    try { localStorage.setItem("console.panels.off", JSON.stringify([...this.off])); } catch { /* only for this visit then */ }
    this.app.changed();
  }

  visible() { // the pushes only where there are some
    const pushed = [this.app.run, this.app.other].some((r) => r?.d.pushed);
    for (const { el, def } of this.panels) el.hidden = this.off.has(def.id) || (!!def.push && !pushed);
  }

  // ------------------------------------------------------------ time window
  get all() {
    const { run, other } = this.app, end = Math.max(run?.tEnd ?? 0, other?.tEnd ?? 0);
    return [0, run && !run.done ? Math.max(10, Math.ceil((end + 0.5) / 5) * 5) : Math.max(end, 0.5)];
  }
  get window() { return this.win ?? this.all; }
  set(a, b) {
    const [, end] = this.all, len = clamp(b - a, 0.2, end);
    a = clamp(a, 0, Math.max(end - len, 0));
    this.win = len >= end - 1e-6 ? null : [a, a + len];
    this.app.changed();
  }
  zoomTo(span) { if (span == null) { this.win = null; this.app.changed(); } else this.set(this.app.t - 0.6 * span, this.app.t + 0.4 * span); }
  keep(t) { // turn the page when the playhead leaves the window
    if (!this.win) return;
    const [a, b] = this.win, len = b - a;
    if (t > b + 1e-6) this.set(t - 0.1 * len, t + 0.9 * len); else if (t < a - 1e-6) this.set(t - 0.9 * len, t + 0.1 * len);
  }
  time(e, el) { const [a, b] = this.window, r = el.getBoundingClientRect(); return a + clamp((e.clientX - r.left) / r.width, 0, 1) * (b - a); }

  listen(el, panel) {
    const at = (e) => clamp(this.time(e, el), 0, this.app.run?.tEnd ?? 0);
    el.addEventListener("pointerdown", (e) => { if (!this.app.run || e.button) return; el.setPointerCapture(e.pointerId); this.drag = true; this.app.seek(at(e), true); });
    el.addEventListener("pointermove", (e) => {
      if (!this.app.run) return;
      if (this.drag) this.app.seek(at(e), true);
      this.hover = at(e);
      if (panel) this.tell(panel, this.hover, e); else this.tellLane(e, el);
      this.app.draw();
    });
    for (const n of ["pointerup", "pointercancel"]) el.addEventListener(n, () => { this.drag = false; });
    el.addEventListener("pointerleave", () => { this.hover = null; tip.hide(); this.app.draw(); });
    el.addEventListener("dblclick", () => this.zoomTo(null));
    el.addEventListener("wheel", (e) => {
      const [a, b] = this.window;
      if (e.ctrlKey || e.metaKey) { e.preventDefault(); const t = this.time(e, el), f = Math.exp(e.deltaY * 0.01); this.set(t - (t - a) * f, t + (b - t) * f); }
      else if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) { e.preventDefault(); if (this.win) this.set(a + (e.deltaX / this.w) * (b - a), b + (e.deltaX / this.w) * (b - a)); }
    }, { passive: false });
  }

  tell(p, t, e) {
    const { run, other } = this.app, { def } = p, u = def.unit ? ` ${def.unit}` : "", main = def.lines.find((l) => l.name === def.main);
    tip.show(e.clientX, e.clientY, h("b", {}, `${def.title}, ${num(t, 2)} s`), this.lines(run, def).map((l) => key(l.role, l.label, num(value(run, l, t), def.d) + u)), other && t <= other.tEnd && key("other", `compared run, ${main.label}`, num(value(other, main, t), def.d) + u));
  }

  tellLane(e, el) {
    const { run } = this.app, l = Math.floor((e.clientY - el.getBoundingClientRect().top) / LANE), k = run.kAt(this.hover), lane = Run.lanes[l];
    if (!lane || !run.n) return tip.hide();
    const on = run.flags[k].map((c) => Run.flags[c]).filter((f) => f.lane === lane);
    tip.show(e.clientX, e.clientY, h("b", {}, `${lane}, ${num(k * run.ts, 2)} s`), on.length ? on.map((f) => h("div", {}, flagIcon(f), " ", f.label, h("div", { class: "quiet" }, f.meaning))) : h("div", { class: "quiet" }, "nothing reached"));
  }

  lines(run, def) { return def.lines.filter((l) => l.role !== "asked" || run?.changed); }

  // ------------------------------------------------------------ curves
  drawBase() {
    const { run, other } = this.app, [a, b] = this.window, w = this.w;
    for (const s of this.span) { const v = s.dataset.span; s.setAttribute("aria-pressed", String(v === "null" ? !this.win : !!this.win && Math.abs(b - a - Number(v)) < 1e-6)); }
    this.visible();
    if (!w) return;
    const x = (t) => ((t - a) / (b - a)) * w, step = nice((b - a) / Math.max(w / 75, 2)), ticks = [];
    for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + 1e-9; t += step) ticks.push(t);
    this.drawLanes(run, x, ticks, step);
    for (const p of this.panels) if (!p.el.hidden) this.drawPanel(p, run, other, a, b, x, ticks);
  }

  drawLanes(run, x, ticks, step) {
    const n = Run.lanes.length, [c, w, ht] = sheet(this.lanes, this.w, n * LANE + AXIS), [a, b] = this.window;
    c.fillStyle = color.grid;
    for (let l = 0; l < n; l++) c.fillRect(0, (l + 1) * LANE - 1, w, 1);
    if (run) run.levels.forEach((levels, l) => {
      for (let k = Math.max(Math.floor(a / run.ts) - 1, 0); k < run.n && k * run.ts <= b; k++) {
        const v = levels[k]; if (!v) continue;
        let e = k; while (e + 1 < run.n && levels[e + 1] === v) e++;
        const [col, tall] = LEVELS[v], x0 = x(k * run.ts), x1 = x(Math.min((e + 1) * run.ts, run.tEnd));
        c.fillStyle = color[col]; c.fillRect(x0, (l + 0.5) * LANE - 0.5 - tall / 2, Math.max(x1 - x0, 1.5), tall);
        k = e;
      }
    });
    c.fillStyle = color.ink2; c.font = "11px system-ui"; c.textBaseline = "middle";
    for (const t of ticks) { const q = x(t); c.textAlign = q < 14 ? "left" : q > w - 20 ? "right" : "center"; c.fillText(`${num(t, step < 0.1 ? 2 : step < 1 ? 1 : 0)}${t === ticks[ticks.length - 1] ? " s" : ""}`, clamp(q, 1, w - 1), n * LANE + AXIS / 2 + 1); }
    this.moments(c, run, x, ht - AXIS);
    this.first.hidden = !run?.d.verdict.first_violation;
  }

  moments(c, run, x, ht) { // where the run was branched, dashed, and where its first rule was broken, red
    const line = (t, col, width, dash) => { c.strokeStyle = col; c.lineWidth = width; c.setLineDash(dash); c.beginPath(); c.moveTo(x(t), 0); c.lineTo(x(t), ht); c.stroke(); c.setLineDash([]); };
    if (run?.d.at != null) line(run.d.at * run.ts, color.ink, 1, [2, 3]);
    if (run?.d.verdict.first_violation) line(run.d.verdict.first_violation.t, color.critical, 1.5, []);
  }

  drawPanel(p, run, other, a, b, x, ticks) {
    const { def } = p, [c, w, ht] = sheet(p.base, this.w, TALL);
    c.fillStyle = color.grid;
    for (const t of ticks) c.fillRect(Math.round(x(t)), 0, 1, ht);
    if (!run) return;
    const main = def.lines.find((l) => l.name === def.main), curves = [...(other ? [[other, main, "other"]] : []), ...this.lines(run, def).map((l) => [run, l, l.role])];
    let lo = def.range?.[0] ?? Infinity, hi = def.range?.[1] ?? -Infinity;
    for (const [q, l] of curves) { const [Y, dt] = series(q, l), n = Math.min(Math.ceil(b / dt) + 1, Y.length); for (let i = Math.max(Math.floor(a / dt), 0); i < n; i++) { const v = Y[i]; if (v != null) { if (v < lo) lo = v; if (v > hi) hi = v; } } }
    if (lo > hi) [lo, hi] = [0, 0];
    if (def.least) { lo = Math.min(lo, -def.least); hi = Math.max(hi, def.least); }
    const limits = def.limits.map((l) => (typeof l === "number" ? l : run.d.limits[l])).filter((l) => l != null).flatMap((l) => (def.range ? [l] : [l, -l])).filter((l) => (l > 0 ? hi > 0.65 * l : lo < 0.65 * l));
    for (const l of limits) { lo = Math.min(lo, l); hi = Math.max(hi, l); }
    if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
    const pad = 0.07 * (hi - lo), y0 = lo - pad, y1 = hi + pad, y = p.y = (v) => ht - 1 - ((v - y0) / (y1 - y0)) * (ht - 2), step = nice((hi - lo) / 2.6), digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    c.font = "10px system-ui"; c.textAlign = "left"; c.textBaseline = "bottom";
    const labels = [];
    for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) { c.fillStyle = color.grid; c.fillRect(0, Math.round(y(v)), w, 1); labels.push([num(v, digits), y(v)]); }
    c.strokeStyle = color.ink2; c.lineWidth = 1; c.setLineDash([5, 4]);
    for (const l of limits) { c.beginPath(); c.moveTo(0, y(l)); c.lineTo(w, y(l)); c.stroke(); }
    c.setLineDash([]); c.lineJoin = "round";
    for (const [q, l, role] of curves) {
      c.strokeStyle = role === "plan" ? color.ink2 : role === "asked" ? color.res : color[role] ?? color.ink; if (!role) c.strokeStyle = color.ink;
      c.lineWidth = role === "cmd" ? 3 : role === "plan" || role === "asked" ? 1.4 : role === "mpc" && def.lines.length > 1 ? 1.5 : 1.8;
      c.setLineDash(role === "plan" || role === "asked" ? [4, 3] : []);
      trace(c, q, l, a, b, x, y);
    }
    c.setLineDash([]);
    this.moments(c, run, x, ht);
    c.lineWidth = 3; c.strokeStyle = color.surface; c.fillStyle = color.ink2;
    for (const [text, q] of labels) if (q > 12) { c.strokeText(text, 2, q - 1); c.fillText(text, 2, q - 1); }
  }

  // ------------------------------------------------------------ what moves
  drawTop() {
    const { run, t } = this.app, [a, b] = this.window, w = this.w, T = this.hover ?? t;
    if (!w) return;
    const x = (q) => ((q - a) / (b - a)) * w, plan = run?.n && !(run.done && t >= run.tEnd) ? run.plan[run.kAt(t)] : null;
    const cursor = (c, ht) => {
      if (this.hover != null && !this.drag) { c.strokeStyle = color.ink2; c.lineWidth = 1; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x(this.hover), 0); c.lineTo(x(this.hover), ht); c.stroke(); c.setLineDash([]); }
      if (run && t >= a - 1e-9 && t <= b + 1e-9) { c.fillStyle = color.ink; c.fillRect(clamp(x(t) - 0.75, 0, w - 1.5), 0, 1.5, ht); }
    };
    this.when.textContent = run ? (this.hover != null && !this.drag ? `values at the pointer, ${num(this.hover, 2)} s` : `values at ${num(t, 2)} s`) : "";
    const lanes = sheet(this.lanesTop, w, Run.lanes.length * LANE + AXIS);
    cursor(lanes[0], Run.lanes.length * LANE + 4);
    for (const p of this.panels) {
      if (p.el.hidden) continue;
      const [c, , ht] = sheet(p.top, w, TALL), { def } = p;
      const P = plan && def.pred && p.y ? plan[def.pred] : null;
      if (P) {
        c.save(); c.beginPath(); c.rect(0, 0, w, ht); c.clip();
        c.strokeStyle = color.mpc; c.lineWidth = 1.6; c.beginPath();
        P.forEach((v, i) => (i ? c.lineTo(x(plan.t[i]), p.y(v)) : c.moveTo(x(plan.t[i]), p.y(v)))); c.stroke(); c.restore();
      }
      cursor(c, ht);
      for (const [i, l] of def.lines.entries()) { p.rows[i].hidden = l.role === "asked" && !run?.changed; p.values[l.name].textContent = run ? num(value(run, l, T), def.d) : ""; }
    }
  }
}

export const flagIcon = (f) => (f.level === "broken" ? icon("critical", "critical") : f.level === "limit" ? icon("warning", "warning") : icon("note", "note"));

// [values, seconds from one to the next]
const series = (run, l) => (l.fine ? [run.fine[l.name] ?? [], run.dt] : [run.col[l.name] ?? [], run.ts]);
const value = (run, l, t) => (l.fine ? run.at(l.name, t) : run.cmd(l.name, t));

function trace(c, run, l, a, b, x, y) {
  const [Y, dt] = series(run, l), from = Math.max(Math.floor(a / dt) - 1, 0), to = Math.min(Math.ceil(b / dt) + 1, Y.length - 1), hold = !l.fine && !l.smooth, T = (i) => (l.fine ? run.fine.t[i] : i * dt);
  c.beginPath();
  let pen = false, last = 0;
  if (l.fine && (to - from) / (x(b) - x(a)) > 3) { // more points than pixels: the lowest and the highest of each pixel, so that no peak is lost
    let px = -1e9, lo = 0, hi = 0;
    const put = () => { if (pen) { c.lineTo(px, y(lo)); c.lineTo(px, y(hi)); } };
    for (let i = from; i <= to; i++) {
      const v = Y[i], q = Math.floor(x(T(i)));
      if (v == null) { put(); pen = false; px = -1e9; continue; }
      if (q !== px) { put(); if (!pen) c.moveTo(q, y(v)); pen = true; px = q; lo = hi = v; } else { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }
    put();
  } else {
    for (let i = from; i <= to; i++) {
      const v = Y[i]; if (v == null) { if (pen && hold) c.lineTo(x(T(i)), last); pen = false; continue; }
      const q = x(T(i)), r = y(v);
      if (!pen) c.moveTo(q, r); else { if (hold) c.lineTo(q, last); c.lineTo(q, r); }
      pen = true; last = r;
    }
    if (pen && hold) c.lineTo(x(Math.min(T(to) + dt, run.tEnd)), last);
  }
  c.stroke();
}
