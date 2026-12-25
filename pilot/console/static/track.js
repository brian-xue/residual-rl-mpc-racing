// The track from above: walls, line, what the MPC predicts, where the car was, is and goes next.

import { clamp, color, h, key, sheet } from "./dom.js";
import { Run } from "./store.js";

const path = (rings, close = true) => {
  const p = new Path2D();
  for (const r of rings) { r.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y))); if (close) p.closePath(); }
  return p;
};

export class TrackView {
  constructor(canvas, legend, app) {
    Object.assign(this, { canvas, legend, app, follow: true, near: 30, far: 5, at: [0, 0], shown: "" });
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); this.drag = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.drag) return;
      this.shift ??= [0, 0];
      this.shift[0] -= (e.clientX - this.drag[0]) / this.zoom; this.shift[1] += (e.clientY - this.drag[1]) / this.zoom;
      this.drag = [e.clientX, e.clientY];
      app.draw();
    });
    for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => { this.drag = null; });
    canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.scale(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002))); }, { passive: false });
    new ResizeObserver(() => { this.fit(); app.draw(); }).observe(canvas);
  }

  get zoom() { return this.follow ? this.near : this.far; } // pixels per meter
  scale(f) { if (this.follow) this.near = clamp(this.near * f, 4, 260); else this.far = clamp(this.far * f, 0.5 * this.least, 260); this.app.draw(); }
  look(follow) { this.follow = follow; this.shift = [0, 0]; if (!follow) this.fit(); this.app.draw(); }

  set(track) {
    if (this.track === track) return;
    this.track = track;
    if (!track) return;
    this.road = path(track.legal.flat()); this.walls = path(track.walls.flat());
    this.line = path([track.line.x.map((x, i) => [x, track.line.y[i]])]);
    const xs = track.line.x, ys = track.line.y;
    this.box = [Math.min(...xs) - 1.5, Math.max(...xs) + 1.5, Math.min(...ys) - 1.5, Math.max(...ys) + 1.5];
    this.fit();
  }

  fit() {
    if (!this.box) return;
    const [a, b, c, d] = this.box, top = 44, bottom = this.legend.offsetHeight + 14; // the buttons and the legend lie on the map
    this.least = this.far = Math.max(Math.min((this.canvas.clientWidth - 24) / (b - a), (this.canvas.clientHeight - top - bottom) / (d - c)), 0.5);
    this.middle = [(a + b) / 2, (c + d) / 2 + (top - bottom) / 2 / this.far];
  }

  onLine(s) {
    const { x, y } = this.track.line, n = x.length, L = this.app.run.d.length, q = ((((s % L) + L) % L) / L) * n, i = Math.floor(q) % n, j = (i + 1) % n, w = q - Math.floor(q);
    return [x[i] + w * (x[j] - x[i]), y[i] + w * (y[j] - y[i])];
  }

  draw() {
    const { app } = this, { run, other, t } = app, [c, w, ht] = sheet(this.canvas);
    if (!run || !this.track) return;
    const now = run.pose(t), z = this.zoom, r = window.devicePixelRatio || 1;
    const [cx, cy] = this.follow ? this.onLine(now.s + 0.35 * now.v) : this.middle, [dx, dy] = this.shift ?? [0, 0];
    this.at = [cx + dx, cy + dy];
    const world = () => c.setTransform(r * z, 0, 0, -r * z, r * (w / 2 - this.at[0] * z), r * (ht / 2 + this.at[1] * z)), px = 1 / z;
    const stroke = (p, col, width, dash = []) => { c.strokeStyle = col; c.lineWidth = width * px; c.setLineDash(dash.map((x) => x * px)); c.stroke(p); c.setLineDash([]); };
    world();
    c.lineJoin = c.lineCap = "round";
    c.fillStyle = color.road; c.fill(this.road, "evenodd");
    stroke(this.road, color.axis, 1);
    c.fillStyle = color.wall; c.fill(this.walls, "evenodd");
    stroke(this.line, color.ink2, 1.2, [6, 5]);

    const way = (q, from, to) => { const p = new Path2D(), { x, y } = q.fine; for (let i = Math.max(from, to - 6000); i <= to; i++) (i > Math.max(from, to - 6000) ? p.lineTo(x[i], y[i]) : p.moveTo(x[i], y[i])); return p; };
    this.gate(c, run.pose(0), px);
    if (other) stroke(way(other, 0, other.iAt(t)), color.other, 2);
    const ahead = Math.min(run.iAt(t + 1.2), run.fine.t.length - 1);
    if (ahead > now.i) stroke(way(run, now.i, ahead), color.ink, 1);
    stroke(way(run, 0, now.i), color.ink, 2);
    if (run.d.at != null && run.d.at * run.ts <= t) this.dot(c, run.pose(run.d.at * run.ts), px, color.ink);

    const plan = run.n ? run.plan[run.kAt(t)] : null;
    if (plan && !(run.done && t >= run.tEnd)) {
      stroke(path([plan.x.map((x, i) => [x, plan.y[i]])], false), color.mpc, 2);
      c.fillStyle = color.mpc;
      for (let i = 0; i < plan.x.length; i++) { c.beginPath(); c.arc(plan.x[i], plan.y[i], 2.4 * px, 0, 7); c.fill(); }
    }
    if (other) this.car(c, other, other.pose(t), px, color.other, t);
    this.car(c, run, now, px, color.ink, t);
    c.setTransform(r, 0, 0, r, 0, 0);
    for (const q of [other, run]) if (q?.done && t >= q.tEnd - 1e-9) this.outcome(c, q, z, w, ht);
    this.ruler(c, z, ht);
    this.explain(other, plan);
  }

  gate(c, p, px) { // where the lap starts
    c.save(); c.translate(p.x, p.y); c.rotate(p.yaw);
    c.strokeStyle = color.ink2; c.lineWidth = 2 * px; c.beginPath(); c.moveTo(0, -0.55); c.lineTo(0, 0.55); c.stroke(); c.restore();
  }

  dot(c, p, px, col) { c.beginPath(); c.arc(p.x, p.y, 4.5 * px, 0, 7); c.fillStyle = color.surface; c.fill(); c.strokeStyle = col; c.lineWidth = 2 * px; c.stroke(); }

  car(c, run, p, px, col, t) {
    const { length: L, width: W, tires, tire_length: a, tire_width: b } = this.track.car, mine = run === this.app.run;
    if (L / px < 14) { c.beginPath(); c.arc(p.x, p.y, 6 * px, 0, 7); c.fillStyle = col; c.fill(); c.strokeStyle = color.surface; c.lineWidth = 2 * px; c.stroke(); return; } // too small to see: a dot
    c.save(); c.translate(p.x, p.y);
    c.strokeStyle = col; c.lineWidth = 1.2 * px; c.beginPath(); c.moveTo(0, 0); // the way it moves: with sideslip, not the way it points
    c.lineTo(0.14 * p.v * Math.cos(p.yaw + p.slip), 0.14 * p.v * Math.sin(p.yaw + p.slip)); c.stroke();
    c.rotate(p.yaw);
    c.fillStyle = color.surface; c.globalAlpha = 0.85; c.fillRect(-L / 2, -W / 2, L, W); c.globalAlpha = 1;
    c.lineWidth = 1.6 * px; c.strokeRect(-L / 2, -W / 2, L, W);
    c.beginPath(); c.moveTo(L / 2 - 0.13, -W / 2 + 0.03); c.lineTo(L / 2 - 0.03, 0); c.lineTo(L / 2 - 0.13, W / 2 - 0.03); c.stroke();
    tires.forEach(([x, y], i) => {
      c.save(); c.translate(x, y); if (i < 2) c.rotate(p.delta);
      c.fillStyle = mine && run.at(i < 2 ? "slide_front" : "slide_rear", t) > 1 ? color.critical : col;
      c.fillRect(-a / 2, -b / 2, a, b); c.restore();
    });
    if (mine && run.n && !(run.done && t >= run.tEnd)) for (const [name, k, len] of [["cmd", "delta_cmd", 0.85], ["mpc", "delta_mpc", 0.7]]) {
      const d = run.cmd(k, t); if (d == null) continue;
      c.strokeStyle = color[name]; c.lineWidth = 2.2 * px; c.beginPath(); c.moveTo(tires[0][0], 0); c.lineTo(tires[0][0] + len * Math.cos(d), len * Math.sin(d)); c.stroke();
    }
    c.restore();
  }

  outcome(c, q, z, w, ht) {
    if (q.d.outcome === "completed" || q.d.outcome === "running") return;
    const e = q.d.end, x = w / 2 + (e.x - this.at[0]) * z, y = ht / 2 - (e.y - this.at[1]) * z, text = `${Run.flags[q.d.outcome]?.label ?? q.d.outcome}, ${e.t.toFixed(2)} s`;
    c.strokeStyle = color.critical; c.lineWidth = 2.5; c.beginPath(); c.moveTo(x - 6, y - 6); c.lineTo(x + 6, y + 6); c.moveTo(x + 6, y - 6); c.lineTo(x - 6, y + 6); c.stroke();
    c.font = "600 12px system-ui"; c.textAlign = "left"; c.textBaseline = "middle";
    c.lineWidth = 4; c.strokeStyle = color.surface; c.strokeText(text, x + 12, y - 12); c.fillStyle = q === this.app.run ? color.ink : color.ink2; c.fillText(text, x + 12, y - 12);
  }

  ruler(c, z) {
    const m = [1, 2, 5, 10, 20, 50].find((k) => k * z > 45) ?? 100;
    c.strokeStyle = color.ink2; c.lineWidth = 1.5; c.beginPath(); c.moveTo(12, 12); c.lineTo(12, 17); c.lineTo(12 + m * z, 17); c.lineTo(12 + m * z, 12); c.stroke();
    c.fillStyle = color.ink2; c.font = "11px system-ui"; c.textAlign = "left"; c.textBaseline = "top"; c.fillText(`${m} m`, 12, 21);
  }

  explain(other, plan) {
    const now = `${!!other}${!!plan}`;
    if (now === this.shown) return;
    this.shown = now;
    this.legend.replaceChildren(key("plan", "reference line"), key("mpc", "MPC: predicted path, steering"), key("cmd", "applied steering"), key("", "car, path so far"), key("next", "path of the next 1.2 s"), ...(other ? [key("other", "compared run")] : []), h("div", { class: "key" }, h("i", { class: "mark slide" }), h("span", {}, "tire slides")));
  }
}
