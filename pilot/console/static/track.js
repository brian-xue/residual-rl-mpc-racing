// The track from above: walls, line, what the MPC predicts, where the car was, is and goes next.

import { clamp, color, full, h, key, sheet } from "./dom.js";

const path = (rings, close = true) => {
  const p = new Path2D();
  for (const r of rings) { r.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y))); if (close) p.closePath(); }
  return p;
};

const signed = (x) => `${x > 0 ? "+" : ""}${full(Number(x.toPrecision(4)))}`;
export const pushed = (f) => [f.force && `${signed(f.force)} N`, f.moment && `${signed(f.moment)} N m`].filter(Boolean).join(", ") || "none";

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
    const screen = () => c.setTransform(r, 0, 0, r, 0, 0);
    for (const q of [other, run]) for (const f of q?.pushes ?? []) if (f.from * q.ts <= t + 1e-9) { world(); const at = q.pose(f.from * q.ts), end = this.push(c, f, at, px, q === other ? color.other : t < f.to * q.ts ? color.ink : color.ink2); screen(); this.say(c, pushed(f), end, w, ht, q === other); }
    world();
    if (other) this.car(c, other, other.pose(t), px, color.other, t);
    this.car(c, run, now, px, color.ink, t);
    screen();
    for (const q of [other, run]) if (q) this.broken(c, q, t, w, ht);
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

  // A force comes from its side and ends at the car, a moment goes around it. Drawn where the push began, and it stays there. Returns where words can go.
  push(c, f, p, px, col) {
    const big = Math.max(1, 40 * px), side = Math.sign(f.force), turn = Math.sign(f.moment), head = 0.16 * big;
    c.save(); c.translate(p.x, p.y); c.rotate(p.yaw); c.strokeStyle = c.fillStyle = col; c.lineWidth = 3 * px;
    const tip = (x, y, a) => { c.save(); c.translate(x, y); c.rotate(a); c.beginPath(); c.moveTo(head, 0); c.lineTo(-0.5 * head, 0.7 * head); c.lineTo(-0.5 * head, -0.7 * head); c.closePath(); c.fill(); c.restore(); };
    if (side) { const y0 = -side * 0.16, y1 = -side * (0.16 + big * (0.35 + 0.5 * Math.min(Math.abs(f.force) / 55, 1.5))); c.beginPath(); c.moveTo(0, y1); c.lineTo(0, y0 - side * head); c.stroke(); tip(0, y0 - side * head, (side * Math.PI) / 2); }
    if (turn) { const R = 0.45 * big, a = 1.1 + 0.9 * Math.min(Math.abs(f.moment) / 2.7, 1.5); c.beginPath(); c.arc(0, 0, R, -turn * a, turn * a, turn < 0); c.stroke(); tip(R * Math.cos(turn * a), R * Math.sin(turn * a), turn * (a + Math.PI / 2)); }
    c.restore();
    const away = side ? -side * (0.2 + 0.9 * big) : 0.75 * big;
    return [p.x - away * Math.sin(p.yaw), p.y + away * Math.cos(p.yaw)];
  }

  say(c, text, [X, Y], w, ht, quiet, bold = false, up = 12) {
    const z = this.zoom, x = w / 2 + (X - this.at[0]) * z, y = ht / 2 - (Y - this.at[1]) * z + 12 - up;
    c.font = `${bold ? 600 : 400} 12px system-ui`; c.textAlign = "left"; c.textBaseline = "middle"; c.lineJoin = "round";
    const long = c.measureText(text).width, q = x > w || x + 16 + long < w ? x + 12 : Math.max(x - 12 - long, 4); // on the other side if it does not fit
    c.lineWidth = 4; c.strokeStyle = color.surface; c.strokeText(text, q, y - 12); c.fillStyle = quiet ? color.ink2 : color.ink; c.fillText(text, q, y - 12);
  }

  // A ring where the first rule was broken, also if the run went on or even finished. A cross where a broken rule ended the run. Often that is one place.
  broken(c, q, t, w, ht) {
    const first = q.d.verdict.first_violation, end = q.done && t >= q.tEnd - 1e-6 && this.app.options.why[q.d.outcome], z = this.zoom, quiet = q !== this.app.run;
    if (!first || t < first.t - 1e-6) return;
    const at = (p) => [w / 2 + (p.x - this.at[0]) * z, ht / 2 - (p.y - this.at[1]) * z], a = q.pose(first.t), b = q.pose(q.tEnd), [x, y] = at(a), [u, v] = at(b), both = first.rule !== q.d.outcome;
    c.strokeStyle = color.critical; c.lineWidth = 2.5; c.beginPath(); c.arc(x, y, 8, 0, 7); c.stroke();
    if (end) { c.beginPath(); c.moveTo(u - 5, v - 5); c.lineTo(u + 5, v + 5); c.moveTo(u + 5, v - 5); c.lineTo(u - 5, v + 5); c.stroke(); }
    if (both) this.say(c, `First violation: ${first.text}`, [a.x, a.y], w, ht, quiet, true);
    if (end) this.say(c, `${both ? "End: " : ""}${both ? end : `${end[0].toUpperCase()}${end.slice(1)}`} at ${q.tEnd.toFixed(2)} s`, [b.x, b.y], w, ht, quiet, true, both && Math.abs(v - y) < 15 ? 12 + v - y + (v < y ? 16 : -16) : 12); // not on top of the other words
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
