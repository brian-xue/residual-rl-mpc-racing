// The runs as the page knows them, and the server they come from. Nothing is computed here that the server has not computed: only looked up.

async function ask(method, path, body) {
  let r;
  try {
    r = await fetch(path, method === "GET" ? {} : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });
  } catch {
    throw new Error("the console's server does not answer. Is it still running?");
  }
  const x = await r.json();
  if (!r.ok) throw new Error(x.error);
  return x;
}
export const get = (path) => ask("GET", path);
export const post = (path, body) => ask("POST", path, body);
export const remove = (path) => ask("DELETE", path);

const LEVEL = { note: 1, limit: 2, broken: 3 };
const extend = (a, b) => { for (const x of b) a.push(x); };

export class Run {
  static flags = {}; // from the server: {code: {lane, level, label, meaning}}
  static lanes = [];

  constructor(d) {
    this.id = d.id;
    this.n = 0; // control intervals known here
    this.col = {}; // one value per control interval
    this.fine = {}; // one value per physics step, the last one is now
    for (const k of ["x", "y", "yaw", "delta", "v", "yaw_rate", "slip", "s", "e_y"]) this.fine[k] = [d.end[k]];
    this.fine.t = [d.end.t];
    this.plan = []; this.flags = []; this.status = []; this.outside = [];
    this.levels = Run.lanes.map(() => []); // worst level per lane and interval
    this.until = 0; // drive to this time
    this.whole = null; // comparison with the run it was branched from, over everything
    this.describe(d);
  }

  describe(d) {
    this.d = d;
    this.dt = d.dt; this.ts = d.ts;
    this.state(d);
  }

  state(s) {
    for (const k of ["done", "outcome", "verdict", "steps", "end", "max_ey", "max_slip", "same", "reproduced", "checked"]) this.d[k] = s[k];
    this.done = s.done && this.n >= s.steps;
  }

  take(f) {
    if (f.first !== this.n) throw new Error(`run ${this.id}: got interval ${f.first}, expected ${this.n}`);
    if (f.count) {
      if (!this.n) for (const k in this.fine) this.fine[k] = [null]; // the first point comes again
      for (const k in f.columns) extend(this.col[k] ??= [], f.columns[k]);
      for (const k in f.fine) { const a = this.fine[k] ??= [null]; a.pop(); extend(a, f.fine[k]); a.push(f.last[k]); }
      extend(this.plan, f.plan); extend(this.flags, f.flags); extend(this.status, f.status); extend(this.outside, f.outside);
      f.flags.forEach((codes, j) => {
        for (const l of this.levels) l[this.n + j] = 0;
        for (const c of codes) { const { lane, level } = Run.flags[c], l = this.levels[Run.lanes.indexOf(lane)]; l[this.n + j] = Math.max(l[this.n + j], LEVEL[level]); }
      });
      this.n += f.count;
    }
    this.state(f.state);
  }

  get tEnd() { return this.fine.t[this.fine.t.length - 1]; }
  get changed() { return this.d.changes.length > 0; }
  // "reproduced" or "checked", if it is about the run as it is shown. A result for fewer steps says nothing about a run that has gone on.
  found(name) { const r = this.d[name]; return r && r.driven === this.n ? r : null; }
  get pushes() { // what acted on the car from outside: [{ from, to, force, moment }], in control intervals
    const { push_force: F, push_moment: M } = this.col, all = this.pushed ??= [];
    for (let k = this.asked ?? 0; k < this.n; k++) {
      const last = all[all.length - 1];
      if (!F[k] && !M[k]) continue;
      if (last && last.to === k && last.force === F[k] && last.moment === M[k]) last.to = k + 1; else all.push({ from: k, to: k + 1, force: F[k], moment: M[k] });
    }
    this.asked = this.n;
    return all;
  }
  iAt(t) { return Math.max(Math.min(Math.floor(t / this.dt + 1e-4), this.fine.t.length - 1), 0); } // the physics step at or before t
  kAt(t) { return Math.max(Math.min(Math.floor(t / this.ts + 1e-4), this.n - 1), 0); } // the control interval that t is in
  step(t) { return Math.min(Math.floor(t / this.ts + 1e-4), this.n); } // the control instant at or before t; n is now
  at(name, t) { return this.fine[name] ? this.fine[name][this.iAt(t)] : null; }
  cmd(name, t) { return this.n ? this.col[name][this.kAt(t)] : null; }

  // For drawing only: the car between two physics steps, on a straight line.
  pose(t) {
    const f = this.fine, i = this.iAt(t), j = Math.min(i + 1, f.t.length - 1), w = j > i ? Math.min(Math.max((t - f.t[i]) / (f.t[j] - f.t[i]), 0), 1) : 0;
    const mix = (a) => a[i] + w * (a[j] - a[i]);
    let turn = f.yaw[j] - f.yaw[i];
    turn -= 2 * Math.PI * Math.round(turn / (2 * Math.PI));
    let ds = f.s[j] - f.s[i];
    ds -= this.d.length * Math.round(ds / this.d.length);
    return { i, x: mix(f.x), y: mix(f.y), yaw: f.yaw[i] + w * turn, delta: mix(f.delta), v: mix(f.v), slip: mix(f.slip), s: f.s[i] + w * ds };
  }
}
