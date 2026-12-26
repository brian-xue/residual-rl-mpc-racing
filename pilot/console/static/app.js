// The page: which run is shown, where the playhead is, and what is asked from the server. Drawing is in track.js and plots.js, words in panels.js.

import { $, clamp, color, icon, num, quiet, readColors, sheet, toast } from "./dom.js";
import { branchForm, caseList, experiments, header, Pane, runList, setupForm } from "./panels.js";
import { Plots } from "./plots.js";
import { get, post, remove, Run } from "./store.js";
import { TrackView } from "./track.js";

const CHUNK = 50; // control intervals per request: 2.5 s of driving, about 0.1 s of computing

const app = {
  options: null, runs: new Map(), tracks: new Map(), run: null, other: null, t: 0, play: 0, speed: 1, dirty: 0,
  draw() { this.dirty ||= 1; }, // something moved
  changed() { this.dirty = 2; }, // there are new curves, or another window
  later() { setTimeout(() => this.draw(), 100); },

  // ------------------------------------------------------------ runs
  add(d) { const r = new Run(d); this.runs.set(r.id, r); return r; },

  async sync() { // the server drops the oldest runs when there are too many
    const { runs } = await get("/api/runs"), ids = new Set(runs.map((d) => d.id));
    for (const id of [...this.runs.keys()]) if (!ids.has(id)) this.runs.delete(id);
    for (const d of runs) if (!this.runs.has(d.id)) this.add(d);
    if (this.other && !ids.has(this.other.id)) this.other = null;
  },

  async load(r) { // frames that the server has and the page does not, and the map
    if (r.n < r.d.steps) r.take(await get(`/api/runs/${r.id}/frames?first=${r.n}`));
    if (r.track) return;
    const { track, direction, line } = r.d.setup, key = JSON.stringify([track, direction, line]);
    r.track = this.tracks.get(key) ?? (await get(`/api/runs/${r.id}/track`));
    this.tracks.set(key, r.track);
  },

  async select(id, { t = null, other } = {}) {
    const r = this.runs.get(id);
    if (!r) return;
    await busy("Loading…", this.load(r));
    const near = this.run && this.run.d.setup.track === r.d.setup.track && this.run.d.setup.direction === r.d.setup.direction;
    this.pause();
    const old = this.other;
    this.run = r;
    this.other = null;
    this.fill(r);
    view.set(r.track);
    this.t = clamp(t ?? (near ? this.t : 0), 0, r.tEnd);
    plots.win = near ? plots.win : null;
    history.replaceState(null, "", `#${id}`);
    await this.against(other !== undefined ? other : r.d.parent && this.runs.has(r.d.parent) ? r.d.parent : near && old && old !== r ? old.id : null);
    this.refresh();
  },

  async against(id) {
    const o = id == null ? null : this.runs.get(id);
    if (o) await this.load(o);
    this.other = o && o !== this.run ? o : null;
    pane.seen = "";
    this.changed();
  },

  async start(what) {
    try {
      const r = this.add(await busy(what.case || what.lap ? "Driving the saved run again…" : "Preparing the run…", post("/api/runs", what)));
      await this.sync();
      closeSide();
      await this.select(r.id, { t: 0, other: null });
      if (what.setup) return;
      await drive(r, Infinity);
      const at = r.d.verdict.first_violation?.t, rep = r.found("reproduced");
      if (this.run === r) this.seek(at == null ? 0 : at - 2); // two seconds before the first rule is broken
      if (rep) toast(`Against the saved run: ${rep.text}.`, rep.level === "exact" ? 5000 : 12000);
    } catch (e) { toast(e.message, 9000); }
  },

  async open(file) { // a saved experiment. Every run is driven again to where it was saved, and compared there
    try {
      const x = await busy("Opening the experiment…", post("/api/experiments", { file })), runs = x.runs.map((d) => this.add(d));
      await this.sync();
      closeSide();
      await this.select(runs[0].id, { t: 0, other: null });
      for (const r of runs) { await drive(r, r.d.saved * r.ts); if (!r.found("reproduced")) await drive(r, Infinity); } // one that had ended is compared at its end, also if that is later now
      const n = runs.length, those = (level) => runs.filter((r) => (r.d.reproduced?.level ?? "failed") === level).map((r) => r.id), end = those("endpoint"), bad = those("failed");
      this.refresh();
      if (!end.length && !bad.length) toast(`Exactly the saved trajectory, to the last bit, in ${n === 1 ? "this run" : `all ${n} runs`}.`, 7000);
      else toast(`Exactly the saved trajectory: ${n - end.length - bad.length} of ${n} runs.${end.length ? ` Another trajectory with a similar end: run ${end.join(", ")}.` : ""}${bad.length ? ` Not reproduced: run ${bad.join(", ")}.` : ""} Compare says more.${x.changed.length ? ` Changed since: ${x.changed.join(", ")}.` : ""}`, 20000);
    } catch (e) { toast(e.message, 9000); }
  },

  async branch(change) {
    const from = this.run, t = change.at * from.ts;
    try {
      const d = await busy("Driving again up to the branch…", post(`/api/runs/${from.id}/branch`, change)), r = this.add(d);
      await this.sync();
      await this.select(r.id, { t, other: from.id });
      if (!d.same.identical) return toast("The branch is not the same as the run before the change. See Compare.", 15000);
      await drive(r, from.done ? Infinity : from.tEnd);
      if (r.done && from.done) { r.whole = await get(`/api/runs/${from.id}/compare?with=${r.id}`); pane.seen = ""; }
      if (this.run === r) pane.show("compare");
      this.refresh();
    } catch (e) { toast(e.message, 9000); }
  },

  async drop(id) {
    try { await remove(`/api/runs/${id}`); } catch { /* the server does not have it any more either */ }
    const was = this.run?.id === id;
    this.runs.delete(id);
    if (this.other?.id === id) this.other = null;
    if (was) { this.run = null; this.pause(); const next = [...this.runs.keys()].pop(); if (next) await this.select(next, { t: 0 }); else view.set(null); }
    this.refresh();
  },

  refresh() { runList(this); header(this); this.choices(); this.naming(); buttons(); this.changed(); },

  // ------------------------------------------------------------ time
  seek(t, drag = false) { if (!this.run) return; this.pause(); this.t = clamp(t, 0, this.run.tEnd); if (!drag) plots.keep(this.t); this.draw(); },
  pause() { if (this.play) { this.play = 0; buttons(); } },
  go(way) {
    if (!this.run) return;
    this.play = this.play === way ? 0 : way;
    if (this.play > 0 && this.run.done && this.t >= this.run.tEnd - 1e-6) this.t = 0; // from the end: once more
    buttons();
  },
  async step(way, fine = false) {
    const r = this.run;
    if (!r) return;
    this.pause();
    const unit = fine ? r.dt : r.ts, t = (way > 0 ? Math.floor(this.t / unit + 1e-4) + 1 : Math.ceil(this.t / unit - 1e-4) - 1) * unit;
    if (t > r.tEnd + 1e-6 && !r.done) await drive(r, t);
    this.seek(t);
  },
};

// Lets the server drive until ``until``, in pieces. One request at a time per run.
async function drive(r, until) {
  r.until = Math.max(r.until, until);
  if (r.driving) return r.driving;
  r.driving = (async () => {
    while (!r.done && r.tEnd < r.until - 1e-6 && app.runs.has(r.id)) {
      const steps = Math.min(CHUNK, Math.max(1, Math.ceil((r.until - r.tEnd) / r.ts - 1e-4)));
      r.take(await post(`/api/runs/${r.id}/advance`, { steps, first: r.n }));
      if (r === app.run || r === app.other) { app.changed(); buttons(); }
    }
    runList(app); header(app); buttons();
  })();
  try { await r.driving; } catch (e) { app.pause(); toast(e.message, 9000); } finally { r.driving = null; r.until = 0; app.changed(); buttons(); }
}

let waiting = 0;
async function busy(text, work) { // says so only if it takes long enough to notice
  const n = ++waiting, timer = setTimeout(() => { if (n === waiting) toast(text, 60000); }, 250);
  try { return await work; } finally { clearTimeout(timer); if (n === waiting) quiet(); }
}

// ------------------------------------------------------------------------------------------------ transport
function buttons() {
  const { run, play } = app, p = $("#play");
  p.replaceChildren(icon(play > 0 ? "pause" : "play")); p.setAttribute("aria-label", play > 0 ? "Pause" : "Play"); p.setAttribute("aria-pressed", String(play > 0));
  $("#reverse").setAttribute("aria-pressed", String(play < 0));
  for (const b of document.querySelectorAll("#bar .buttons button")) b.disabled = !run;
  const on = $("#run-on"), going = run?.driving && run.until === Infinity;
  on.disabled = !run || run.done; on.textContent = going ? "Stop" : run?.done ? "Driven to the end" : "Run to the end";
  $("#branch .main").disabled = !run;
}

function overview() { // the whole run: what was reached or broken, the first violation of a rule, the window of the plots, the playhead
  const { run, other, t } = app, c = $("#overview"), [g, w, ht] = sheet(c), [, end] = plots.all, x = (s) => (s / end) * w;
  g.fillStyle = color.raise; g.fillRect(0, 6, w, ht - 12);
  if (!run) return;
  g.fillStyle = color.axis; g.fillRect(0, 6, x(run.tEnd), ht - 12);
  const worst = (k) => { let m = 0; for (const l of run.levels) if (l[k] > m) m = l[k]; return m; };
  for (const [level, col, y0, y1] of [[2, "warning", ht / 2, ht - 6], [3, "critical", 6, ht - 6]]) {
    g.fillStyle = color[col];
    for (let k = 0; k < run.n; k++) if (worst(k) === level) g.fillRect(x(k * run.ts), y0, Math.max(x(run.ts), 1), y1 - y0);
  }
  g.fillStyle = color.ink;
  for (const { from } of run.pushes) { const q = x(from * run.ts); g.beginPath(); g.moveTo(q - 4, ht); g.lineTo(q + 4, ht); g.lineTo(q, ht - 7); g.closePath(); g.fill(); }
  if (other?.done) { g.fillStyle = color.ink2; g.fillRect(x(other.tEnd) - 1, 2, 2, ht - 4); }
  if (run.d.at != null) { g.strokeStyle = color.ink; g.setLineDash([2, 2]); g.beginPath(); g.moveTo(x(run.d.at * run.ts), 1); g.lineTo(x(run.d.at * run.ts), ht - 1); g.stroke(); g.setLineDash([]); }
  const first = run.d.verdict.first_violation;
  if (first) { const q = clamp(x(first.t), 4, w - 4); g.fillStyle = color.surface; g.fillRect(q - 2.5, 0, 5, ht); g.fillStyle = color.critical; g.fillRect(q - 1, 0, 2, ht); g.beginPath(); g.arc(q, 4, 4, 0, 7); g.fill(); }
  if (plots.win) { const [a, b] = plots.win; g.strokeStyle = color.ink; g.lineWidth = 1.5; g.strokeRect(x(a), 3, x(b) - x(a), ht - 6); }
  g.fillStyle = color.ink; g.fillRect(clamp(x(t) - 1, 0, w - 2), 0, 2, ht); g.beginPath(); g.arc(clamp(x(t), 5, w - 5), 5, 5, 0, 7); g.fill();
  c.setAttribute("aria-valuemin", 0); c.setAttribute("aria-valuemax", num(run.tEnd)); c.setAttribute("aria-valuenow", num(t)); c.setAttribute("aria-valuetext", `${num(t)} s of ${num(run.tEnd)} s`);
}

let last = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - last) / 1000, 0.1), { run, other } = app;
  last = now;
  if (app.play && run) {
    app.t = clamp(app.t + app.play * app.speed * dt, 0, run.tEnd);
    if (app.play > 0) for (const r of [run, other]) if (r && !r.done && !r.driving && r.tEnd < app.t + 1 + 2 * app.speed) drive(r, app.t + 2 + 4 * app.speed);
    if (app.play < 0 ? app.t <= 0 : run.done && app.t >= run.tEnd) app.pause();
    plots.keep(app.t);
    app.draw();
  }
  if (!app.dirty) return;
  const d = app.dirty;
  app.dirty = 0;
  view.draw();
  if (d > 1) plots.drawBase();
  plots.drawTop();
  overview();
  pane.draw(now);
  $("#clock").textContent = run ? `${num(app.t)} s of ${num(run.tEnd)} s · step ${run.step(app.t)}` : "";
  $("#branch .lead").replaceChildren(icon("branch"), run ? `At ${num(run.step(app.t) * run.ts)} s:` : "Branch:");
}

const closeSide = () => { $("#side").classList.remove("open"); $("#menu").setAttribute("aria-expanded", "false"); };

function wire() {
  for (const [id, name, act] of [["to-start", "start", () => app.seek(0)], ["reverse", "reverse", () => app.go(-1)], ["step-back", "back", (e) => app.step(-1, e.shiftKey)], ["play", "play", () => app.go(1)], ["step", "step", (e) => app.step(1, e.shiftKey)], ["to-end", "end", () => app.seek(Infinity)]]) {
    $(`#${id}`).append(icon(name));
    $(`#${id}`).addEventListener("click", act);
  }
  for (const b of document.querySelectorAll("[data-icon]")) b.append(icon(b.dataset.icon));
  $("#menu").append(icon("menu"));
  $("#menu").addEventListener("click", () => { const open = $("#side").classList.toggle("open"); $("#menu").setAttribute("aria-expanded", String(open)); });
  $("#speed").replaceChildren(...[0.1, 0.25, 0.5, 1, 2, 4].map((v) => new Option(`${v}×`, v, v === 1, v === 1)));
  $("#speed").addEventListener("change", (e) => { app.speed = Number(e.target.value); e.target.blur(); });
  $("#run-on").addEventListener("click", () => { const r = app.run; if (r.driving && r.until === Infinity) r.until = 0; else drive(r, Infinity); buttons(); });
  $("#keys").addEventListener("click", () => $("#help").showModal());
  const look = (follow) => { view.look(follow); $("#follow").setAttribute("aria-pressed", String(follow)); $("#whole").setAttribute("aria-pressed", String(!follow)); };
  $("#follow").addEventListener("click", () => look(true)); $("#whole").addEventListener("click", () => look(false));
  $("#closer").addEventListener("click", () => view.scale(1.4)); $("#wider").addEventListener("click", () => view.scale(1 / 1.4));
  $("#again").addEventListener("click", async () => {
    const r = app.run;
    try { r.d.checked = await busy("Driving the whole run again…", post(`/api/runs/${r.id}/verify`)); pane.show("compare"); app.refresh(); } catch (e) { toast(e.message, 9000); }
  });
  $("#save").addEventListener("click", async () => { try { const s = await post(`/api/runs/${app.run.id}/save`); toast(`Saved ${s.rows} control steps to ${s.file}`, 9000); } catch (e) { toast(e.message, 9000); } });

  const o = $("#overview"), at = (e) => { const b = o.getBoundingClientRect(); return clamp((e.clientX - b.left) / b.width, 0, 1) * plots.all[1]; };
  let drag = false;
  o.addEventListener("pointerdown", (e) => { drag = true; o.setPointerCapture(e.pointerId); app.seek(at(e)); });
  o.addEventListener("pointermove", (e) => { if (drag) app.seek(at(e)); });
  for (const n of ["pointerup", "pointercancel"]) o.addEventListener(n, () => { drag = false; });
  new ResizeObserver(() => app.draw()).observe(o);

  addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, select, textarea, dialog[open]")) return;
    const act = { " ": () => app.go(1), r: () => app.go(-1), ArrowRight: () => app.step(1, e.shiftKey), ArrowLeft: () => app.step(-1, e.shiftKey), Home: () => app.seek(0), End: () => app.seek(Infinity), b: () => $("#branch").elements.what.focus(), f: () => look(!view.follow), Escape: closeSide }[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (!act || (e.key === " " && e.target.closest("button, summary"))) return;
    e.preventDefault();
    act();
  });
  for (const q of ["(prefers-color-scheme: dark)", "(resolution: 1dppx)"]) matchMedia(q).addEventListener("change", () => { readColors(); app.changed(); });
}

readColors();
let view, plots, pane;
try {
  app.options = await get("/api/options");
  Run.flags = app.options.flags; Run.lanes = app.options.lanes;
  view = new TrackView($("#track"), $("#map-legend"), app);
  plots = new Plots($("#plots"), app);
  pane = new Pane(app);
  wire(); setupForm(app); branchForm(app); caseList(app); experiments(app);
  await app.sync();
  app.refresh();
  requestAnimationFrame(frame);
  const wanted = () => (location.hash.startsWith("#case=") ? app.start({ case: decodeURIComponent(location.hash.slice(6)) }) : null); // a link to a saved failure
  addEventListener("hashchange", wanted);
  if (!(await wanted())) { const r = app.runs.get(Number(location.hash.slice(1))) ?? [...app.runs.values()].pop(); if (r && !app.run) await app.select(r.id, { t: 0 }); }
} catch (e) { toast(e.message, 60000); throw e; }
export { app };
