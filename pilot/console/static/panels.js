// Everything made of words and numbers: the run list, the four views below the map, the forms and the list of failures.

import { $, badge, count, full, h, icon, mark, num, toast } from "./dom.js";
import { flagIcon } from "./plots.js";
import { get, post, Run } from "./store.js";
import { pushed } from "./track.js";

const DEG = 180 / Math.PI, TS = 0.05; // [s] one control interval

// What may be said about a run is decided by the server, with the rules of the benchmarks (pilot.session.verdict). Here it only gets an icon.
export const outcome = (run) => [run.d.verdict.level, run.d.verdict.text];
const early = (run) => { const f = run.d.verdict.first_violation; return f && f.rule !== run.d.outcome ? f : null; }; // the first broken rule, if it is not what ended the run
const LEVELS = [["completed", "Completed"], ["safe", "Safe"], ["qualifying", "Qualifying"]], SAID = new Map([[true, ["good", "yes"]], [false, ["critical", "no"]], [null, ["none", "not known or not asked"]]]);
const levels = (v) => h("span", { class: "badge levels" }, LEVELS.map(([k, name]) => { const [kind, word] = SAID.get(v[k]); return h("span", { class: kind, title: `${name}: ${v.why[k]}`, "aria-label": `${name}: ${word}, ${v.why[k]}` }, icon(kind), name); }));

// ------------------------------------------------------------------------------------------------ run list and header
export function runList(app) {
  const items = [...app.runs.values()].map((r) => {
    const [kind, text] = outcome(r), first = early(r), now = r === app.run;
    return h("li", { "aria-current": now ? "true" : null },
      h("button", { type: "button", onclick: () => app.select(r.id) }, `${r.id}. ${r.d.name}`, h("div", { class: `sub ${kind}` }, icon(kind), text), first && h("div", { class: "sub critical" }, icon("critical"), `First violation: ${first.text}`), r.d.parent && h("div", { class: "sub" }, icon("branch"), `from run ${r.d.parent}`)),
      h("button", { type: "button", class: "plain", title: "Remove this run", "aria-label": `Remove run ${r.id}`, onclick: () => app.drop(r.id) }, icon("critical")));
  });
  $("#runs").replaceChildren(...items);
  $("#no-runs").hidden = items.length > 0;
}

export function header(app) {
  const { run } = app, out = [];
  $("#name").textContent = run ? `${run.id}. ${run.d.parent ? `${run.d.name} (${run.d.label})` : run.d.source ? `${run.d.label}, ${run.d.source.text}` : run.d.label}` : "No run yet";
  $("#name").title = $("#name").textContent;
  if (run) {
    const [kind, text] = outcome(run), first = early(run);
    out.push(badge(kind, first ? `${text} · first violation at ${num(first.t)} s` : text, first && `First violation: ${first.text}`), levels(run.d.verdict));
    const rep = run.found("reproduced"), checked = run.found("checked"), { same } = run.d; // the first two are gone as soon as the run has gone on
    if (rep) out.push(badge(...saved(rep), rep.text));
    if (same && !same.identical) out.push(badge("critical", "Not a branch: differs before the change", where(same.first)));
    if (checked) out.push(checked.identical ? badge("good", `Rerun: exact trajectory${run.d.done ? "" : ` up to ${num(run.tEnd)} s`}`, `${count(total(checked))} numbers are the same to the last bit`) : badge("critical", "Rerun: not reproduced", where(checked.first)));
  }
  $("#badges").replaceChildren(...out);
  $("#again").disabled = !run?.n || run.busy;
  $("#save").disabled = !run?.n;
  document.title = run ? `${outcome(run)[1]} · ${run.d.setup.track} · Control console` : "Control console";
}

// How much of the saved run came out again. The server decides that (pilot.session.cases.judge): only a trajectory that was saved and compared can be exact.
const saved = (rep) => ({ exact: ["good", "Saved run: exact trajectory"], endpoint: ["note", "Saved run: endpoint only"], failed: ["critical", "Saved run: not reproduced"] })[rep.level];
const total = (c) => Object.values(c.numbers).reduce((a, b) => a + b, 0);
const where = (f) => `first difference at ${num(f.t)} s (control step ${f.step}), ${f.group}: ${f.name}, ${full(f.a)} and ${full(f.b)}`;

// ------------------------------------------------------------------------------------------------ what is shown below the map
export class Pane {
  constructor(app) {
    Object.assign(this, { app, tab: "now", el: $("#pane"), last: 0, seen: "", asking: false });
    for (const b of document.querySelectorAll("#tabs button")) {
      b.addEventListener("click", () => this.show(b.dataset.tab));
      b.addEventListener("keydown", (e) => {
        const all = [...document.querySelectorAll("#tabs button")], i = all.indexOf(b) + ({ ArrowRight: 1, ArrowLeft: -1 }[e.key] ?? 0);
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); const n = all[(i + all.length) % all.length]; n.focus(); this.show(n.dataset.tab); }
      });
    }
    this.show("now");
  }

  show(tab) {
    this.tab = tab;
    for (const b of document.querySelectorAll("#tabs button")) { b.setAttribute("aria-selected", String(b.dataset.tab === tab)); b.tabIndex = b.dataset.tab === tab ? 0 : -1; }
    this.parts = null; this.last = 0; this.seen = "";
    this.el.replaceChildren();
    this.app.draw();
  }

  draw(now) {
    const { run } = this.app;
    if (!run || !run.fine.t.length) { this.parts = null; this.el.replaceChildren(h("p", { class: "quiet" }, "Load a saved failure on the left, or start a run of your own.")); return; }
    if (this.tab !== "now" && this.app.play && now - this.last < 200) return this.app.later();
    this.last = now;
    this[this.tab](run, this.app.other, this.app.t);
  }

  // ------------------------------------------------------------ now
  build() {
    const tile = (label, sub) => { const p = { big: h("span"), unit: h("small"), sub: h("div", { class: "sub" }), meter: sub === "meter" && h("i") }; p.el = h("div", { class: "tile" }, h("div", { class: "label" }, label), h("div", { class: "big" }, p.big, " ", p.unit), p.meter && (p.box = h("div", { class: "meter" }, p.meter)), p.sub); return p; };
    const line = (role, label) => { const p = { v: h("span"), i: h("i", { class: role }), name: h("span", {}, label) }; p.el = h("div", { class: "line" }, h("span", { class: "key" }, mark(role), p.name), p.v, h("div", { class: "beam" }, p.i)); return p; };
    const P = this.parts = {
      v: tile("Speed"), e_y: tile("Lateral error"), e_psi: tile("Heading error"), slip: tile("Sideslip"), yaw_rate: tile("Yaw rate"), way: tile("Driven"), front: tile("Front tires", "meter"), rear: tile("Rear tires", "meter"), push: tile("Push from outside"),
      s_mpc: line("mpc", "MPC"), s_res: line("res", "RL residual"), s_hand: line("", "By branch"), s_cmd: line("cmd", "Applied"), s_car: line("", "Wheels"), a_mpc: line("mpc", "MPC"), a_hand: line("", "By branch"), a_cmd: line("cmd", "Applied"), a_car: line("", "Car"),
      solver: h("div", { class: "say" }), flags: h("div", { class: "flags" }),
    };
    this.el.replaceChildren(h("div", { class: "now" },
      h("div", { class: "tiles" }, [P.v, P.e_y, P.e_psi, P.slip, P.yaw_rate, P.way, P.front, P.rear, P.push].map((p) => p.el)),
      h("div", { class: "chains" }, h("div", { class: "chain" }, h("h3", {}, "Steering [rad], left is +"), [P.s_mpc, P.s_res, P.s_hand, P.s_cmd, P.s_car].map((p) => p.el)), h("div", { class: "chain" }, h("h3", {}, "Acceleration [m/s²]"), [P.a_mpc, P.a_hand, P.a_cmd, P.a_car].map((p) => p.el))),
      h("h3", {}, "Solver"), P.solver, h("h3", {}, "Limits in this control step"), P.flags));
  }

  now(run, _, t) {
    if (!this.parts) this.build();
    const P = this.parts, L = run.d.limits, at = (n) => run.at(n, t), cmd = (n) => run.cmd(n, t), over = run.done && t >= run.tEnd - 1e-9;
    const put = (p, big, unit, sub) => { p.big.textContent = big; p.unit.textContent = unit; p.sub.textContent = sub; };
    put(P.v, num(at("v")), "m/s", `planned ${num(cmd("v_plan"))}`);
    put(P.e_y, num(at("e_y"), 3), "m", `limit ±${L.e_y}`);
    put(P.e_psi, num(cmd("e_psi"), 3), "rad", `${num(cmd("e_psi") * DEG, 1)}°`);
    put(P.slip, num(at("slip"), 3), "rad", `${num(at("slip") * DEG, 1)}°`);
    put(P.yaw_rate, num(at("yaw_rate")), "rad/s", `${num(at("yaw_rate") * DEG, 0)}°/s`);
    put(P.way, num(over || !run.n ? run.d.end.progress : cmd("progress"), 1), "m", `of ${num(run.d.goal, 0)} m`);
    for (const [p, k] of [[P.front, "front"], [P.rear, "rear"]]) {
      const use = at(`tire_use_${k}`), slides = at(`slide_${k}`) > 1;
      put(p, use == null ? "–" : num(100 * use, 0), "% of grip", "");
      p.sub.replaceChildren(...(slides ? [icon("critical", "critical"), " slides"] : [`slip angle ${num(at(`alpha_${k}`), 3)}`]));
      p.meter.style.width = `${Math.min(100 * (use ?? 0), 100)}%`; p.box.classList.toggle("over", slides);
    }
    P.push.el.hidden = !run.d.pushed;
    const k0 = run.step(t), next = run.pushes.find((f) => f.to > k0), past = run.pushes.findLast((f) => f.to <= k0);
    if (run.d.pushed) put(P.push, next && next.from <= k0 && !over ? pushed(next) : "none", "", next && next.from > k0 ? `${pushed(next)} at ${num(next.from * run.ts)} s` : past ? `${pushed(past)} at ${num(past.from * run.ts)} s` : next ? `until ${num(next.to * run.ts)} s` : "");
    const beam = (p, v, top, d) => { p.v.textContent = num(v, d); const w = Math.min(Math.abs(v ?? 0) / top, 1) * 50; p.i.style.width = `${w}%`; p.i.style.left = v < 0 ? `${50 - w}%` : "50%"; }; // left of the middle: negative
    const res = cmd("delta_res"), asked = cmd("delta_policy"), hand = cmd("delta_req") - cmd("delta_mpc") - res, more = cmd("accel_cmd") - cmd("a_mpc");
    beam(P.s_mpc, cmd("delta_mpc"), L.steer, 3); beam(P.s_res, res, L.steer, 3); beam(P.s_hand, hand, L.steer, 3); beam(P.s_cmd, cmd("delta_cmd"), L.steer, 3); beam(P.s_car, at("delta"), L.steer, 3);
    beam(P.a_mpc, cmd("a_mpc"), L.accel, 2); beam(P.a_hand, more, L.accel, 2); beam(P.a_cmd, cmd("accel_cmd"), L.accel, 2); beam(P.a_car, at("accel_applied"), L.accel, 2);
    P.s_res.name.textContent = asked != null && Math.abs(asked - res) > 1e-9 ? `RL (asked ${num(asked, 3)})` : "RL residual";
    P.s_hand.el.hidden = !(Math.abs(hand) > 4e-6); P.a_hand.el.hidden = !(Math.abs(more) > 4e-6); // the numbers on the page have 6 digits after the point
    if (!run.n) { P.solver.replaceChildren(h("span", { class: "quiet" }, "not asked yet")); P.flags.replaceChildren(); return; }
    const k = run.kAt(t), ok = run.col.solver_ok[k], exact = run.status[k] !== "solved inaccurate";
    P.solver.replaceChildren(icon(ok ? (exact ? "good" : "warning") : "critical", ok ? (exact ? "good" : "warning") : "critical"), h("span", {}, ok ? (exact ? "Solved" : "Solved, less accurately") : `Failed (${run.status[k]}): the last command is repeated`),
      h("span", { class: "quiet" }, `${num(run.col.solve_ms[k], 1)} ms, with the policy ${num(run.col.act_ms[k], 1)} ms of ${num(L.interval_ms, 0)} ms · ${num(run.col.solver_iterations[k], 0)} iterations · slip over its limit in the plan: ${run.col.slack_step[k] ? `${num(run.col.slack_max[k], 4)} rad at step ${run.col.slack_step[k]} of 20` : "none"}`));
    const on = run.flags[k].map((c) => Run.flags[c]);
    P.flags.replaceChildren(...(on.length ? on.map((f) => h("span", { class: "badge", title: f.meaning }, flagIcon(f), f.label)) : [h("span", { class: "quiet" }, "none reached")]));
  }

  // ------------------------------------------------------------ compare
  compare(run, other, t) {
    const { app } = this, rep = run.found("reproduced"), checked = run.found("checked"), key_ = `${run.id} ${run.n} ${other?.id} ${other?.n} ${!!run.whole} ${!!rep} ${!!checked} ${!!run.d.same} ${app.runs.size} ${num(t)}`;
    if (key_ === this.seen) return;
    this.seen = key_;
    if (this.el.contains(document.activeElement) && document.activeElement.tagName === "SELECT") return; // do not take the list away while it is open
    const like = [...app.runs.values()].filter((r) => r !== run && r.d.setup.track === run.d.setup.track && r.d.setup.direction === run.d.setup.direction);
    const pick = h("select", { onchange: (e) => { e.target.blur(); app.against(e.target.value ? Number(e.target.value) : null); } }, h("option", { value: "" }, like.length ? "no other run" : "no other run on this track"), like.map((r) => h("option", { value: r.id, selected: r === other }, `${r.id}. ${r.d.name}`)));
    const steps = (r, code) => r.flags.reduce((n, f) => n + f.includes(code), 0), top = (a) => (a ?? []).reduce((m, x) => Math.max(m, Math.abs(x ?? 0)), 0), median = (a) => (a?.length ? [...a].sort((p, q) => p - q)[a.length >> 1] : null);
    const rows = [
      ["Decision", (r) => r.d.change || (r.d.changes.length ? "changed" : "as set up")], ["Controller", (r) => (r.d.setup.seed == null ? "SlipMPC" : `SlipMPC + residual, seed ${r.d.setup.seed}`)], ["Outcome", (r) => r.d.verdict.text],
      ["First violation", (r) => { const f = r.d.verdict.first_violation; return !f ? (r.done ? "none" : "none so far") : !early(r) ? `${f.text}, which ended the run` : r.done ? `${f.text}, ${num(r.tEnd - f.t)} s before the end` : f.text; }],
      ...LEVELS.map(([k, name]) => [name, (r) => { const [kind, word] = SAID.get(r.d.verdict[k]); return h("span", { class: kind }, icon(kind), ` ${kind === "none" ? "" : `${word}: `}${r.d.verdict.why[k]}`); }]),
      ...([run, other].some((r) => r?.d.pushed) ? [["Pushed from outside", (r) => r.pushes.map((f) => `${pushed(f)}, ${num(f.from * r.ts)} to ${num(f.to * r.ts)} s`).join("; ") || "no"]] : []),
      ["Driven", (r) => `${num(r.d.end.progress, 1)} of ${num(r.d.goal, 1)} m`], ["Largest lateral error", (r) => `${num(r.d.max_ey, 3)} m`], ["Largest sideslip", (r) => `${num(r.d.max_slip, 3)} rad`], ["Largest residual applied", (r) => `${num(top(r.col.delta_res), 3)} rad`],
      ["Control steps with rear tires sliding", (r) => count(steps(r, "slide_rear"))], ["Control steps with front tires sliding", (r) => count(steps(r, "slide_front"))], ["Solver failures", (r) => count(steps(r, "solver_failed"))], ["Controller time, median", (r) => `${num(median(r.col.act_ms), 1)} ms`],
    ];
    const say = [], { same } = run.d;
    const parent = run.d.parent && `run ${run.d.parent}`;
    if (same) say.push(same.identical ? h("p", { class: "say" }, icon("good", "good"), `Up to the branch at ${num(run.d.at * run.ts)} s this is ${parent} to the last bit: ${count(same.steps)} control steps, ${count(same.physics_steps)} physics steps, ${count(total(same))} numbers of car, actuators, MPC, solver and policy.`) : h("p", { class: "say" }, icon("critical", "critical"), `This is not a branch of ${parent}: ${where(same.first)}.`));
    if (run.whole) say.push(run.whole.identical ? h("p", { class: "say" }, icon("good", "good"), `The whole run is the same as ${parent} to the last bit: ${count(run.whole.steps)} control steps, ${count(total(run.whole))} numbers, and the same end.`) : h("p", { class: "say" }, icon("note", "note"), `Against ${parent}, ${where(run.whole.first)}.`));
    if (checked) say.push(h("p", { class: "say" }, icon(checked.identical ? "good" : "critical", checked.identical ? "good" : "critical"), checked.identical ? `Driven again from its start, all ${count(checked.steps)} control steps are the same to the last bit (${count(total(checked))} numbers).` : `Driven again it is different: ${where(checked.first)}.`));
    if (rep) say.push(h("p", { class: "say" }, icon(saved(rep)[0], saved(rep)[0]), `Against the saved run: ${rep.text}.`));
    if (other && t <= Math.min(run.tEnd, other.tEnd)) { const a = run.pose(t), b = other.pose(t); say.push(h("p", { class: "say quiet" }, `At ${num(t)} s the two cars are ${num(Math.hypot(a.x - b.x, a.y - b.y), 3)} m apart, the speeds differ by ${num(a.v - b.v)} m/s.`)); }
    this.el.replaceChildren(h("p", { class: "say" }, h("label", {}, "Compare with ", pick)), ...say,
      h("table", {}, h("thead", {}, h("tr", {}, h("th", {}), h("th", {}, `Run ${run.id}`), other && h("th", {}, `Run ${other.id}`))), h("tbody", {}, rows.map(([name, f]) => h("tr", {}, h("td", { class: "quiet" }, name), h("td", {}, f(run)), other && h("td", {}, f(other)))))));
  }

  // ------------------------------------------------------------ internal state
  // What everything remembers at a control instant. Asked from the server, because the page does not keep it.
  async inside(run, other, t) {
    const k = run.step(t), both = other && k <= other.n ? other : null, seen = `${run.id} ${k} ${both?.id}`;
    if (seen === this.seen || this.asking) return;
    this.asking = true;
    try {
      const [a, b] = await Promise.all([run, both].map((r) => r && get(`/api/runs/${r.id}/inside?k=${k}`)));
      if (this.tab !== "inside") return;
      this.seen = seen;
      const rows = a.memory.filter((m) => m.size).flatMap((m) => {
        const o = b?.memory.find((x) => x.group === m.group), few = m.size <= 20;
        return [h("tr", { class: "group" }, h("th", { colSpan: b ? 4 : 3 }, m.group, h("span", { class: "quiet" }, ` · ${m.whose} · ${m.what}${few ? "" : ` · ${m.size} numbers, the first ${m.values.length}`}`))),
          ...m.values.map((v, i) => { const w = o?.values[i]; return h("tr", { class: b && v !== w ? "differs" : null }, h("td", { class: "quiet" }, m.names?.[i] ?? `[${i}]`), h("td", { class: "n" }, full(v)), b && h("td", { class: "n" }, full(w)), h("td", {}, b && v !== w ? "differs" : "")); })];
      });
      const seenBy = a.policy && h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Policy input"), h("th", { class: "n" }, "Value"), h("th", { class: "n" }, "In training from"), h("th", { class: "n" }, "to"), h("th", {}))), h("tbody", {}, a.policy.map((p) => h("tr", {}, h("td", {}, p.name), h("td", { class: "n" }, num(p.value, 4)), h("td", { class: "n" }, num(p.lo, 4)), h("td", { class: "n" }, num(p.hi, 4)), h("td", {}, p.outside && [icon("note", "note"), " outside"])))));
      this.el.replaceChildren(h("p", { class: "say" }, `Control step ${k}, ${num(a.t)} s: what is remembered before the controller decides. A branch from here starts with exactly these numbers.`),
        h("table", {}, h("thead", {}, h("tr", {}, h("th", {}), h("th", { class: "n" }, `Run ${run.id}`), b && h("th", { class: "n" }, `Run ${both.id}`), h("th", {}))), h("tbody", {}, rows)), seenBy ? h("div", {}, h("h3", {}, "What the policy sees"), seenBy) : null);
    } catch (e) { toast(e.message); this.seen = seen; } finally { this.asking = false; this.app.draw(); }
  }

  // ------------------------------------------------------------ all numbers
  table(run, other, t) {
    const { fields } = this.app.options, k = run.kAt(t), seen = `${run.id} ${run.n} ${k} ${other?.id} ${other?.n}`;
    if (seen === this.seen) return;
    this.seen = seen;
    if (!run.n) return this.el.replaceChildren(h("p", { class: "quiet" }, "Nothing has been driven yet."));
    const both = other && k < other.n, val = (r, n) => (typeof r.col[n][k] === "number" ? num(r.col[n][k], ["tires_in", "slack_step", "solver_ok", "solver_iterations"].includes(n) ? 0 : 6) : "–");
    const rows = Object.keys(run.col).map((n) => { const f = fields[n] ?? { unit: "", meaning: "" }, a = val(run, n), b = both ? val(other, n) : null; return h("tr", { class: both && a !== b ? "differs" : null }, h("td", {}, n), h("td", { class: "n" }, a), both && h("td", { class: "n" }, b), h("td", {}, f.unit), h("td", { class: "quiet" }, f.meaning)); });
    this.el.replaceChildren(h("p", { class: "say" }, `Control step ${k}, ${num(k * run.ts)} s: what was measured and decided then.`, both ? h("span", { class: "quiet" }, "Bold: the two runs differ.") : null),
      h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Name"), h("th", { class: "n" }, `Run ${run.id}`), both && h("th", { class: "n" }, `Run ${other.id}`), h("th", {}, "Unit"), h("th", {}, "Meaning"))), h("tbody", {}, rows)));
  }
}

// ------------------------------------------------------------------------------------------------ forms
const CHANGES = { // [name, words, first value or the whole change, for how many control steps at first]
  "Another decision": [["off", "RL residual off", { residual: 0 }], ["residual", "RL residual ×", 0.5], ["seed", "use the policy of seed"], ["steer_add", "add to steering [rad]", 0.05], ["steer", "set steering [rad]", 0],
    ["accel_add", "add to acceleration [m/s²]", -1], ["accel", "set acceleration [m/s²]", -2], ["speed", "planned speed ×", 0.9]],
  "Push from outside": [["force", "side force [N], left is +", 35, 2], ["moment", "yaw moment [N m], left turn is +", 2.2, 2], ["push", "pushes of the setup ×", 0]],
  "Check": [["none", "change nothing (is it the same?)", {}]],
};

export function branchForm(app) {
  const f = $("#branch"), { what, value, seed, steps } = f.elements;
  what.replaceChildren(...Object.entries(CHANGES).map(([label, list]) => h("optgroup", { label }, list.map(([k, words]) => h("option", { value: k }, words)))));
  seed.replaceChildren(...app.options.seeds.map((s) => h("option", { value: s.seed, disabled: !s.available }, `${s.seed}${s.available ? "" : " (no file)"}`)));
  const chosen = () => Object.values(CHANGES).flat().find(([k]) => k === what.value);
  let long = false; // how long was chosen by hand
  steps.addEventListener("change", () => { long = true; });
  const shape = () => {
    const [k, , v, n] = chosen(), range = app.options.changes[k];
    if (!long) steps.value = n ?? "";
    value.hidden = typeof v !== "number"; seed.hidden = k !== "seed"; steps.hidden = k === "none";
    value.required = !value.hidden;
    if (range) { [value.min, value.max] = range; value.value = v; }
  };
  let wish = what.value; // chosen by hand
  what.addEventListener("change", () => { wish = what.value; shape(); });
  app.choices = () => { // no residual, nothing to switch off; the same for the pushes of the setup
    const { run } = app, none = !!run && run.d.setup.seed == null && !run.d.changes.some((c) => c.seed != null), off = (k) => (none && ["off", "residual"].includes(k)) || (k === "push" && !run?.d.setup.pushes.length);
    for (const o of what.options) o.disabled = off(o.value);
    const now = !off(wish) ? wish : wish === "push" ? "force" : "seed";
    if (now !== what.value) { what.value = now; shape(); }
  };
  shape();
  f.addEventListener("submit", (e) => {
    e.preventDefault();
    const [k, , v] = chosen(), change = { at: app.run.step(app.t), ...(typeof v === "object" ? v : k === "seed" ? { seed: Number(seed.value) } : { [k]: Number(value.value) }) };
    if (steps.value && k !== "none") change.steps = Number(steps.value);
    app.branch(change);
  });
}

export function setupForm(app) {
  const o = app.options, f = $("#setup"), el = f.elements, by = {};
  for (const t of o.tracks) (by[t.used_for] ??= []).push(t);
  const fill = (name, list) => el[name].replaceChildren(...list);
  fill("track", Object.entries(by).map(([use, ts]) => h("optgroup", { label: use }, ts.map((t) => h("option", { value: t.name }, t.map ? t.name : `${t.name} (downloads its map)`)))));
  fill("direction", o.directions.map((d) => h("option", { value: d }, d)));
  fill("plan", o.plans.map((p) => h("option", { value: p.name, title: "top speed [m/s], largest acceleration and braking [m/s²]" }, `${p.v_cap} m/s, +${Number(p.a_acc.toFixed(2))}/−${Number(p.a_dec.toFixed(2))}`)));
  fill("mu", [...o.friction.map((m) => h("option", { value: m }, `${m}${m === 1 ? " (nominal)" : ""}`)), h("option", { value: "" }, "other…")]);
  fill("controller", [h("option", { value: "slip-rl" }, "SlipMPC + RL residual"), h("option", { value: "slip-mpc" }, "SlipMPC alone")]);
  fill("seed", o.seeds.map((s) => h("option", { value: s.seed, disabled: !s.available }, `${s.seed}${s.available ? "" : " (no file)"}`)));
  fill("start", [0, 1, 2].map((n) => h("option", { value: n }, `standard start ${n}`)));
  const lines = () => { const had = el.line.value, t = o.tracks.find((x) => x.name === el.track.value); fill("line", t.lines.map((l) => h("option", { value: l, title: o.lines[l] }, `${l}: ${o.lines[l]}`))); el.line.value = t.lines.includes(had) ? had : "L2"; };
  for (const k of ["force", "moment"]) [el[k].min, el[k].max] = o.changes[k];
  const pushes = () => Number(el.force.value) !== 0 || Number(el.moment.value) !== 0;
  const depend = () => {
    el.seed.disabled = el.controller.value !== "slip-rl"; el.mu_other.hidden = el.mu.value !== ""; el.start.disabled = el.start_s.value !== "";
    for (const k of ["push_at", "push_unit", "push_for", "until_normal"]) el[k].disabled = !pushes();
    el.push_at.step = el.push_unit.value === "s" ? TS : "any";
  };
  el.track.addEventListener("change", lines);
  f.addEventListener("input", depend);
  for (const k of ["track", "direction", "plan", "controller", "start"]) el[k].value = o.setup[k];
  el.mu.value = o.setup.mu_scale;
  if (!o.seeds.some((s) => s.available)) el.controller.value = "slip-mpc"; else el.seed.value = o.seeds.find((s) => s.available).seed;
  lines(); el.line.value = o.setup.line; depend();
  const FREE = ["start_s", "ey0", "epsi0", "dv0", "duration", "goal_m"];
  app.fill = (run) => { // the settings of the run that is shown: change one, and start
    const s = run.d.setup, own = $("#own"), [push] = s.pushes;
    own.textContent = s.own_config ? "The run that is shown comes from a saved lap with a config of its own, which this form cannot describe." : s.pushes.length > 1 ? "The run that is shown is pushed more than once, which this form cannot describe." : "";
    own.hidden = !own.textContent;
    if (own.textContent) return;
    el.track.value = s.track; lines();
    for (const k of ["direction", "line", "plan", "controller", "start"]) el[k].value = s[k];
    if (s.seed != null) el.seed.value = s.seed;
    el.mu.value = o.friction.includes(s.mu_scale) ? s.mu_scale : ""; el.mu_other.value = s.mu_scale;
    for (const k of FREE) el[k].value = s[k] || (k === "start_s" && s[k] === 0) ? String(s[k]) : "";
    $("#where").open = FREE.some((k) => el[k].value !== "");
    el.force.value = push?.force || ""; el.moment.value = push?.moment || "";
    el.push_unit.value = push?.at_m != null ? "m" : "s"; el.push_at.value = push ? push.at_m ?? Number((push.at * TS).toFixed(2)) : ""; el.push_for.value = Number(((push?.steps ?? 2) * TS).toFixed(2)); el.until_normal.checked = s.until_normal;
    $("#push").open = !!push;
    depend();
  };
  f.addEventListener("submit", (e) => {
    e.preventDefault();
    const s = { track: el.track.value, direction: el.direction.value, line: el.line.value, plan: el.plan.value, mu_scale: Number(el.mu.value || el.mu_other.value), controller: el.controller.value, seed: el.controller.value === "slip-rl" ? Number(el.seed.value) : null, start: Number(el.start.value) };
    for (const k of FREE) if (el[k].value !== "") s[k] = Number(el[k].value);
    if (pushes()) {
      const at = Number(el.push_at.value), when = el.push_unit.value === "m" ? { at_m: at } : { at: Math.round(at / TS) };
      Object.assign(s, { pushes: [{ force: Number(el.force.value), moment: Number(el.moment.value), steps: Math.round(Number(el.push_for.value) / TS), ...when }], until_normal: el.until_normal.checked });
    }
    app.start({ setup: s });
  });
  $("#lap").addEventListener("submit", (e) => { e.preventDefault(); app.start({ lap: $("#lap").elements.lap.value.trim() }); });
  $("#lap").elements.lap.addEventListener("focus", async () => { try { $("#laps").replaceChildren(...(await get("/api/laps")).laps.map((l) => h("option", { value: l }))); } catch (x) { toast(x.message); } }, { once: true });
}

export function caseList(app) {
  const o = app.options, box = $("#cases"), can = (c) => !c.controller.includes(":") || o.seeds.some((s) => s.available && s.seed === Number(c.controller.split(":")[1]));
  $("#demo").replaceChildren(...o.demo.map((c) => h("button", { type: "button", disabled: !can(c), title: can(c) ? null : "needs a policy file that is not on this computer", onclick: () => app.start({ case: c.id }) }, c.title)));
  const COLS = [["Track", (c) => `${c.track}${c.direction === "reverse" ? " reverse" : ""}`], ["Run", (c) => o.kinds[c.kind]], ["Place", (c) => c.place], ["Push", (c) => c.push?.replace("-", "−") ?? "no"], ["Line", (c) => c.line], ["Speed profile", (c) => c.plan], ["Friction", (c) => c.mu_scale], ["Controller", (c) => (c.controller === "slip-mpc" ? "SlipMPC" : `residual, seed ${c.controller.split(":")[1]}`)], ["Failure", (c) => o.why[c.failure]]];
  let all = null;
  const shown = {}, body = h("tbody"), n = h("span", { class: "quiet" }), more = h("button", { type: "button", onclick: () => list(Infinity) });
  const list = (most = 200) => { // thousands of rows take a second to draw
    const rows = all.filter((c) => COLS.every(([name, f]) => !shown[name] || String(f(c)) === shown[name]));
    n.textContent = `${count(rows.length)} of ${count(all.length)}`;
    more.hidden = rows.length <= most; more.textContent = `Show all ${count(rows.length)}`;
    body.replaceChildren(...rows.slice(0, most).map((c) => h("tr", {}, COLS.map(([, f], i) => h("td", {}, i ? f(c) : h("button", { type: "button", disabled: !can(c), onclick: () => { box.close(); app.start({ case: c.id }); } }, f(c)))), h("td", { class: "n" }, `${num(c.time_s)} s`), h("td", { class: "n" }, `${num(c.progress_m, 1)} m`))));
  };
  $("#all-cases").addEventListener("click", async () => {
    box.showModal();
    if (all) return;
    try { all = (await get("/api/cases")).cases; } catch (e) { return toast(e.message); }
    $("#filters").replaceChildren(...COLS.filter(([name]) => name !== "Place").map(([name, f]) => h("label", {}, name, h("select", { onchange: (e) => { shown[name] = e.target.value; list(); } }, h("option", { value: "" }, "all"), [...new Set(all.map((c) => String(f(c))))].sort((a, b) => a.localeCompare(b, "en", { numeric: true })).map((v) => h("option", {}, v))))), n, more);
    $("#case-table").replaceChildren(h("thead", {}, h("tr", {}, COLS.map(([name]) => h("th", {}, name)), h("th", { class: "n" }, "Time"), h("th", { class: "n" }, "Driven"))), body);
    list();
  });
}

// ------------------------------------------------------------------------------------------------ experiments: a run and its branches in one file
export function experiments(app) {
  const f = $("#experiment"), { name } = f.elements, names = new Map(); // by the first run of a family
  const first = (r) => { while (app.runs.has(r.d.parent)) r = app.runs.get(r.d.parent); return r; };
  const when = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  let all = [], whole = false;
  const list = () => {
    $("#experiments").replaceChildren(...all.slice(0, whole ? Infinity : 4).map((x) => h("button", { type: "button", disabled: !!x.error, title: x.error ?? x.file, onclick: () => app.open(x.file) }, x.name, h("div", { class: "sub" }, x.error ?? `${x.runs} run${x.runs === 1 ? "" : "s"} · ${x.about} · ${when.format(new Date(x.created))}`))),
      ...(all.length > 4 && !whole ? [h("button", { type: "button", class: "plain", onclick: () => { whole = true; list(); } }, `All ${all.length} experiments…`)] : []));
  };
  const load = async () => { try { all = (await get("/api/experiments")).experiments; list(); } catch (e) { toast(e.message); } };
  app.naming = () => { // the name goes with the family that is shown
    const { run } = app, top = run && first(run);
    f.querySelector("button").disabled = !run;
    if (document.activeElement !== name) name.value = top ? names.get(top.id) ?? top.d.source?.name ?? "" : "";
  };
  name.addEventListener("input", () => { if (app.run) names.set(first(app.run).id, name.value); });
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const x = await post(`/api/runs/${app.run.id}/experiment`, { name: name.value });
      toast(`Saved ${x.runs.length === 1 ? "this run" : `${x.runs.length} runs`} to ${x.file}`, 9000);
      await load();
    } catch (x) { toast(x.message, 9000); }
  });
  load();
}
