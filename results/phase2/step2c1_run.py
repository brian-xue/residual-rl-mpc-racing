"""Drives the experiments of docs/phase2_step2c1.md, on the development tracks. Settings: configs/phase2_step2c1.yaml, controller: pilot/replan.py.

    PYTHONPATH=. uv run python results/phase2/step2c1_run.py tuning      # the designs that were compared, on other pushes than the frozen ones
    PYTHONPATH=. uv run python results/phase2/step2c1_run.py freeze      # writes benchmarks/phase2_step2c1/ (once), before anything below
    PYTHONPATH=. uv run python results/phase2/step2c1_run.py cases       # the 173 failed pushes and 134 safe neighbours of step 2C-0
    PYTHONPATH=. uv run python results/phase2/step2c1_run.py laps        # laps without a push, with the controller armed
    PYTHONPATH=. uv run python results/phase2/step2c1_run.py seconds     # how long planning takes, one process alone
    PYTHONPATH=. uv run python results/phase2/step2c1_run.py examples    # the runs of the figure
    PYTHONPATH=. uv run python results/phase2/step2c1_run.py every       # only if the criterion is met: every push at 10 and 12 m/s with the residual

Every drawn push is first driven again as it was, and the run stops if it does not end exactly as saved in step 2B-1.
"""

import argparse
import datetime
import json
import sys
import time

import numpy as np
import pandas as pd
import step2c0_run as old  # the frozen cases and their tools

from pilot import replan, telemetry
from pilot import recover as rc
from pilot.checkpoints import sha256
from pilot.closedloop import ROOT

C = replan.spec()
DIR, OUT = ROOT / "benchmarks/phase2_step2c1", old.HERE / "step2c1"
CODE = ("pilot/replan.py", "configs/phase2_step2c1.yaml", "results/phase2/step2c1_run.py")
IDS, MAIN = old.IDS, "every 50 ms"


# ------------------------------------------------------------------------------------------------ the rule
def good(d: pd.DataFrame) -> pd.Series:
    """A failed push is good if it is saved: safe and back to normal. A safe neighbour is good as long as it is still safe."""
    return d.saved.astype(bool).where(d.role == "failed", d.failure == "")


def verdict(d: pd.DataFrame) -> dict:
    """The criterion proposed in docs/phase2_decision_summary_2.md, with a friction that is believed 0.05 too low and 0.05 too high, each on its own."""
    r, rows = C["rules"], []
    d = d[d.arm == MAIN].assign(good=good)
    for e in r["errors"]:
        q = d[d.error == name_of(e)]
        f, s = q[q.role == "failed"], q[q.role == "safe"]
        if (len(f), len(s)) != (r["failed"], r["safe"]):
            raise ValueError(f"error {e:+g}: {len(f)} failed and {len(s)} safe cases instead of {r['failed']} and {r['safe']}")
        n, lost = int(f.good.sum()), int((~s.good).sum())
        rows.append(dict(error=e, saved=n, lost=lost, met=n >= r["saved_at_least"] and lost <= r["lost_at_most"]))
    return dict(met=all(x["met"] for x in rows), errors=rows)


def against_phase1(d: pd.DataFrame, phase1: pd.DataFrame) -> pd.DataFrame:
    """Per speed, kind of push, error and seed: failed pushes in percent before and now, and with today's Phase I on the same places. ``met``: at most
    ``phase1_points`` more than Phase I. A speed is back at today's robustness if all its rows are met."""
    same, rows = ["track", "corner", "place", "controller", "mu_scale", "kind", "level", "side"], []
    m = d.merge(phase1[[*same, "failure"]].rename(columns={"failure": "today"}), on=same, validate="many_to_one")
    for k, g in m.groupby(["speed", "kind", "error", "controller"]):
        now, today = 100 * (g.failure != "").mean(), 100 * (g.today != "").mean()
        rows.append(dict(zip(("speed", "kind", "error", "controller"), k)) | dict(pushes=len(g), before=100 * (g.before != "").mean(), now=now, phase1=today, met=now <= today + C["rules"]["phase1_points"] + 1e-9))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ pushes for choosing the design
def tuning_draw() -> pd.DataFrame:
    """Drawn by the rule of the frozen cases with another seed. The frozen cases, and what was tried before them, are left out."""
    was, frozen = old.C["subset"], pd.read_csv(old.DIR / "cases.csv", keep_default_na=False)
    old.C["subset"] = {**was, "seed": C["tuning"]["seed"], "tried": [*was["tried"], *map(list, frozen[IDS].itertuples(index=False, name=None))]}
    try:
        return old.draw(old.saved_pushes())
    finally:
        old.C["subset"] = was


def tasks_of(t: pd.DataFrame) -> list[dict]:
    """The rows of a table of cases as tasks, each with its one push and its saved row."""
    keys, d, tasks = set(t[IDS].itertuples(index=False, name=None)), old.saved_pushes(), {}
    d = d[(d.line == C["line"]) & (d.kind == "yaw")]
    for g in old.groups(C["line"], d[[k in keys for k in d[IDS].itertuples(index=False, name=None)]]):
        for e, row in zip(g["events"], g["saved"]):
            tasks[tuple(row[k] for k in IDS)] = {**g, "events": [e], "saved": [row]}
    return [{**tasks[tuple(getattr(r, k) for k in IDS)], "case": r.case, "role": r.role} for r in t.itertuples()]


# ------------------------------------------------------------------------------------------------ driving
def name_of(error: float) -> str:
    return f"{error:+g}" if error else "0"


def armed(friction: float, settings=None):
    """The controller of this step around any other one. The only place where it gets its friction."""
    return lambda inner: replan.Replanner(inner, friction, settings or C["planner"])


def measured(o, r) -> dict:
    """What is written down of one run. ``plans``: how many it made. ``first``, ``last``: when, in seconds after the push begins."""
    t = np.array([u[0] for u in o.used]) - r.k0 * rc.TS
    return dict(**old.result(o), plans=len(t), first=float(t[0]) if len(t) else None, last=float(t[-1]) if len(t) else None)


def _cases(task):
    r, = old.prepared(task)
    out = []
    for arm, error, friction, settings, lap in task["jobs"]:
        make = armed(friction, settings)
        o = replan.drive(r, make)
        row = dict(case=task["case"], role=task["role"], arm=arm, error=error, believed=friction, **measured(o, r))
        if lap:  # the rest of the lap, with the controller still armed
            row.update(whole_lap=None, lap_failure=None, lap_plans=None)
            if rc.saved(o.row) if task["role"] == "failed" else o.row["safe"]:
                ok, w = replan.finishes(r, make)
                row.update(whole_lap=ok, lap_failure=w.row["failure"], lap_plans=len(w.used))
        out.append(row)
    return out


def tuning(workers):
    t, z = tuning_draw(), C["tuning"]
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "tuning_cases.csv", index=False)
    s = {k: {**C["planner"], **z["first"], **v} for k, v in z["designs"].items()}
    tasks = [{**x, "jobs": [(k, name_of(e), x["mu_scale"] + e, v, False) for k, v in s.items() for e in z["errors"]]} for x in tasks_of(t)]
    old.save(old.flat(old.spread(_cases, tasks, C["line"], workers, "tuning")), "tuning", OUT)


def cases(workers):
    tasks = []
    for x in old.drawn():
        mu, p, z = x["mu_scale"], C["planner"], C["slower"]
        main = [(MAIN, name_of(e), mu + e, p, True) for e in C["errors"]]
        more = [(f"every {50 * h} ms", name_of(e), mu + e, {**p, "hold": h}, False) for h in z["hold"] for e in z["errors"]]
        tasks += [{**x, "jobs": main}, {**x, "jobs": more + [("one belief", f"always {m:g}", m, p, False) for m in C["one_belief"]]}]
    d = old.flat(old.spread(_cases, tasks, C["line"], workers, "cases"))
    old.save(d, "cases", OUT)
    v = verdict(d)
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps(v))


# ------------------------------------------------------------------------------------------------ laps without a push
def _laps(task):
    """From the first place of the track once round, without a push. Where the controller acts, the lap is also driven without it."""
    r = old.prepared(task, again=False)[0]
    r.case["events"] = [dict(force=0.0, moment=0.0, intervals=1)]
    ids, out = {k: old.key_of(r)[k] for k in ("line", "speed", "track", "controller", "mu_scale")}, []
    for e in C["rules"]["errors"]:
        o = replan.drive(r, armed(task["mu_scale"] + e), whole=True)
        was = replan.drive(r, whole=True) if o.used else o
        out.append(dict(**ids, error=name_of(e), plans=len(o.used), failure=o.row["failure"], failure_without=was.row["failure"], fail_m=o.row.get("fail_m"), fail_m_without=was.row.get("fail_m"),
                        seconds_more=(len(o.run.log) - len(was.run.log)) * rc.TS))
    return out


def laps(workers):
    d = old.saved_pushes()
    d = d[(d.line == C["line"]) & (d.kind == "yaw")]
    first = {}
    for g in old.groups(C["line"], d):
        first.setdefault((g["track"], g["plan"], g["controller"], g["mu_scale"]), {**g, "events": g["events"][:1], "saved": g["saved"][:1]})
    old.save(old.flat(old.spread(_laps, list(first.values()), C["line"], workers, "laps")), "laps", OUT)


# ------------------------------------------------------------------------------------------------ the runs of the figure
def _examples(task):
    r, = old.prepared(task)
    runs = {"as it was": replan.drive(r), **{name_of(e): replan.drive(r, armed(task["mu_scale"] + e)) for e in C["rules"]["errors"]}}
    logs = {**{k: (o.run.log, o.row["failure"]) for k, o in runs.items()}, "undisturbed": (r.twin.log, "")}
    keep = ["t", "x", "y", "yaw", "yaw_rate", "slip", "delta", "delta_cmd", "v"]
    return [row for k, (g, bad) in logs.items() for row in g[g.t >= r.k0 * rc.TS - 1e-9][keep].assign(t=lambda q: q.t - r.k0 * rc.TS, case=task["case"], run=k, failure=bad).to_dict("records")]


def examples(workers):
    d = pd.read_csv(OUT / "cases.csv.gz", keep_default_na=False).assign(saved=lambda q: q.saved.astype(str) == "True")
    n = d[(d.arm == MAIN) & d.error.isin([name_of(e) for e in C["rules"]["errors"]])].groupby("case").saved.sum()
    tasks = []
    for z in C["examples"]:
        who = "slip-rl" if z["family"] == "residual" else "slip-mpc"
        tasks.append(next(x for x in old.drawn(("failed",)) if x["controller"].startswith(who) and x["saved"][0]["speed"] == z["speed"] and n[x["case"]] == (len(C["rules"]["errors"]) if z["saved"] else 0)))
    old.save(old.flat(old.spread(_examples, tasks, C["line"], min(workers, len(tasks)), "examples")), "examples", OUT)


# ------------------------------------------------------------------------------------------------ every push at the speeds that matter
def _every(task):
    out = []
    for r in old.prepared(task, again=False):  # driven again in the audit of step 2C-0
        idle = None
        for e in C["every"]["errors"]:
            o = idle or replan.drive(r, armed(task["mu_scale"] + e))
            idle = o if not o.used else None  # it never acted, so what it believes makes no difference
            out.append(dict(**old.key_of(r), error=name_of(e), before=r.row["failure"], **measured(o, r)))
    return out


def every(workers):
    if not verdict(pd.read_csv(OUT / "cases.csv.gz", keep_default_na=False).assign(saved=lambda d: d.saved.astype(str) == "True"))["met"]:
        sys.exit("The criterion is not met: by the protocol this part is not driven.")
    z, d = C["every"], old.saved_pushes()
    d = d[(d.line == C["line"]) & (d.family == z["family"]) & d.speed.isin(z["speeds"]) & d.kind.isin(z["kinds"])]
    today = old.saved_pushes()
    today = today[(today.line == "L0") & (today.speed == 8.4) & (today.family == z["family"])]
    d = old.flat(old.spread(_every, old.groups(C["line"], d), C["line"], workers, "every push"))
    old.save(d, "every", OUT)
    print(against_phase1(d, today).round(1).to_string(index=False))


# ------------------------------------------------------------------------------------------------ computing time
class _Timed(replan.Replanner):
    def reset(self, *a, **k):
        super().reset(*a, **k)
        self.steps = []

    def act(self, obs):
        t0, n = time.perf_counter(), len(self.used)
        c = super().act(obs)
        self.steps.append((time.perf_counter() - t0, self.used[-1][2] if len(self.used) > n else 0.0))
        return c


def seconds(_):
    """One process, nothing else running: every control step of some drawn cases, the whole step and the planning in it."""
    z, tasks, out = C["seconds"], old.drawn()[::C["seconds"]["every_nth"]], []
    old._setup(C["line"], None)
    for x in tasks:
        r, = old.prepared(x)
        box = []

        def make(inner):
            box.append(_Timed(inner, x["mu_scale"] + z["error"], C["planner"]))
            return box[-1]

        replan.drive(r, make)
        out += [dict(case=x["case"], controller=x["controller"], step_ms=1e3 * a, plan_ms=1e3 * b) for a, b in box[-1].steps]
    d = pd.DataFrame(out)
    d = d.drop(d.index[d.plan_ms > 0][0])  # the very first plan also loads the compiled code
    old.save(d, "seconds", OUT)
    print(d.groupby(d.plan_ms > 0)[["step_ms", "plan_ms"]].describe(percentiles=[0.5, 0.95, 0.99]).round(1).T.to_string())


# ------------------------------------------------------------------------------------------------ what is fixed
def freeze(_):
    if (DIR / "manifest.json").exists():
        sys.exit(f"error: {DIR} exists. The experiment is fixed; a new version needs its own folder")
    if old.changed_code():
        sys.exit(f"error: changed since step 2C-0: {old.changed_code()}")
    t = pd.read_csv(OUT / "tuning_cases.csv", keep_default_na=False)
    DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(DIR / "tuning_cases.csv", index=False)
    was = json.loads((old.DIR / "manifest.json").read_text())
    files = dict.fromkeys([*CODE, "benchmarks/phase2_step2c1/tuning_cases.csv", "benchmarks/phase2_step2c0/manifest.json",
                           *(f if (ROOT / f).exists() else f"benchmarks/phase2_step2c0/{f}" for f in was["sha256"])])
    m = dict(name="phase2-step2c1", created=datetime.date.today().isoformat(), git=telemetry._git(), settings=C, cases="benchmarks/phase2_step2c0/cases.csv",
             sha256={f: sha256(ROOT / f) for f in files}, versions=telemetry.versions())
    (DIR / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    print(f"frozen: {len(m['sha256'])} files")


def changed_code() -> list[str]:
    m = json.loads((DIR / "manifest.json").read_text())
    return [f for f, h in m["sha256"].items() if sha256(ROOT / f) != h]


PARTS = dict(tuning=tuning, freeze=freeze, cases=cases, laps=laps, seconds=seconds, examples=examples, every=every)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    if a.part not in ("tuning", "freeze"):
        if not (DIR / "manifest.json").exists():
            sys.exit("error: freeze the experiment first")
        if new := changed_code():
            sys.exit(f"error: changed since it was frozen: {', '.join(new)}")
    PARTS[a.part](a.workers)
    print(f"{a.part}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
