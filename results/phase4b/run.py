"""How fast does the chance for an intervention go away after a push? Phase IV-B (docs/phase4b.md, configs/phase4b.yaml).

    PYTHONPATH=. uv run python results/phase4b/run.py sample                     # the cases and the freeze, writes benchmarks/phase4b/ (once)
    PYTHONPATH=. uv run python results/phase4b/run.py run [--parts dev val final] [--out results/phase4b]
    PYTHONPATH=. uv run python results/phase4b/run.py limits [--out results/phase4b]
    PYTHONPATH=. uv run python results/phase4b/run.py show val-pushes-3455       # one case with all its branches, in words

``run``: every push is driven again with seed 2 and branched 0, 50, 100, 150 and 200 ms after it begins, with the branches of Phase III through the code of
Phase IV-A. ``limits``: the same pushes with the tools of step 2C-0. From the same moments on a physical limit is lifted, or the best steering of any kind is
searched for on the true model of the car. Neither is something that a controller could do.

No controller decides here when to intervene, and nothing in Phases I to IV-A is changed.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import dataclasses  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from pilot import counterfactual as cf  # noqa: E402
from pilot import disturb, families, fastmpc, recover, telemetry  # noqa: E402
from pilot.checkpoints import manifest, sha256  # noqa: E402
from pilot.closedloop import ROOT  # noqa: E402
from pilot.session import Change, Session, branch, cases  # noqa: E402

HERE, DIR, PAGE = pathlib.Path(__file__).parent, ROOT / "benchmarks/phase4b", ROOT / "docs/phase4b.md"
C = yaml.safe_load((ROOT / "configs/phase4b.yaml").read_text())
BASE, DELAYS, TS = C["baseline"], C["delays_ms"], cf.TS
VARIANTS = {**C["changes"], **C["controls"]}
PLACE = ["set", "track", "direction", "corner", "place", "mu_scale"]  # what has the same undisturbed run
FROZEN = tuple(dict.fromkeys(("configs/phase4b.yaml", "results/phase4b/run.py", "results/phase4b/analysis.py", "benchmarks/phase4a/cases.csv", "pilot/recover.py", "pilot/families.py", "pilot/room.py", "pilot/session/cases.py", *cf.FROZEN,
                              *(f"{d}/pushes.csv.gz" for d in cf.spec()["sets"].values()))))


# ------------------------------------------------------------------------------------------------ the cases
def draw() -> pd.DataFrame:
    """The pushes. ``part``: "reused" from Phase IV-A with its ``weight``; "strong yaw": more of those that fail either way; "final": drawn here.

    ``weight_strong``: how many saved strong yaw pushes a case stands for once the additional ones are there, 0 for all other pushes."""
    rng, a, out = np.random.default_rng(C["sample"]["seed"]), cf.cases_table(), []
    a = a[(a.kind == "pushes") & (a.seed == BASE) & (a.weight > 0)].assign(part="reused")
    strong = lambda d: (d.push == "yaw") & (d.level == "strong")  # noqa: E731
    some = lambda d, n: d if len(d) <= n else d.iloc[np.sort(rng.choice(len(d), n, replace=False))]  # noqa: E731
    order = lambda d: d.sort_values("case", key=lambda x: x.str.rsplit("-", n=1).str[1].astype(int), kind="stable")  # noqa: E731
    a["weight_strong"] = a.weight.where(strong(a), 0.0)
    for where in ("dev", "val"):
        p = order(cf.pairs(cf.saved(where)))
        p = p[(p.kind == "pushes") & p.usable & (p.seed == BASE) & strong(p) & (p.category == "both fail")]
        more = some(p[~p.case.isin(a.case)], C["sample"]["strong_yaw"]).assign(part="strong yaw", weight=0.0)
        mine = (a.set == where) & a.case.isin(p.case)
        a.loc[mine, "weight_strong"] = more["weight_strong"] = len(p) / (int(mine.sum()) + len(more))
        out += [a[a.set == where], more]
    f = order(cf.saved("final"))
    f = f[(f.kind == "pushes") & (f.seed == BASE) & (f.twin_failure == "")]
    for _, g in f.groupby(["push", "level", "safe"]):
        x = some(g, C["sample"]["final"])
        x = x.assign(part="final", weight=len(g) / len(x), category="")
        out.append(x.assign(weight_strong=x.weight.where(strong(x), 0.0)))
    d = pd.concat(out, ignore_index=True)
    return d[["case", "part", *PLACE, "push", "level", "side", "category", "failure", "weight", "weight_strong"]].sort_values([*PLACE, "case"], ignore_index=True)


def protocol() -> str:
    """The protocol on the page: everything between the headings "Protocol" and "Results"."""
    text = PAGE.read_text()
    a, b = text.index("\n## Protocol\n"), text.find("\n## Results\n")
    return text[a:b if b > 0 else None].strip()


def write_sample():
    if (DIR / "protocol.json").exists():
        sys.exit(f"error: {DIR} exists. The cases are drawn once")
    DIR.mkdir(parents=True, exist_ok=True)
    d = draw()
    d.to_csv(DIR / "cases.csv", index=False)
    m = dict(name="phase4b", created=datetime.datetime.now().isoformat(timespec="seconds"), git=telemetry._git(), settings=C, protocol_sha256=hashlib.sha256(protocol().encode()).hexdigest(),
             sha256={"benchmarks/phase4b/cases.csv": sha256(DIR / "cases.csv"), **{f: sha256(ROOT / f) for f in FROZEN}}, checkpoints=[{k: e[k] for k in ("seed", "asset", "sha256")} for e in manifest()["checkpoints"]], versions=telemetry.versions())
    (DIR / "protocol.json").write_text(json.dumps(m, indent=1) + "\n")
    print(d.assign(failed=d.failure != "").groupby(["set", "part", "push", "level", "failed"]).agg(cases=("case", "size"), stands_for=("weight", "sum")), f"\n{len(d)} cases")


def changed() -> list[str]:
    """What differs from the freeze: settings, code, cases, saved runs, or the protocol on the page."""
    m = json.loads((DIR / "protocol.json").read_text())
    return [f for f, h in m["sha256"].items() if not (ROOT / f).exists() or sha256(ROOT / f) != h] + ["the protocol"] * (hashlib.sha256(protocol().encode()).hexdigest() != m["protocol_sha256"])


def cases_table() -> pd.DataFrame:
    return pd.read_csv(DIR / "cases.csv", keep_default_na=False, float_precision="round_trip")


# ------------------------------------------------------------------------------------------------ one push and its branches
def setup_of(r: dict):
    """What Phase II drove for this row of ``pilot.counterfactual.saved``, and the control step at which the push begins."""
    if r["set"] != "final":
        return cf.setup_of(r)
    c = cf.spec()["configuration"]
    s = cases.setup_of({**r, "line": c["line"], "plan": c["plan"]})
    return s, round((s.duration - disturb.spec()["window_s"]) / TS)


@functools.lru_cache(maxsize=2)
def _undisturbed(setup) -> Session:
    run = Session(setup)
    run.advance()
    return run


def felt(run: Session) -> pd.DataFrame:
    """What a controller could notice a push by, at every control instant, from what it has measured and planned up to then. It is not told of any push.

    rotation: yaw rate that does not belong to the line | rotation_step, slip_step: change of it and of the sideslip since the last instant |
    miss_yaw_rate_now, miss_slip_now: measured now, minus what the MPC had planned for now two instants ago, the last plan that reaches back to now"""
    fr, ref, rows = run.frames, run.track.ref, []
    rot = [f["yaw_rate"] - f["v"] * float(ref.kappa_at(f["s"])) for f in fr]
    for k, f in enumerate(fr):
        p = fr[k - 2]["plan"] if k > 1 else None
        plan = (lambda n: float(np.interp(f["t"], p["t"], p[n]))) if p else (lambda n: math.nan)  # noqa: B023
        rows.append(dict(k=k, rotation=rot[k], rotation_step=rot[k] - rot[k - 1] if k else 0.0, slip_step=f["slip"] - fr[k - 1]["slip"] if k else 0.0, miss_yaw_rate_now=f["yaw_rate"] - plan("yaw_rate"), miss_slip_now=f["slip"] - plan("slip")))
    return pd.DataFrame(rows)


def course(run: Session, first: int, last: int, seeds) -> pd.DataFrame:
    """The signals of Phase IV-A around the push, with ``felt``, and with what the tires do at the instant itself (``now_``, known to the simulator only)."""
    d = cf.series(run, first, last, seeds).merge(felt(run), on="k")
    names = ("alpha_front", "alpha_rear", "slide_front", "slide_rear", "tire_use_front", "tire_use_rear")
    return pd.concat([d, pd.DataFrame([{f"now_{n}": run.frames[k][n] for n in names} for k in d.k])], axis=1)


def same_at(a: Session, b: Session, k: int) -> bool:
    """Is everything that car, actuators, controller and policy remember at control instant ``k`` the same in both runs to the last bit, and what is decided there?"""
    x, y = a.memory[k], b.memory[k]
    return all(np.asarray(x[g], float).tobytes() == np.asarray(y[g], float).tobytes() for g in x if g != "pushes") and all(a.frames[k][n] == b.frames[k][n] for n in ("delta_cmd", "accel_cmd", "delta_res"))


def chain(base: Session, new: Session, k: int) -> dict:
    """From the changed command to the wheels to the car: the first 0.3 s after control step ``k`` in a branch, against the run that it comes from.

    command_gap: mean difference of the steering command in the first 0.1 s [rad] | wheels_ms: until the wheels stand differently at all | wheels_seen_ms: ... by
    ``wheels_rad`` | wheels_100: difference after 100 ms [rad] | turn_100: the same for the yaw rate [rad/s]. Empty if it does not come to that"""
    n = min(len(base.frames), len(new.frames), k + 6)
    a, b = ({x: np.concatenate([f["fine"][x][:-1] for f in r.frames[k:n]]) for x in ("t", "delta", "yaw_rate")} if n > k else {x: np.empty(0) for x in ("t", "delta", "yaw_rate")} for r in (base, new))
    m = min(len(a["t"]), len(b["t"]))
    d, turn = np.abs(a["delta"][:m] - b["delta"][:m]), np.abs(a["yaw_rate"][:m] - b["yaw_rate"][:m])
    after = lambda x: float(10 * i[0]) if len(i := np.flatnonzero(d > x)) else math.nan  # noqa: E731
    at = lambda x, i: float(x[i]) if len(x) > i else math.nan  # noqa: E731
    gap = [abs(base.frames[j]["delta_cmd"] - new.frames[j]["delta_cmd"]) for j in range(k, min(n, k + 2))]
    return dict(command_gap=float(np.mean(gap)) if gap else math.nan, wheels_ms=after(1e-9), wheels_seen_ms=after(C["wheels_rad"]), wheels_100=at(d, 10), turn_100=at(turn, 10))


def drive(case: dict, close=True):
    """One push: the run as it was, checked against its saved row, and its branches at every delay. Returns (one row per run, the course of the run and of
    the undisturbed one, all of ``felt`` in the undisturbed one, the runs)."""
    r = cf.row_of(case["case"])
    setup, k0 = setup_of(r)
    base, twin = Session(setup), _undisturbed(dataclasses.replace(setup, pushes=(), until_normal=False))
    base.advance()
    broken = base.first_violation["step"] if base.first_violation else math.inf
    rows, runs = [dict(delay_ms=-1, too_late=False, same_at_onset=same_at(base, twin, k0), off_by=cf.off_by(r, base, k0), **cf._row("original", "", k0, base, True, k0 * TS, None))], [base]
    for ms in DELAYS:
        k = k0 + round(ms / 1000 / TS)
        for name, what in VARIANTS.items():
            if k > min(len(base.frames), broken):  # a rule is broken before anything could be changed: not saved at this delay
                rows.append({**rows[0], "delay_ms": ms, "variant": name, "at": k, "too_late": True, "same_at_onset": None, "off_by": math.nan})
                continue
            new, same = branch(base, Change(at=k, **what))
            new.advance()
            rows.append(dict(delay_ms=ms, too_late=False, same_at_onset=None, off_by=math.nan, **cf._row(name, "", k, new, same["identical"], k0 * TS, None), **chain(base, new, k)))
            if not close:
                runs.append(new)
    log = pd.concat([course(base, k0 - 4, k0 + 9, cf.spec()["seeds"]).assign(run="original"), course(twin, k0 - 4, k0 + 9, ()).assign(run="undisturbed")])
    head = dict(case=case["case"])
    calm = felt(twin).assign(**{n: case[n] for n in PLACE})
    return [{**head, **{n: v for n, v in x.items() if n not in ("instant", "whole")}} for x in rows], log.assign(after=log.k - k0, **head), calm, runs


def _many(batch):
    return [drive(c)[:3] for c in batch]


def spread(fn, tasks: list, workers: int, label: str, setup=fastmpc.enable, args=()) -> list:
    """``fn(task)`` for every task in parallel, results in the order of the tasks."""
    got, t0 = {}, time.time()
    with ProcessPoolExecutor(min(workers, len(tasks)), initializer=setup, initargs=args) as ex:
        fs = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
        for n, f in enumerate(as_completed(fs), 1):
            if f.exception():
                ex.shutdown(wait=False, cancel_futures=True)
            got[fs[f]] = f.result()
            if n % max(1, len(tasks) // 20) == 0:
                print(f"  {label}: {n} of {len(tasks)} batches, {time.time() - t0:.0f} s", flush=True)
    return [got[i] for i in range(len(tasks))]


# ------------------------------------------------------------------------------------------------ what limits recovery (tools of step 2C-0)
def relaxed(r, what: str, first: int):
    """``pilot.recover.go(r, relax=what)``, but the limit is lifted ``first`` control intervals after the push begins, not with it."""

    class Later(recover.Relax):
        def __call__(self, sim):
            return self.push(sim) if round(sim.t / TS) < r.k0 + first else super().__call__(sim)

    with mock.patch.object(recover, "Relax", Later):
        return recover.go(r, relax=what)


def _lift(tracks):
    families.register(cf.spec()["configuration"]["line"], tracks)


def limit_tasks(d: pd.DataFrame) -> list[dict]:
    """One task per place, friction and set. The places are read here, on the Phase I line, before a worker puts the other line in its place."""
    c, out = cf.spec()["configuration"], []
    for (_, track, _, corner, place, mu), g in d.groupby(PLACE):
        p = cf._places(track)
        rows = [cf.row_of(x) for x in g.case]
        out.append(dict(case=dict(track=track, plan=families.plan_on(c["line"], c["plan"]), controller=f"slip-rl:{BASE}", mu_scale=float(mu), corner=corner, place=place, s=float(p[(p.corner == corner) & (p.place == place)].s.iloc[0])),
                        ids=list(g.case), rows=[{**x, "kind": x["push"]} for x in rows]))
    return out


def _limits(task) -> list[dict]:
    out = []
    ready = recover.prepare({**task["case"], "events": [{k: x[k] for k in ("kind", "level", "value", "side")} for x in task["rows"]]}, task["rows"])
    for i, r in zip(task["ids"], ready):
        for ms in DELAYS:
            first = round(ms / 1000 / TS)
            for what in C["limits"]:
                o = relaxed(r, what, first).row
                out.append(dict(case=i, what=what, delay_ms=ms, safe=o["safe"], saved=recover.saved(o), failure=o["failure"]))
            if not r.first.row["safe"]:
                s = recover.search(r, first=first, **C["search"])
                out.append(dict(case=i, what="search", delay_ms=ms, safe=bool(s.get("row", {}).get("safe", False)), saved=s["saved"], failure=s.get("row", {}).get("failure", ""), lengths_tried=s["tried"]))
        if recover.go(r).row != r.first.row:
            raise RuntimeError(f"{i}: a lifted limit has stayed lifted")
    return out


# ------------------------------------------------------------------------------------------------ command line
def _write(x: pd.DataFrame, path: pathlib.Path):
    x.to_csv(path, index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))


def main():
    ap = argparse.ArgumentParser(description="Phase IV-B: the same pushes with another decision 0 to 200 ms after they begin.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="draw the cases and freeze protocol, settings and code (once)")
    r, q = sub.add_parser("run", help="drive the cases and their branches"), sub.add_parser("limits", help="the same pushes with a physical limit lifted, and the search")
    r.add_argument("--parts", nargs="+", choices=("dev", "val", "final"), default=("dev", "val", "final"))
    for x in (r, q):
        x.add_argument("--out", type=pathlib.Path, default=HERE)
        x.add_argument("--workers", type=int, default=8)
    sub.add_parser("show", help="one case with its branches").add_argument("case")
    a = ap.parse_args()
    if a.cmd == "sample":
        return write_sample()
    d = cases_table()
    if a.cmd == "show":
        d = d[d.case == a.case]
        if d.empty:
            sys.exit(f"error: no case {a.case!r} in {DIR / 'cases.csv'}")
        for x in drive(d.iloc[0].to_dict())[0]:
            when, how = "as it was" if x["delay_ms"] < 0 else f"{x['delay_ms']} ms", "safe" if x["safe"] else f"NOT SAFE: {x['rule']}, {x['t_violation']:.2f} s after the push begins"
            print(f"{when:>9}  {x['variant']:8}  {how}{'  (before the change)' if x['too_late'] else ''}")
        return None
    if bad := changed():
        sys.exit("error: changed since the protocol was frozen: " + ", ".join(bad))
    a.out.mkdir(parents=True, exist_ok=True)
    parts = a.parts if a.cmd == "run" else ["limits"]
    if there := [p for p in parts if (a.out / f"{p}_run.json").exists()]:
        sys.exit(f"error: already driven: {', '.join(there)}")
    for part in parts:
        git, t0 = telemetry._git(), time.time()
        mine = d[d.set == part] if a.cmd == "run" else d[d.set != "final"]
        print(f"== {part}: {len(mine)} cases", flush=True)
        if a.cmd == "run":
            todo = mine.to_dict("records")
            got = [x for b in spread(_many, [todo[i:i + 3] for i in range(0, len(todo), 3)], a.workers, part) for x in b]
            runs = pd.DataFrame([x for g in got for x in g[0]])
            _write(runs, a.out / f"{part}_runs.csv.gz")
            _write(pd.concat([g[1] for g in got], ignore_index=True), a.out / f"{part}_course.csv.gz")
            _write(pd.concat([g[2] for g in got], ignore_index=True).drop_duplicates([*PLACE, "k"]), a.out / f"{part}_undisturbed.csv.gz")
            o = runs[runs.delay_ms < 0]
            info = dict(runs=int((~runs.too_late).sum()), too_late=int(runs.too_late.sum()), not_same_before_the_branch=int((~runs.same_before.astype(bool)).sum()), not_as_undisturbed_at_the_onset=int((~o.same_at_onset.astype(bool)).sum()), largest_difference_to_saved_row=float(o.off_by.max()))
        else:
            runs = pd.DataFrame([x for b in spread(_limits, limit_tasks(mine), a.workers, part, _lift, (sorted(mine.track.unique()),)) for x in b])
            _write(runs, a.out / "limits.csv.gz")
            info = dict(runs=int((runs.what != "search").sum()), searches=int((runs.what == "search").sum()))
        info = dict(part=part, git=git, protocol=sha256(DIR / "protocol.json"), cases=len(mine), **info, seconds=round(time.time() - t0), workers=a.workers, solver="pilot.fastmpc", finished=datetime.datetime.now().isoformat(timespec="seconds"))
        (a.out / f"{part}_run.json").write_text(json.dumps(info, indent=1) + "\n")
        print(info, flush=True)


if __name__ == "__main__":
    main()
