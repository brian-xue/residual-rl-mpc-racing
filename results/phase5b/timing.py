"""How fast is it? The measurements of docs/phase5b.md. Plan: configs/phase5b.yaml, "timing".

    PYTHONPATH=. uv run python results/phase5b/timing.py notes --out runs/phase5b          # what the solvers do in every step of these runs. Not timed, several processes, a minute
    PYTHONPATH=. uv run python results/phase5b/timing.py run --out runs/phase5b            # the measurements, one process after the other: about an hour
    PYTHONPATH=. uv run python results/phase5b/timing.py run --parts laps hard ...         # some parts: laps stages hard paced cold first_ever
    PYTHONPATH=. uv run python results/phase5b/timing.py run --try --out runs/try5b        # a few minutes, to find mistakes. No results

Laps, pushes, clock, quiet rule and statistics are those of the performance baseline and of Phase V-A, which are imported and not changed. Every measurement is a
fresh process, and only one runs at a time. Leave the computer alone meanwhile.

The timed runs carry no marks and no notes. Which steps were solved without limits, and OSQP's iterations, come from ``notes``: the same runs once more, and the
digest of every run has to be the same.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402

measure5a = V.load("phase5a_measure", "results/phase5a/measure.py")
base, T = measure5a.base, V.C["timing"]
clock, ticks = base.clock, base.ticks
PARTS = ("laps", "stages", "hard", "paced", "cold", "first_ever")
ID = ["part", "backend", "residual", "round"]


# ---------------------------------------------------------------------------------------------------------- marks for the new code
def marks():
    """results/performance/marks.py, which is frozen, with the functions of ``pilot.optin`` and two stages more. Only in the memory of this process."""
    m = V.load("performance_marks", "results/performance/marks.py")
    if "mpc/attempt" in m.STAGES:
        return m
    from pilot import optin

    m.STAGES.update({"mpc/attempt": "attempt without limits, with its checks", "mpc/start": "where OSQP begins"})
    m.NAMES[:] = [*m.STAGES, *m.DEEP]
    m.ID.clear()
    m.ID.update({n: i for i, n in enumerate(m.NAMES)})
    X = optin.OptInSlipMPC
    m.TABLE["stages"].update({
        (X, "solve"): [("x0 = np.array([e_y", "mpc/state"), ("if tau > 0:", "mpc/delay"), ("qp = self.stages(", "mpc/warm"), ("if found is None:", "mpc/result")],
        (X, "stages"): [("pos = s0 + Ts", "mpc/preview"), ("Phi, Gam, wv = ", "mpc/dynamics"), ("a_up = self.a_max", "mpc/vectors")],
        (X, "sparse"): [("N, nz, w, p = ", "mpc/vectors"), ("if self._static is None:", "mpc/matrix")],
        (X, "load"): [("q, l, u, A = data", "mpc/update")],
        (X, "answer"): [("spent, tried, self.iterations", "mpc/attempt"), ("data = self.sparse(qp)", "mpc/vectors"), ("if self.start is not None and self.last", "mpc/start"), ("res = self.solver.solve()", "mpc/solve"),
                        ("spent += time.perf_counter() - t0", "probe"), ("spent += time.perf_counter() - t0", "+" + "; ".join(m.PROBE)), ("self.iterations, self.polished = res", "mpc/result")]})
    return m


# --------------------------------------------------------------------------------------------------------------- measuring processes
def job_laps(job):
    """The twelve laps of one controller in random order, the same for all controllers of a round. As ``job_laps`` of Phase V-A."""
    from pilot import runner

    m = marks() if job["marks"] else None
    names, scs = job["scenarios"], base.scenarios()
    tracks = base.tracks_of(names, "rust")
    starts = {t: runner.standard_starts(tk) for t, tk in tracks.items()}
    policy = None if job["residual"] == "none" else job["residual"]
    controller = V.make(job["backend"], next(iter(tracks.values())).cfg, None if policy is None else V.RELEASED, policy)
    tape = m.Marks("stages") if m else None

    def drive(sc, duration=None):
        tk = tracks[sc["track"]]
        push = base.Pushes(sc, tk.ref.length) if "every_m" in sc else None
        hook = base.Paced(push) if job["paced"] else measure5a.Instants(push)
        gc.collect()
        fixed, b0, c0 = base.pace(), base.busy(), time.process_time()
        with tape or contextlib.nullcontext():
            t0 = clock()
            r = (tape.run if tape else runner.run)(tk, controller, a_lat=base.C["a_lat"], mu_scale=sc["mu_scale"], start_s=starts[sc["track"]][sc["start"]], disturb=hook, duration=duration)
            t1 = clock()
        c1, b1 = time.process_time(), base.busy()
        return r, hook, t0, t1, fixed, max((b1 - b0) - (c1 - c0), 0) / ((t1 - t0) / 1e9)

    for t in tracks:  # the first second on a track loads what is kept afterwards
        drive(dict(track=t, **base.C["normal"]), duration=1.0)
        if tape:
            tape.take(clock())
    rng = np.random.default_rng([V.C["seed"], zlib.crc32(job["part"].encode()), job["round"]])
    todo = [*([] if job["paced"] else [(names[0], True)]), *((str(n), False) for n in rng.permutation(names))]
    who, laps, steps, stages = {k: job[k] for k in ID}, [], [], []
    for i, (n, warm_up) in enumerate(todo):
        r, hook, t0, t1, fixed, others = drive(scs[n], job.get("duration"))
        marked = tape.take(t1) if tape else None
        V.check(job["backend"], controller, policy)
        if warm_up:
            continue
        k = len(r.log)
        laps.append({**who, "order": i, "scenario": n, "wall_ms": (t1 - t0) / 1e6, "intervals": k, "background_cores": round(others, 3), "fixed_work_ms": round(fixed, 4), "digest": base.digest(r.log),
                     **{x: r.metrics[x] for x in ("outcome", "safe", "lap_time", "max_ey", "solver_failures")}, **(dict(late_ms_max=np.max(hook.late) * 1e3) if job["paced"] else {})})
        d = pd.DataFrame({**who, "scenario": n, "step": np.arange(k)})
        if marked is None:
            d = d.assign(act=ticks(r.log.act_ms * 1e6), solve=ticks(r.log.solve_ms * 1e6))
            if not job["paced"]:
                d["interval"] = np.r_[ticks(np.diff(hook.at)), -1][:k]  # the last one has no end
            steps.append(d)
            continue
        d = d.assign(**{s: ticks(marked.ns[1:-1, m.ID[s]]) for s in m.STAGES if s not in ("setup", "finish")})
        asked = marked.n[1:-1, m.ID["mpc/solve"]] > 0  # there is one row of the solver's own numbers for each of these steps
        for j, name in enumerate(m.SOLVER):
            x = np.zeros(k)
            x[asked] = marked.solver[:, j]
            d[f"osqp_{name}"] = ticks(x * 1e9) if name.endswith("_time") else x.astype(int)
        stages.append(d)
    return dict(laps=pd.DataFrame(laps), steps=pd.concat(steps) if steps else None, stages=pd.concat(stages) if stages else None)


def hard_tasks(few=False) -> list:
    import replay

    t = replay.same5a.recorded_tasks(replay.sample())
    return t[:: 40] if few else t


def job_hard(job, count=None):
    """The sample of the recorded hard cases, one after the other in the order of the comparison: runs at one place share what is loaded for it."""
    import replay
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    runs, steps, who = [], [], {k: job[k] for k in ID}
    for i, rows in enumerate(job.get("tasks") or [hard_tasks(job.get("few"))[0], *hard_tasks(job.get("few"))]):  # the first group twice: it warms up
        seed = rows[0]["controller"].partition(":")[2]
        driver = replay.Driver(job["backend"], int(seed) if seed else None, "numpy")
        for row in rows:
            s = setup_of(row)
            track = replay.same5a.on_rust(track_of(s))
            gc.collect()
            b0, c0, t0 = base.busy(), time.process_time(), clock()
            r, _ = driver.drive(s, track)
            t1, c1, b1 = clock(), time.process_time(), base.busy()
            if i == 0 and "tasks" not in job:
                continue
            runs.append({**who, "case": row["case"], "wall_ms": (t1 - t0) / 1e6, "intervals": len(r.log), "background_cores": round(max((b1 - b0) - (c1 - c0), 0) / ((t1 - t0) / 1e9), 3), "digest": base.digest(r.log), "solver_failures": r.metrics["solver_failures"]})
            steps.append(pd.DataFrame({**who, "case": row["case"], "step": np.arange(len(r.log)), "act": ticks(r.log.act_ms * 1e6), "solve": ticks(r.log.solve_ms * 1e6)}))
    return dict(hard=pd.DataFrame(runs), hard_steps=pd.concat(steps))


# --------------------------------------------------------------------------------------------------------- what the solvers do, not timed
def notes_task(task) -> pd.DataFrame:
    import driving
    import replay
    from pilot import runner
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    out = []

    def note(count, r, **who):
        x = count.steps(len(r.log))
        out.append(pd.DataFrame({**who, "digest": base.digest(r.log), "step": np.arange(len(x)), "code": x[:, 0], "iterations": x[:, 1], "polished": x[:, 2]}))

    if task[0] == "hard":
        _, letter, rows = task
        seed = rows[0]["controller"].partition(":")[2]
        driver = replay.Driver(letter, int(seed) if seed else None, "numpy")
        for row in rows:
            s = setup_of(row)
            with driving.Counting() as count:
                r, _ = driver.drive(s, replay.same5a.on_rust(track_of(s)))
            note(count, r, backend=letter, residual="numpy", run=row["case"])
        return pd.concat(out)
    _, letter, residual, t = task
    tk, policy = base.tracks_of([n for n, sc in base.scenarios().items() if sc["track"] == t][:1], "rust")[t], None if residual == "none" else residual
    for n, sc in base.scenarios().items():
        if sc["track"] == t:
            with driving.Counting() as count:
                r = base.one(runner.run, tk, V.make(letter, tk.cfg, None if policy is None else V.RELEASED, policy), sc)[0]
            note(count, r, backend=letter, residual=residual, run=n)
    return pd.concat(out)


def cmd_notes(a):
    import replay

    tasks = [("laps", b, r, t) for b in V.BACKENDS for r in T["laps"]["residual"] for t in base.C["tracks"]] + [("hard", b, rows) for rows in hard_tasks(a.few) for b in V.BACKENDS]
    d = pd.concat(replay.same5a.spread(notes_task, tasks, a.workers, "notes")).sort_values(["residual", "run", "backend", "step"])
    d.groupby(["backend", "residual", "run"], as_index=False).digest.first().to_csv(pathlib.Path(a.out) / "notes_runs.csv", index=False)
    d.drop(columns="digest").to_csv(pathlib.Path(a.out) / "notes.csv.xz", index=False)
    print(f"notes: {len(d)} steps")


# --------------------------------------------------------------------------------------------------------------------- all of it
def cold(letter, i, part, clean) -> pd.DataFrame:
    """One lap in a fresh process, with ``start.py`` next to this file. ``clean``: without anything that Python or Numba had compiled before."""
    from pilot.checkpoints import find

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")}
    with tempfile.TemporaryDirectory() as d:
        if clean:
            env.update(PYTHONPYCACHEPREFIX=f"{d}/bytecode", NUMBA_CACHE_DIR=f"{d}/numba")
        base.wait_for_quiet()
        r = subprocess.run([sys.executable, str(HERE / "start.py"), str(clock()), str(V.ROOT), V.BACKENDS[letter], str(find(V.RELEASED, backend="numpy"))], capture_output=True, text=True, env=env, cwd=V.ROOT)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    x = json.loads(r.stdout.strip().splitlines()[-1])
    return pd.DataFrame([{**dict(part=part, backend=letter, run=i, act1_ms=x["act_ms"][0], act2_ms=x["act_ms"][1], act3_ms=x["act_ms"][2], act_median_ms=x["act_ms_median"], outcome=x["outcome"], lap_time=x["lap_time"]), "order": k, **s}
                         for k, s in enumerate(x["steps"])])


def process(job) -> dict:
    """One measuring process, once the computer is quiet. Returns its tables."""
    quiet = base.wait_for_quiet()
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, str(HERE / "timing.py"), "job", json.dumps({**job, "to": d})], env={**os.environ, "PYTHONPATH": str(V.ROOT)}, cwd=V.ROOT, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{job}\n{r.stderr[-3000:]}")
        out = {f.stem: pd.read_pickle(f) for f in pathlib.Path(d).glob("*.pkl")}
    for name in ("laps", "hard"):
        if name in out:
            out[name]["busy_before"] = quiet
    return out


def plan(part, few=False) -> list[dict]:
    """The processes of a part in their order: rounds, and in each round all kinds in random order."""
    rng, out, p = np.random.default_rng([V.C["seed"], zlib.crc32(part.encode())]), [], T[part]
    kinds = [(b, r) for b in p["backends"] for r in (p["residual"] if isinstance(p["residual"], list) else ["numpy"])]
    names = ["Spielberg pushes"] if part == "paced" else list(base.scenarios())
    for r in range(1 if few else p["processes"]):
        for i in rng.permutation(len(kinds)):
            out.append(dict(part=part, backend=kinds[i][0], residual=kinds[i][1], round=r, scenarios=names[-2:] if few else names, marks=part == "stages", paced=part == "paced", few=few, **(dict(duration=3.0) if few else {})))
    return out


def cmd_run(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.few:
        base.C["quiet"]["wait_max_s"] = 0
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    t0, rng = time.monotonic(), np.random.default_rng(V.C["seed"] + 1)
    say = lambda *x: print(f"[{time.monotonic() - t0:6.0f} s]", *x, flush=True)  # noqa: E731
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    file = out / "machine.json"
    info = base.machine()
    info["source_sha256"].update({str(p.relative_to(V.ROOT)): sha(p) for p in [V.ROOT / "configs/phase5b.yaml", *(HERE / f"{n}.py" for n in ("backends", "replay", "driving", "timing", "start"))]})
    file.write_text(json.dumps([*(json.loads(file.read_text()) if file.exists() else []), dict(parts=a.parts, **info)], indent=1) + "\n")
    try:
        for part in [p for p in PARTS if p in a.parts]:
            tables = collections.defaultdict(list)
            if part in ("cold", "first_ever"):
                n = T["cold"]["processes" if part == "cold" else "first_ever"]
                for i in range(1 if a.few else n) if part == "first_ever" else range(-1, 1 if a.few else n):  # the first round of "cold" only fills the caches
                    say(part, i)
                    for v in rng.permutation(T["cold"]["backends"]):
                        x = cold(str(v), i, part, clean=part == "first_ever")
                        if i >= 0:
                            tables["cold"].append(x)
            else:
                for job in plan(part, a.few):
                    say(part, job["round"], job["backend"], job["residual"])
                    for name, x in process(job).items():
                        tables[name].append(x)
            for name, x in tables.items():
                d, path = pd.concat(x, ignore_index=True), out / f"{name}.csv{'.gz' * (name in ('steps', 'stages', 'hard_steps'))}"
                if path.exists():
                    old = pd.read_csv(path)
                    d = pd.concat([old[old.part != part], d], ignore_index=True)
                d.to_csv(path, index=False, float_format="%.6g")
    finally:
        awake.terminate()
    say("done")


def cmd_job(a):
    job = json.loads(a.job)
    for name, x in (job_hard if job["part"] == "hard" else job_laps)(job).items():
        if x is not None:
            pd.to_pickle(x, f"{job['to']}/{name}.pkl")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--out", default=str(V.ROOT / "runs/phase5b"))
    p.add_argument("--try", dest="few", action="store_true", help="one short process of each kind, without waiting for a quiet computer")
    p = sub.add_parser("notes")
    p.add_argument("--out", default=str(V.ROOT / "runs/phase5b"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--try", dest="few", action="store_true")
    p = sub.add_parser("job")
    p.add_argument("job")
    a = ap.parse_args()
    dict(run=cmd_run, notes=cmd_notes, job=cmd_job)[a.cmd](a)


if __name__ == "__main__":
    main()
