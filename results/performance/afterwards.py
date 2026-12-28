"""Added AFTER the plan was frozen, and called so in the report.

    PYTHONPATH=. uv run python results/performance/afterwards.py python-plant --out runs/performance      # times: 3 processes per controller, 4 laps, about 5 minutes
    PYTHONPATH=. uv run python results/performance/afterwards.py real-time --out runs/performance         # times: 12 times 20 s in real time, about 6 minutes
    PYTHONPATH=. uv run python results/performance/afterwards.py replay-again --out runs/performance      # times: the part "replay" of bench.py without its mistake, about 1 minute
    PYTHONPATH=. uv run python results/performance/afterwards.py limits --out runs/performance            # counts only, about 3 minutes

python-plant: the plan has whole laps and mean times inside the Python plant, but not how the time of a control interval is spread with it. These are the same four laps with
the marks of the tier "stages", as part "python_stages" in the same raw tables.

real-time: in the plan's laps in real time a step took five to six times as long as back to back, mostly on efficiency cores. Is it the program or the way macOS runs a
program that sleeps most of the time? The first 20 s of a lap in real time, waiting in four ways: asleep, as in the plan; asleep, but declared "user interactive" to macOS;
asleep, but as a real-time thread, as programs for sound do it; without sleeping. After every waiting a fixed piece of work is timed, which says how fast the core is at that moment. Also for the lap with the longest solves.

replay-again: a mistake in the frozen program. osqp keeps the matrix that setup() was given and overwrites it in update(). So from the second setting on, the first QP of every lap
was solved with the matrix of the last one. "As it is" comes first and is right. Here setup() gets copies, everything else is the frozen program.

limits: what do the steps with many iterations have in common, and what does OSQP have to find out in the others? Drives the 12 laps with FastSlipMPC, with and without the
residual. For every QP the solution says which limits it touches (their multipliers are not zero). And the exact solution of every QP is computed for comparison. First without
any limits: only the vehicle dynamics, all slacks zero, one linear system. If that solution keeps all limits, it is the solution of the QP, because the slacks only cost.
Otherwise OSQP with a tolerance of 1e-11 says which limits are touched, and again one linear system gives the solution. Nobody drives with these.
"""

import argparse
import collections
import ctypes
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import osqp
import pandas as pd
import scipy.sparse as sp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402
import marks  # noqa: E402, F401, before enable()
from pilot import fastmpc, runner  # noqa: E402

SETUP, SOLVE = osqp.OSQP.setup, osqp.OSQP.solve


def exact(qp, N):
    """(steering step, acceleration step, largest violation of a limit without limits, how far the result is from meeting the conditions of an optimum). Dense and slow: this is about the numbers."""
    P, A, q, l, u = (qp["P"] + sp.triu(qp["P"], 1).T).toarray(), qp["A"].toarray(), qp["q"], qp["l"], qp["u"]

    def linear(free, rows, at):
        K = np.block([[P[np.ix_(free, free)], A[np.ix_(rows, free)].T], [A[np.ix_(rows, free)], np.zeros((len(rows), len(rows)))]])
        rhs = np.concatenate([-q[free], at])
        try:
            z = np.linalg.solve(K, rhs)
            z += np.linalg.solve(K, rhs - K @ z)
        except np.linalg.LinAlgError:
            z = np.linalg.lstsq(K, rhs, rcond=None)[0]
        x, y = np.zeros(len(q)), np.zeros(len(l))
        x[free], y[rows] = z[: len(free)], z[len(free):]
        return x, y, A @ x

    x, _, ax = linear(np.arange(9 * N), np.arange(7 * N), l[: 7 * N])  # states and inputs, dynamics. Behind them: slacks, limits
    beyond = max((l - ax)[7 * N:].max(), (ax - u)[7 * N:].max())
    error = 0.0
    if beyond > 1e-9:
        tight = osqp.OSQP()
        SETUP(tight, qp["P"], q, qp["A"].copy(), l, u, verbose=False, eps_abs=1e-11, eps_rel=1e-11, polishing=True, max_iter=400_000)
        y = SOLVE(tight).y
        rows = np.flatnonzero((np.abs(y) > 1e-7) | (np.arange(len(l)) < 7 * N))
        x, y, ax = linear(np.arange(len(q)), rows, np.where(y < 0, l, u)[rows])
        limit = np.arange(len(l)) >= 7 * N
        error = max((l - ax).max(), (ax - u).max(), np.abs(P @ x + q + A.T @ y).max(), y[limit & (np.abs(ax - l) < 1e-9)].max(initial=0), (-y[limit & (np.abs(ax - u) < 1e-9)]).max(initial=0))  # keeps the limits, no slope left, every limit pushes inwards
    return x[7 * N], x[7 * N + 1], beyond, error


def drive(name, scenarios=None, **k) -> pd.DataFrame:
    """One row per control step of these laps (default: all twelve)."""
    fastmpc.enable(True)
    tracks, qp, seen, rows = bench.tracks_of(bench.scenarios(), "rust"), {}, [], []
    controller = bench.controller_of(name, next(iter(tracks.values())).cfg)
    update = osqp.OSQP.update

    def watch_setup(self, P, q, A, l, u, **settings):
        qp.update(P=P.copy(), q=q.copy(), A=A.copy(), l=l.copy(), u=u.copy())
        return SETUP(self, P, q, A, l, u, **settings)

    def watch_update(self, **new):
        qp.update({n: x.copy() for n, x in new.items() if n != "Ax"})
        qp["A"].data = new["Ax"].copy()
        return update(self, **new)

    def watch_solve(self, *a, **settings):
        r = SOLVE(self, *a, **settings)
        seen.append((r.info.iter, r.info.status_polish, r.x.copy(), r.y.copy(), *exact(qp, len(r.x) // 10)))  # 7 states, 2 inputs, 1 slack per stage
        return r

    osqp.OSQP.solve, osqp.OSQP.setup, osqp.OSQP.update = watch_solve, watch_setup, watch_update
    try:
        for n, sc in bench.scenarios().items():
            if scenarios is not None and n not in scenarios:
                continue
            seen.clear()
            pushed = []

            class Watched(bench.Pushes):
                def __call__(self, sim):
                    p = super().__call__(sim)
                    pushed.append(p is not None)
                    return p

            keep, bench.Pushes = bench.Pushes, Watched
            log = bench.one(runner.run, tracks[sc["track"]], controller, sc, **k)[0].log
            bench.Pushes = keep
            N = len(seen[0][2]) // 10
            touched = np.array([np.abs(s[3][7 * N:]) > 1e-6 for s in seen])  # behind the dynamics: 3N limits of steering, acceleration, speed, 2N of their steps, 4N slip angles, N slacks
            steering, steps, slip, slack = np.split(touched, np.cumsum([3 * N, 2 * N, 4 * N]), axis=1)
            u, v = np.array([s[2][7 * N:7 * N + 2] for s in seen]), np.array([s[4:6] for s in seen])
            hit = np.array(pushed if pushed else [False] * len(log))[: len(log)]
            rows.append(pd.DataFrame(dict(residual=name.endswith("rl"), scenario=n, step=np.arange(len(seen)), iterations=[s[0] for s in seen], polished=[int(s[1] == 1) for s in seen], limits=steering.sum(1), steps=steps.sum(1), slip=slip.sum(1), slacks_in_use=(~slack).sum(1),
                                          changed=np.r_[-1, (touched[1:] != touched[:-1]).sum(1)], pushed_before_s=[next((k * 0.05 for k in range(i + 1) if hit[i - k]), np.nan) for i in range(len(hit))],
                                          beyond_without_limits=[s[6] for s in seen], exact_error=[s[7] for s in seen], steering_off=np.abs(u[:, 0] - v[:, 0]), acceleration_off=np.abs(u[:, 1] - v[:, 1]))))
    finally:
        osqp.OSQP.solve, osqp.OSQP.setup, osqp.OSQP.update = SOLVE, SETUP, update
        fastmpc.enable(False)
    return pd.concat(rows, ignore_index=True)


def limits(out: pathlib.Path):
    pd.concat([drive("fast"), drive("fast_rl")]).to_csv(out / "limits.csv.gz", index=False, float_format="%.6g")


def replay_again(out: pathlib.Path):
    osqp.OSQP.setup = lambda self, P, q, A, l, u, **k: SETUP(self, P.copy(), q.copy(), A.copy(), l.copy(), u.copy(), **k)
    print("cores busy before:", bench.wait_for_quiet(), flush=True)
    bench.job_replay({})["replay"].to_csv(out / "replay_again.csv", index=False, float_format="%.6g")


def python_plant(out: pathlib.Path):
    tables, rng = collections.defaultdict(list), np.random.default_rng([bench.C["seed"], 1])
    for r in range(bench.C["repeats"]["python"]):
        for c in rng.permutation(list(bench.C["controllers"])):
            print("python_stages", r, c, flush=True)
            for name, x in bench.process("laps", dict(part="python_stages", controller=str(c), round=r, kernel="python", tiers=["stages"], scenarios=bench.C["few"])).items():
                tables[name].append(x)
    bench.save(out, tables, {}, ["python_stages"])


WAITS = {"asleep": "as in the plan", "asleep, interactive": "with pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)", "asleep, real-time thread": "with thread_policy_set(THREAD_TIME_CONSTRAINT_POLICY): every 50 ms, 5 ms of work within 10 ms", "awake": "asks for the time until the next 50 ms begin"}
CASES = [("fast_rl", "Spielberg pushes"), ("fast", "Catalunya pushes"), ("slip", "Catalunya pushes")]  # the lap of the plan, and the one with the longest solves


class Waiting(bench.Paced):
    """``bench.Paced`` with another way to wait, and a look at the speed of the core afterwards."""

    how, noted = "asleep", []  # noted: per control instant how late it began [ms], and the time of the fixed piece of work [us]

    def __call__(self, sim):
        now = time.perf_counter()
        self.next = now if self.next is None else self.next + sim.Ts
        if self.how == "awake":
            while time.perf_counter() < self.next:
                pass
        elif self.next > now:
            time.sleep(self.next - now)
        self.late.append(time.perf_counter() - self.next)
        t, x = time.perf_counter_ns(), 0.0
        for i in range(2000):
            x += i * 1e-9
        self.noted.append((self.late[-1] * 1e3, (time.perf_counter_ns() - t) / 1e3))
        return self.inner(sim) if self.inner else None


def real_time_job(job):
    Waiting.how, bench.Paced = job["wait"], Waiting
    bench.one = functools.partial(bench.one, duration=20.0)
    lib = ctypes.CDLL(None)
    if job["wait"] == "asleep, interactive":
        assert lib.pthread_set_qos_class_self_np(0x21, 0) == 0
    elif job["wait"] == "asleep, real-time thread":
        ms = 24_000  # ticks of the clock
        assert lib.thread_policy_set(lib.mach_thread_self(), 2, (ctypes.c_uint32 * 4)(50 * ms, 5 * ms, 10 * ms, 1), 4) == 0
    r = bench.job_laps(dict(part="real time", controller=job["controller"], kernel="rust", round=0, tiers=["stages"], scenarios=[job["scenario"]], paced=True))
    t, noted, step = r["stages"], np.array(Waiting.noted), [c for c in r["stages"] if c.startswith(("act/", "mpc/", "rl/"))]
    pd.DataFrame(dict(wait=job["wait"], controller=job["controller"], scenario=job["scenario"], step=t.step, step_us=t[step].sum(axis=1) * bench.TICK / 1e3, solve_us=t["mpc/solve"] * bench.TICK / 1e3, iterations=t.osqp_iter, core=t.core,
                      late_ms=noted[: len(t), 0], fixed_work_us=noted[: len(t), 1])).to_csv(job["to"], index=False, float_format="%.6g")


def real_time(out: pathlib.Path):
    tables = []
    for controller, scenario in CASES:
        for wait in WAITS:
            print("real time", controller, scenario, wait, "| cores busy before:", bench.wait_for_quiet(), flush=True)
            with tempfile.TemporaryDirectory() as d:
                job = dict(controller=controller, scenario=scenario, wait=wait, to=f"{d}/t.csv")
                subprocess.run([sys.executable, __file__, "real-time-job", "--job", json.dumps(job)], check=True, env={**os.environ, "PYTHONPATH": str(bench.ROOT)}, cwd=bench.ROOT)
                tables.append(pd.read_csv(job["to"]))
    pd.concat(tables).to_csv(out / "realtime.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("python-plant", "real-time", "replay-again", "limits", "real-time-job"))
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--job")
    a = ap.parse_args()
    if a.what == "real-time-job":
        real_time_job(json.loads(a.job))
    else:
        {"python-plant": python_plant, "real-time": real_time, "replay-again": replay_again, "limits": limits}[a.what](a.out or bench.ROOT / "runs/performance")
