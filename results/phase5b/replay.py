"""Level 1 of Phase V-B: the same QPs, offline (docs/phase5b.md). Plan and criteria: configs/phase5b.yaml, "choose" and "replay".

    PYTHONPATH=. uv run python results/phase5b/replay.py choose --out runs/phase5b     # what the plan left open, a few minutes. The times in it need a quiet computer
    PYTHONPATH=. uv run python results/phase5b/replay.py gains --out runs/phase5b      # the largest gain from the inputs to a limit in all hard cases, for the margin. A few minutes
    PYTHONPATH=. uv run python results/phase5b/replay.py replay --out runs/phase5b     # every QP solved by A, B, C and D and exactly, a few minutes with 8 processes

Nobody drives with the results: a QP is the one that A had in the lap, whatever the others answered to the one before.

A lap is driven once, by the code of A in the form of ``pilot.optin.OptInSlipMPC``, and every QP is kept by stages. The lap has to be that of FastSlipMPC to
the last bit, or the program stops. Then every solver gets copies of its own. The performance baseline had solved some QPs with the matrix of others,
because OSQP keeps the matrix that setup() is given and update() writes into it. So the copies are compared with the originals when all solvers are done.

Exact means: without limits one dense linear system. If that breaks a limit, OSQP at a tolerance of 1e-11 says which limits are active, and one dense linear
system with these gives the solution. ``exact_error`` says how far it is from meeting the conditions of an optimum.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import osqp  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402
import ways  # noqa: E402

same5a = V.load("phase5a_same", "results/phase5a/same.py")
base = same5a.base
EVERY = 20  # every 20th recorded hard case, sorted by name


# ------------------------------------------------------------------------------------------------------------------- recording
class Keeping:
    """While it is open, controllers with the backend "A" are made with ``OptInSlipMPC``, which gives the same bits and keeps its QPs."""

    def __enter__(self):
        from pilot import control, optin

        class Kept(optin.OptInSlipMPC):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.kept = []

            def answer(self, qp):
                self.kept.append(qp.copy())
                return super().answer(qp)

        self.real, me = control.SlipMPCController.__init__, self

        def init(c, *a, **k):
            me.real(c, *a, **k)
            c.mpc_class = Kept

        control.SlipMPCController.__init__ = init
        return self

    def __exit__(self, *_):
        from pilot import control

        control.SlipMPCController.__init__ = self.real


class Driver(same5a.Driver):
    """A recorded hard case, driven by one of our backends."""

    def __init__(self, letter, seed, policy):
        super().__init__(letter, seed, None)
        self.policy, self.made = policy, None

    def controller(self, cfg):
        self.made = V.make(self.variant, cfg, self.seed, self.policy)
        return self.made


def sample(every=EVERY) -> pd.DataFrame:
    rows = same5a.recorded_rows()
    return rows[rows.case.isin(sorted(rows.case)[::every])]


def lap_runs(track, seed, names):
    """(set, run, mpc with its QPs, log) of the laps of one track."""
    from pilot import runner

    names = [n for n in names if base.scenarios()[n]["track"] == track]
    tk = base.tracks_of(names, "rust")[track]
    for n in names:
        first = base.one(runner.run, tk, V.make("A", tk.cfg, seed, "sb3"), base.scenarios()[n])[0]
        with Keeping():
            c = V.make("A", tk.cfg, seed, "sb3")
            log = base.one(runner.run, tk, c, base.scenarios()[n])[0].log
        assert base.digest(first.log) == base.digest(log), f"{n}: the lap with the QPs kept is not the lap"
        yield "laps with the residual" if seed is not None else "laps without the residual", n, getattr(c, "base", c).mpc, log


def hard_runs(rows, twice=True):
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    seed = rows[0]["controller"].partition(":")[2]
    plain, kept = (Driver("A", int(seed) if seed else None, "sb3") for _ in range(2))
    for row in rows:
        s = setup_of(row)
        track = same5a.on_rust(track_of(s))
        first = plain.drive(s, track)[0] if twice else None
        with Keeping():
            r, _ = kept.drive(s, track)
        assert not twice or base.digest(first.log) == base.digest(r.log), f"{row['case']}: the run with the QPs kept is not the run"
        yield "hard cases", row["case"], getattr(kept.made, "base", kept.made).mpc, r.log


def runs_of(task):
    return hard_runs(task[1]) if task[0] == "hard" else lap_runs(*task[1:])


def tasks(names, few=False) -> list:
    out = [("lap", t, seed, names) for seed in (None, V.RELEASED) for t in base.C["tracks"] if any(base.scenarios()[n]["track"] == t for n in names)]
    hard = [("hard", x) for x in same5a.recorded_tasks(sample())]
    return out[:: 4 if few else 1] + hard[:: 12 if few else 1]


# --------------------------------------------------------------------------------------------------------------- one QP, exactly
class Exact:
    """Works with dense matrices. Slow on purpose: nothing of the solvers that are compared is used."""

    def __init__(self, mpc):
        self.m, self.P = mpc, (mpc._P + sp.triu(mpc._P, 1).T).toarray()
        self.N, self.nx, self.n_eq = mpc.N, mpc.nx, mpc.n_eq
        self.free = 9 * mpc.N  # states and inputs. The slacks come after them

    def arrays(self, qp):
        q, l, u, data = self.m.sparse(qp)  # noqa: E741
        A = np.zeros((self.m.nx, self.m.m))
        A[self.m._mask.T] = data
        return q, l, u, A.T

    def linear(self, A, q, n, rows, at):
        P = self.P[:n, :n]
        K = np.block([[P, A[rows, :n].T], [A[rows, :n], np.zeros((len(rows), len(rows)))]])
        rhs = np.concatenate([-q[:n], at])
        try:
            s = np.linalg.solve(K, rhs)
            s += np.linalg.solve(K, rhs - K @ s)
        except np.linalg.LinAlgError:
            s = np.linalg.lstsq(K, rhs, rcond=None)[0]
        return s[:n], s[n:]

    def solve(self, qp) -> dict:
        q, l, u, A = self.arrays(qp)
        eq, limits, N = np.arange(self.n_eq), slice(self.n_eq, self.m.m - self.N), self.N  # all limits but those of the slacks
        x, y = np.zeros(self.nx), np.zeros(self.m.m)
        x[: self.free], y[eq] = self.linear(A, q, self.free, eq, l[eq])
        y[-N:] = -q[-N:]
        ax = A @ x
        room = np.minimum(u - ax, ax - l)[limits].min()  # smallest distance to a limit without limits, below 0: broken
        gain = self.gain(A)
        if room < 0:
            tight = osqp.OSQP()
            tight.setup(self.m._P.copy(), q.copy(), sp.csc_matrix(A), l.copy(), u.copy(), verbose=False, eps_abs=1e-11, eps_rel=1e-11, polishing=True, max_iter=400_000)
            t = tight.solve().y
            rows = np.flatnonzero((np.abs(t) > 1e-7) | (np.arange(len(l)) < self.n_eq))
            x, yr = self.linear(A, q, self.nx, rows, np.where(t < 0, l, u)[rows])
            y = np.zeros(self.m.m)
            y[rows] = yr
        act = np.abs(y[self.n_eq:]) > 1e-7
        hard, steps, slip, slack = np.split(act, np.cumsum([3 * N, 2 * N, 4 * N]))
        return dict(x=x, y=y, room=room, gain=gain, exact_error=max(self.quality(x, y, q, l, u, A)[1:]), limits=int(hard.sum()), steps=int(steps.sum()), slip=int(slip.sum()), slacks_in_use=int((~slack).sum()), data=(q, l, u, A))

    def gain(self, A) -> float:
        """By how much a limit can move for inputs that change by 1 in norm: the largest over all limits. The states follow from the inputs by the rows of the dynamics."""
        n, rows = 7 * self.N, slice(self.n_eq, self.m.m - self.N)
        S = -np.linalg.solve(A[:n, :n], A[:n, n: n + 2 * self.N])
        return float(np.sqrt(((A[rows, :n] @ S + A[rows, n: n + 2 * self.N]) ** 2).sum(axis=1)).max())

    def quality(self, x, y, q, l, u, A) -> tuple:  # noqa: E741
        """(objective, violation of a constraint, stationarity, complementarity). Limits of 1e9 are none: a multiplier there counts as it is."""
        ax = A @ x
        up, down = np.maximum(y, 0.0), np.maximum(-y, 0.0)
        gap_up, gap_down = np.where(u < 1e8, np.abs(u - ax), 1.0), np.where(l > -1e8, np.abs(ax - l), 1.0)
        inequality = np.arange(len(l)) >= self.n_eq
        return float(0.5 * x @ self.P @ x + q @ x), float(max((l - ax).max(), (ax - u).max(), 0.0)), float(np.abs(self.P @ x + q + A.T @ y).max()), float((up * gap_up + down * gap_down)[inequality].max())


# ----------------------------------------------------------------------------------------------------------------- the comparison
def fresh(mpc, cls, **change):
    """A solver of this class with the parameters of a driven one, and no memory."""
    m = cls(mpc.p, mpc.Ts, mpc.N, mpc.lw, mpc.w, mpc.s_max, mpc.du_max)
    for k, v in change.items():
        setattr(m, k, v)
    if m.start == "shifted":
        m._next = m._moves()
    m._layout()
    return m


def classes() -> dict:
    from pilot import optin

    return {"A": optin.OptInSlipMPC, **{k: optin.BACKENDS[V.BACKENDS[k]] for k in "BCD"}}


def equal(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def replay_task(task):
    problems, solutions, notes = [], [], []
    for what, run, mpc, log in runs_of(task):
        solvers, N, exact = {k: fresh(mpc, c) for k, c in classes().items()}, mpc.N, Exact(mpc)
        given, changed, before = [], 0, np.zeros(1)
        for i, qp in enumerate(mpc.kept):
            e = exact.solve(qp)
            q, l, u, A = e.pop("data")  # noqa: E741
            ex = e.pop("x")
            e.pop("y")
            problems.append(dict(set=what, run=run, step=i, **e))
            first = None
            for k, m in solvers.items():
                mine = qp.copy()
                found, _ = m.answer(mine)
                given.append((mine, i))
                r = dict(set=what, run=run, step=i, solver=k, code=m.code, iterations=m.iterations, polished=m.polished, solved=found is not None)
                if found is not None:
                    x, y = (v.copy() for v in m.full(found))
                    if k == "A":
                        first = x
                        if log.solver_ok[i]:  # the driven lap: the steering command of the MPC is the last one plus the first input
                            assert float(qp.z0[5] + x[7 * N]) == log.delta_mpc[i], f"{run}, step {i}: the replay is not the lap"
                    obj, violation, stationary, complementary = exact.quality(x, y, q, l, u, A)
                    r.update(objective=obj, objective_off=obj - exact.quality(ex, np.zeros(len(l)), q, l, u, A)[0], violation=violation, stationary=stationary, complementary=complementary,
                             steer_exact=abs(x[7 * N] - ex[7 * N]), accel_exact=abs(x[7 * N + 1] - ex[7 * N + 1]), x_exact=np.abs(x - ex).max())
                    if first is not None:
                        r.update(steer_a=abs(x[7 * N] - first[7 * N]), accel_a=abs(x[7 * N + 1] - first[7 * N + 1]), x_a=np.abs(x - first).max())
                solutions.append(r)
        changed = sum(not equal(mine, mpc.kept[i]) for mine, i in given)
        notes.append(dict(set=what, run=run, steps=len(mpc.kept), given=len(given), changed=changed))
    return problems, solutions, notes


def part_replay(out, workers, few):
    res = same5a.spread(replay_task, tasks(list(base.scenarios()), few), workers, "replay")
    for name, i, by in (("replay_problems", 0, ["set", "run", "step"]), ("replay_solutions", 1, ["set", "run", "step", "solver"]), ("replay_runs", 2, ["set", "run"])):
        d = pd.DataFrame([r for x in res for r in x[i]]).sort_values(by)
        d.to_csv(out / f"{name}.csv{'.xz' * (i < 2)}", index=False, float_format="%.4g")
        print(name, len(d), flush=True)


# ----------------------------------------------------------------------------------------------------------- how large is the margin
def gains_task(rows):
    out = []
    for _, run, mpc, _ in hard_runs(rows, twice=False):
        exact = Exact(mpc)
        for i, qp in enumerate(mpc.kept):
            out.append((run, i, exact.gain(exact.arrays(qp)[3]), float(qp.vb.min())))
    return pd.DataFrame(out, columns=["run", "step", "gain", "slowest"]).sort_values("gain").tail(3)


def part_gains(out, workers, few):
    """The largest gain from the inputs to a limit in every group of runs, for the rule about the margin. All 6,814 recorded hard cases, not a sample."""
    t = same5a.recorded_tasks(same5a.recorded_rows())
    d = pd.concat(same5a.spread(gains_task, t[:: 40] if few else t, workers, "gains")).sort_values("gain", ascending=False)
    d.to_csv(out / "gains.csv", index=False, float_format="%.6g")
    print(d.head(8).to_string(), "\nmargin needed: 10 x", d.gain.max(), "x", V.C["accept"]["gradient"], "=", 10 * d.gain.max() * V.C["accept"]["gradient"])


# -------------------------------------------------------------------------------------------------------------- what is left open
def choose_task(task):
    """Iterations with every start, and how exact every way is."""
    from pilot import optin

    starts, exactness = [], []
    for what, run, mpc, _ in runs_of(task):
        c = classes()
        ways_, solvers = {}, {
            "as it is (A)": fresh(mpc, c["A"]), "repeat": fresh(mpc, c["B"], terminal="repeat"), "rollout": fresh(mpc, c["B"], terminal="rollout"),
            "last (C)": fresh(mpc, c["C"]), "shifted": fresh(mpc, c["D"], start="shifted", terminal="repeat"), "shifted, rollout": fresh(mpc, c["D"], start="shifted", terminal="rollout"), "attempt": fresh(mpc, c["D"], start="attempt")}
        w = ways.Ways(fresh(mpc, optin.EqualitySlipMPC))
        worst = {n: [0.0, 0.0, 0.0, 0] for n in ways.NAMES}
        for i, qp in enumerate(mpc.kept):
            its = {}
            for n, m in solvers.items():
                found, _ = m.answer(qp.copy())
                its[n] = m.iterations if found is not None else -1
            starts.append(dict(set=what, run=run, step=i, rejected=int(solvers["attempt"].code != 0), **its))
            ref = w.dense(qp)
            for n in ways.NAMES:
                code, _, u, _, about = getattr(w, n)(qp)
                e = worst[n]
                e[0], e[1], e[2], e[3] = max(e[0], float(np.abs(u - ref[2]).max())), max(e[1], float(about[1])), max(e[2], float(about[0])), e[3] + int((code == 0) != (ref[0] == 0))
        exactness += [dict(set=what, run=run, way=n, problems=len(mpc.kept), inputs_off=e[0], gradient=e[1], dynamics=e[2], other_verdict=e[3]) for n, e in worst.items()]
    return starts, exactness


def time_ways(few) -> pd.DataFrame:
    """[us] of a whole attempt, checks included. One after the other in this process, the ways in turns, on every 10th QP of the four laps."""
    from pilot import optin

    kept = [(mpc, mpc.kept[::10]) for t in tasks(base.C["few"])[: 1 if few else 8] if t[0] == "lap" for *_, mpc, _ in runs_of(t)]
    rows, rng = [], np.random.default_rng(V.C["seed"])
    base.wait_for_quiet()
    for r in range(4):
        for n in rng.permutation(["dense", *ways.NAMES]):
            t = []
            for mpc, qps in kept:
                f = getattr(ways.Ways(fresh(mpc, optin.EqualitySlipMPC)), n)
                for qp in qps[:: 10 if n == "dense" else 1]:
                    a = time.perf_counter()
                    f(qp)
                    t.append((time.perf_counter() - a) * 1e6)
            if r:  # the first round warms up
                rows.append(dict(way=n, round=r, problems=len(t), median_us=np.median(t), mean_us=np.mean(t), p99_us=np.percentile(t, 99)))
    return pd.DataFrame(rows)


def part_choose(out, workers, few):
    t = time_ways(few)
    t.to_csv(out / "choose_times.csv", index=False, float_format="%.4g")
    res = same5a.spread(choose_task, tasks(base.C["few"], few), workers, "choose")
    s, e = (pd.DataFrame([r for x in res for r in x[i]]) for i in (0, 1))
    s.sort_values(["set", "run", "step"]).to_csv(out / "choose_starts.csv.xz", index=False)
    e.sort_values(["set", "run", "way"]).to_csv(out / "choose_ways.csv", index=False, float_format="%.4g")
    print(json.dumps(chosen(t, s, e), indent=1))


def chosen(times, starts, exactness) -> dict:
    """The rules of configs/phase5b.yaml, "choose"."""
    from pilot import riccati

    e = exactness.groupby("way")[["inputs_off", "gradient", "dynamics"]].max()
    fit = e.index[(e.inputs_off <= V.C["choose"]["implementation"]["accuracy"]) & (e.gradient <= riccati.GRADIENT_TOL)]
    us = times.groupby("way").median_us.median()
    best = us[fit].idxmin()
    simple = us[[n for n in fit if n in ways.WITHOUT_COMPILING]]
    if best not in ways.WITHOUT_COMPILING and len(simple) and simple.min() <= 1.2 * us[best]:
        best = simple.idxmin()
    m = starts[["repeat", "rollout"]].mean()
    hard = starts[(starts["set"] == "hard cases") & (starts.rejected == 1)]
    terminal = "repeat" if m["repeat"] <= 1.02 * m["rollout"] else "rollout"
    n = hard[["last (C)", "shifted", "shifted, rollout", "attempt"]].mean()
    mine = n["shifted" if terminal == "repeat" else "shifted, rollout"]
    return dict(implementation=str(best), accurate_enough=sorted(fit), median_us=us.round(2).to_dict(), largest_error=e.inputs_off.to_dict(), largest_gradient=e.gradient.to_dict(), largest_residual=e.dynamics.to_dict(),
                terminal=terminal, iterations=starts[["as it is (A)", "repeat", "rollout"]].mean().round(2).to_dict(), fallback_start="shifted" if mine <= 1.02 * n["attempt"] else "attempt",
                rejected_hard=len(hard), iterations_rejected={**n.round(2).to_dict(), "as it is (A)": round(float(hard["as it is (A)"].mean()), 2), "repeat (B)": round(float(hard["repeat"].mean()), 2)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=("choose", "gains", "replay"))
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5b"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--few", action="store_true", help="a small sample, to try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"choose": part_choose, "gains": part_gains, "replay": part_replay}[a.part](out, a.workers, a.few)


if __name__ == "__main__":
    main()
