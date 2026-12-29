"""Added after the plan was frozen and the comparison had been seen: why some runs with the NumPy policy drift further apart than others.

    PYTHONPATH=. uv run python results/phase5a/afterwards.py --out runs/phase5a          # after same.py and noise.py, about half a minute

Every recorded run is looked at in which NumPy changes the outcome, the safety verdict, the number of solver failures or of control steps, the time at the
end, the lap time, or a steering command by more than 1e-4 rad. One of them is enough (configs/phase5a_review.yaml, "different"). It is driven again by
Stable-Baselines3, NumPy, and with the noise of both comparisons: "noise" with the seed that it had in same.py, "noise_again" with the one that noise.py saved.
What the comparisons saved about these runs has to come out again, every value, or nothing is written.

Three things can turn a rounding error into a larger difference at once. Each is looked for from the first step on, and reported where it first happens:

``osqp_...``   OSQP's two solutions are further apart than those of the two problems. Every problem is solved once more, exactly, as in results/performance/afterwards.py.
``stop_...``   the wheels part at the end of the steering range although both runs have the same command. For this the run is driven once more with the Python plant,
               which gives the same bits, and every 10 ms are kept. ``stop_sixth`` is a sixth of what the wheel turns in that step: a step of the plant has four
               stages, the last one counts a sixth, and it adds nothing if the wheel is already at the end of its range, which rounding decides.
``point_...``  the two runs count their progress along the racing line from different points of it.

``apart_t`` is when the slip angles are more than 1e-5 rad apart for the first time, ``growth`` by which factor their difference grew per control step in the half second before.

Corrected after the review (configs/phase5a_review.yaml). The first version, in commit c103640, wrote differences.csv. Its noise was not that of same.py. It did
not ask for the time at the end, so it missed a run. And it looked at OSQP only at the step with the largest difference, not at the one where the runs part.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import osqp  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "performance")]
import noise  # noqa: E402
import same  # noqa: E402
from pilot import closedloop  # noqa: E402

_s = importlib.util.spec_from_file_location("baseline_afterwards", HERE.parent / "performance/afterwards.py")
BASE = importlib.util.module_from_spec(_s)
_s.loader.exec_module(BASE)
_s = importlib.util.spec_from_file_location("phase5a_analysis", HERE / "analysis.py")
AN = importlib.util.module_from_spec(_s)
_s.loader.exec_module(AN)


class Watched:
    """While it is open, every problem that OSQP gets is kept, with what it says about its solution."""

    def __enter__(self):
        self.qps, self.said, self.qp = [], [], {}

        def setup(solver, P, q, A, l, u, **k):  # noqa: E741
            self.qp = dict(P=P.copy(), q=q.copy(), A=A.copy(), l=l.copy(), u=u.copy())
            return BASE.SETUP(solver, P.copy(), q.copy(), A.copy(), l.copy(), u.copy(), **k)

        def update(solver, **new):
            self.qp = {**self.qp, **{k: v.copy() for k, v in new.items() if k != "Ax"}}
            A = self.qp["A"].copy()
            A.data = new["Ax"].copy()
            self.qp["A"] = A
            return self.update(solver, **new)

        def solve(solver, *a, **k):
            r = BASE.SOLVE(solver, *a, **k)
            self.qps.append(self.qp)
            self.said.append((int(r.info.iter), int(r.info.status_polish), *r.x[7 * (len(r.x) // 10):][:2]))
            return r

        self.update = osqp.OSQP.update
        osqp.OSQP.setup, osqp.OSQP.update, osqp.OSQP.solve = setup, update, solve
        return self

    def __exit__(self, *_):
        osqp.OSQP.setup, osqp.OSQP.update, osqp.OSQP.solve = BASE.SETUP, self.update, BASE.SOLVE


class Every10ms:
    """While it is open, every step of the Python plant is kept: time, steering angle, its target, the rate that the servo asks for (it acts two steps later), slip angle."""

    def __enter__(self):
        self.steps, self.real = [], closedloop.LapSim._physics

        def physics(sim):
            ended = self.real(sim)
            st = closedloop.agent(sim.env).state
            self.steps.append((sim.t, st[2], sim.delta_cmd, sim.servo.pending[-1], st[6]))
            return ended

        closedloop.LapSim._physics = physics
        return self

    def __exit__(self, *_):
        closedloop.LapSim._physics = self.real
        self.steps = np.array(self.steps).T


def on_python(track):
    t = copy.copy(track)
    t.cfg = {**track.cfg, "kernel": "python"}
    return t


def first(yes) -> int:
    """Where this is true for the first time, or -1."""
    return int(np.argmax(yes)) if np.any(yes) else -1


def at(x, k: int):
    return x[k] if k >= 0 else np.nan


def parting(a, b, s_max: float, dt: float) -> dict:
    """What set run ``b`` apart from run ``a``. Each of them is (log, Watched, exact solutions, Every10ms, nearest points of the line). NaN: it did not happen."""
    n, t = min(len(a[0]), len(b[0])), a[0].t.to_numpy()

    # OSQP: how far its solutions are apart, and how far those of the problems. The first change of the steering angle [rad] and the acceleration [m/s^2]
    said, exact = (np.abs(x - y) for x, y in ([np.array([s[2:] for s in run[1].said[:n]]) for run in (a, b)], (a[2][:n], b[2][:n])))
    k = first(((said > 10 * exact) & (said > [1e-6, 1e-4])).any(axis=1))
    out = dict(osqp_t=at(t, k), osqp_steer=at(said[:, 0], k), osqp_accel=at(said[:, 1], k), osqp_steer_exact=at(exact[:, 0], k), osqp_accel_exact=at(exact[:, 1], k))
    for name, run in (("original", a), ("this", b)):
        iterations, polished = zip(*((s[0], s[1] == 1) for s in run[1].said))
        out.update({f"osqp_iterations_{name}": at(iterations, k), f"osqp_polished_{name}": at(polished, k)})

    # the wheels, at the end of the steering range. What the servo asks for acts two steps later
    m = min(a[3].shape[1], b[3].shape[1])
    (ms10, wheel, target, rate, slip), (_, wheel_b, target_b, _, slip_b) = a[3][:, :m], b[3][:, :m]
    off = np.abs(wheel - wheel_b)
    before = np.r_[0.0, off[:-1]]
    k = first((np.abs(target) == s_max) & (target == target_b) & (off > 1e-5) & (off > 10 * before))
    out.update(stop_t=at(ms10, k), stop_wheel_before=at(before, k), stop_wheel=at(off, k), stop_sixth=abs(rate[k - 2]) * dt / 6 if k >= 2 else np.nan)

    # the point of the racing line
    other = a[4][:n] != b[4][:n]
    out.update(point_t=at(t, first(other)), point_steps=int(other.sum()))

    d = np.abs(slip - slip_b)
    k = first(d > 1e-5)
    out.update(apart_t=at(ms10, k), growth=(d[k] / d[k - 50]) ** 0.1 if k >= 50 and d[k - 50] > 0 else np.nan)
    return out


def look(task: tuple[dict, dict]) -> list[dict]:
    """``task``: a recorded run, and the seeds that its noise had: {"noise": in same.py, "noise_again": in noise.py}."""
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    row, seeds = task
    s = setup_of(row)
    track, seed, out, runs = same.on_rust(track_of(s)), int(row["controller"].partition(":")[2]), [], {}
    for v, salt in dict(original=None, all=None, **seeds).items():
        d = same.Driver(v if salt is None else "noise", seed, salt)
        if s.until_normal:
            d.drive(s, track)  # its undisturbed run is kept, and the next line drives only the pushed one. The noise starts anew in each run
        with Watched() as w:
            r, pushes = d.drive(s, track)
        with Every10ms() as steps:
            again, _ = d.drive(s, on_python(track))
        if len(w.said) != len(r.log) or same.base.digest(again.log) != same.base.digest(r.log):
            raise RuntimeError(f"{row['case']}, {v}: the Python plant drives another run than the Rust plant here, so its steps of 10 ms say nothing about this one")
        points = np.array([track.ref.project(x, y)[2] for x, y in zip(r.log.x, r.log.y)])  # progress along the line is counted from the nearest of its points, 10 cm apart
        exact = np.array([BASE.exact(q, len(q["q"]) // 10)[:2] for q in w.qps])  # of the first changes of steering angle and acceleration
        runs[v] = (r, w, exact, steps.steps, points)
        a = runs["original"][0]
        n = min(len(a.log), len(r.log))
        off = np.abs(a.log.delta_mpc.to_numpy()[:n] - r.log.delta_mpc.to_numpy()[:n])
        steer = np.abs(a.log.delta_cmd.to_numpy()[:n] - r.log.delta_cmd.to_numpy()[:n])
        k = int(off.argmax())
        base = dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], variant=v, saved_failure=row["failure"] or "", **same.judged(row, s, track, r, pushes), **same.against(a, r),  # as same.py saves it
                    noise_seed=salt, track=row["track"], direction=row["direction"], beta_max=r.metrics["beta_max"], beta_end=abs(r.end["slip"]),
                    steer_off_t=a.log.t[int(steer.argmax())])
        if v == "original":
            out.append(base)
            continue
        parts = [(q[0].log, *q[1:]) for q in (runs["original"], runs[v])]
        out.append({**base, **parting(*parts, track.cfg["limits"]["s_max"], track.cfg["dt"]), "mpc_off": off[k], "mpc_off_t": a.log.t[k], **{f"mpc_error_{name}": abs(q[2][k, 0] - q[1].said[k][2]) for name, q in zip(("original", "this"), parts)}})
    return out


def not_the_same(found: pd.DataFrame, *comparisons: pd.DataFrame) -> list:
    """The replayed runs, as (case, variant), that are not the ones of the comparisons: any value that those saved."""
    columns = [c for c in comparisons[0] if c in found]
    assert set(columns) == set(comparisons[0])
    return noise.unlike(found[columns], pd.concat([x[columns] for x in comparisons]), by=("case", "variant"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(same.V.ROOT / "runs/phase5a"))
    out = pathlib.Path(ap.parse_args().out)
    d, again = (pd.concat([pd.read_csv(f, low_memory=False) for f in out.glob(f"{n}.csv*")]) for n in ("same_recorded", "noise_again"))
    who = d.case[(d.variant == "all") & AN.what_differs(d).any(axis=1)]
    rows = same.recorded_rows()
    rows = rows.astype(object).where(rows.notna(), None).set_index("case", drop=False).loc[sorted(who)].to_dict("records")
    seeds = dict(noise=noise.first_seeds(), noise_again=again.set_index("case").noise_seed.to_dict())
    got = same.spread(look, [(r, {v: x[r["case"]] for v, x in seeds.items()}) for r in rows], min(8, len(rows)), "runs")
    t = pd.DataFrame([x for g in got for x in g]).sort_values(["case", "variant"]).astype({"noise_seed": "Int64"})
    if bad := not_the_same(t, d, again):
        sys.exit(f"error: driven again, these runs are not those of the comparison: {bad}")
    t.to_csv(out / "differences_again.csv", index=False, float_format="%.6g")
    print(t.to_string())


if __name__ == "__main__":
    main()
