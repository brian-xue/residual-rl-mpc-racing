"""Added after the plan was frozen and the comparison had been seen: why some runs with the NumPy policy drift further apart than others.

    PYTHONPATH=. uv run python results/phase5a/afterwards.py --out runs/phase5a          # after same.py and noise.py, about half a minute

Every recorded run is looked at in which NumPy changes the outcome, the safety verdict, the number of solver failures or of control steps, the time at the
end, the lap time, or a steering command by more than 1e-4 rad. One of them is enough (configs/phase5a_review.yaml, "different"). It is driven again by
Stable-Baselines3, NumPy, and with the noise of both comparisons: "noise" with the seed that it had in same.py, "noise_again" with the one that noise.py saved.
What the comparisons saved about these runs has to come out again, every value, or nothing is written. At the control step at which the MPC's steering differs
most from that with Stable-Baselines3, the problem that OSQP got is solved once more, exactly, as in results/performance/afterwards.py. So one can see whether
the problems or the solutions differ, and whose solution is off. ``other_nearest_point`` counts the steps at which the two runs count their progress from
different points of the racing line.

Corrected after the review (configs/phase5a_review.yaml). The first version, in commit c103640, wrote differences.csv. Its noise was not that of same.py, and it
did not ask for the time at the end, so it missed a run.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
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
            self.said.append((int(r.info.iter), int(r.info.status_polish), r.x[7 * (len(r.x) // 10)]))
            return r

        self.update = osqp.OSQP.update
        osqp.OSQP.setup, osqp.OSQP.update, osqp.OSQP.solve = setup, update, solve
        return self

    def __exit__(self, *_):
        osqp.OSQP.setup, osqp.OSQP.update, osqp.OSQP.solve = BASE.SETUP, self.update, BASE.SOLVE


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
        runs[v] = (r, w)
        a = runs["original"][0]
        n = min(len(a.log), len(r.log))
        off = np.abs(a.log.delta_mpc.to_numpy()[:n] - r.log.delta_mpc.to_numpy()[:n])
        steer = np.abs(a.log.delta_cmd.to_numpy()[:n] - r.log.delta_cmd.to_numpy()[:n])
        k = int(off.argmax())
        at = [np.array([track.ref.project(x, y)[2] for x, y in zip(q.log.x[:n], q.log.y[:n])]) for q in (a, r)]  # progress along the line is counted from the nearest of its points, 10 cm apart
        base = dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], variant=v, saved_failure=row["failure"] or "", **same.judged(row, s, track, r, pushes), **same.against(a, r),  # as same.py saves it
                    noise_seed=salt, track=row["track"], direction=row["direction"], beta_max=r.metrics["beta_max"], beta_end=abs(r.end["slip"]),
                    first_step_beyond_1e5=int(np.flatnonzero(steer > 1e-5)[0]) if (steer > 1e-5).any() else -1, other_nearest_point=int((at[0] != at[1]).sum()), other_nearest_point_at_step=bool(at[0][k] != at[1][k]))
        if v == "original":
            out.append(base)
            continue
        mine, right = {}, []
        for name, (q, x) in (("original", runs["original"]), ("this", (r, w))):
            iterations, polish, u = x.said[k]
            error = BASE.exact(x.qps[k], len(x.qps[k]["q"]) // 10)[0] - u  # of the first change of the steering angle
            mine |= {f"iterations_{name}": iterations, f"polished_{name}": polish == 1, f"error_{name}": abs(error)}
            right.append(q.log.delta_mpc.iloc[k] + error)
        out.append({**base, "step": k, "mpc_off": off[k], "mpc_off_before": off[:k].max(initial=0.0), "mpc_off_if_solved_exactly": abs(right[1] - right[0]), **mine})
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
