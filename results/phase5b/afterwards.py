"""Why does a run end differently? Every recorded hard case that B, C or D changes, looked at step by step (docs/phase5b.md).

    PYTHONPATH=. uv run python results/phase5b/afterwards.py --out runs/phase5b          # after driving.py, a few minutes

Looked at is every run in which B, C or D has another outcome, kind of failure, safety verdict, number of solver failures or of control steps, time at the end
or lap time than A with the same policy backend (configs/phase5a_review.yaml, "different"; a steering command alone is not enough here, those are counted).
It is driven again by all four. What driving.py saved about it has to come out again, every value, or nothing is written.

And it is driven a fifth time, by ``exact``: the same controller, but every QP is solved exactly by dense linear algebra (replay.py). So each end can be compared
with the one that the problem itself has, without the tolerance of any solver.

``first_...``  the first step in which the commands of the two runs are further apart than the exact solutions of their two problems, by more than ten times and by
               more than 1e-6 rad or 1e-4 m/s^2. From there on they drive apart for a reason that is in a solver. ``first_error_a`` and ``first_error``: how far the
               command of A and that of the other one are from the exact one of their own problem.
               ``first_slip``: how far the car slides there [rad].
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis  # noqa: E402
import backends as V  # noqa: E402
import driving  # noqa: E402
import replay  # noqa: E402

noise5a = V.load("phase5a_noise", "results/phase5a/noise.py")
same5a = replay.same5a
STEER, ACCEL = 1e-6, 1e-4


def kept(cls, exactly=False):
    """The class, keeping every QP, what it answered and how. ``exactly``: with the exact solution in the place of its own."""

    class Kept(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.kept, self.said, self.referee = [], [], replay.Exact(self)

        def answer(self, qp):
            self.kept.append(qp.copy())
            if exactly:
                e = self.referee.solve(qp)
                found = (e["x"], e["y"]), 0.0
            else:
                found = super().answer(qp)
            u = [np.nan, np.nan] if found[0] is None else self.full(found[0])[0][7 * self.N: 7 * self.N + 2]
            self.said.append((*u, self.code, self.iterations, self.polished))
            return found

    return Kept


class Driver(replay.Driver):
    """``letter`` "exact": A with every QP solved exactly."""

    def controller(self, cfg):
        from pilot import optin

        c = V.make("A" if self.variant == "exact" else self.variant, cfg, self.seed, self.policy)
        base = getattr(c, "base", c)
        base.mpc_class = kept(optin.OptInSlipMPC if self.variant in ("A", "exact") else base.mpc_class, self.variant == "exact")
        self.made = c
        return c

    @property
    def mpc(self):
        return getattr(self.made, "base", self.made).mpc


def look(task) -> list[dict]:
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    policy, row = task
    seed, s = row["controller"].partition(":")[2], setup_of(row)
    track, out, first = same5a.on_rust(track_of(s)), [], None
    for v in (*V.BACKENDS, "exact"):
        d = Driver(v, int(seed) if seed else None, policy)
        r, pushes = d.drive(s, track)
        m, log = d.mpc, r.log
        said, exact = np.array(m.said, float), np.array([m.referee.solve(q)["x"][140:142] for q in m.kept])
        assert len(said) == len(log)
        about = dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], by=policy if seed else "none", mu_scale=row["mu_scale"], backend=v, saved_failure=row["failure"] or "",
                     **same5a.judged(row, s, track, r, pushes), **same5a.against(first[0], r) if first else same5a.against(r, r), track=row["track"], direction=row["direction"], beta_max=r.metrics["beta_max"], beta_end=abs(r.end["slip"]))
        first = first or (r, said, exact)
        error = np.abs(said[:, :2] - exact)
        about.update(accepted=int((said[:, 2] == 0).sum()), error_max=error[:, 0].max(), inexact=int((error[:, 0] > STEER).sum()))
        if v != "A":
            n = min(len(log), len(first[0].log))
            a, b = np.abs(said[:n, :2] - first[1][:n, :2]), np.abs(exact[:n] - first[2][:n])
            apart = ((a > 10 * b) & (a > [STEER, ACCEL])).any(axis=1)
            if apart.any():
                k = int(apart.argmax())
                ea = np.abs(first[1][k, :2] - first[2][k])
                about.update(first_t=log.t.iloc[k], first_steer=a[k, 0], first_accel=a[k, 1], first_exact=b[k, 0], first_error_a=ea[0], first_error=error[k, 0], first_error_a_accel=ea[1], first_error_accel=error[k, 1],
                             first_polished_a=int(first[1][k, 4]), first_polished=int(said[k, 4]), first_iterations_a=int(first[1][k, 3]), first_iterations=int(said[k, 3]), first_code=int(said[k, 2]), first_slip=abs(log.slip.iloc[k]))
        out.append(about)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5b"))
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    rows = same5a.recorded_rows()
    rows = rows.astype(object).where(rows.notna(), None).set_index("case", drop=False)
    saved, tasks = {}, []
    for p in V.C["same_driving"]["policies"]:
        d = pd.read_csv(next(out.glob(f"driving_recorded_{p}.csv*")), low_memory=False)
        f = analysis.what_differs(d.assign(failure=d.failure.fillna("")))
        who = sorted(set(d.case[f.drop(columns="steering").any(axis=1)]))
        saved[p] = d
        tasks += [(p, rows.loc[c].to_dict()) for c in who]
    print(f"{len(tasks)} runs to look at", flush=True)
    t = pd.DataFrame([x for r in same5a.spread(look, tasks, min(a.workers, max(len(tasks), 1)), "runs") for x in r]).sort_values(["case", "by", "backend"])
    bad = []
    for p, d in saved.items():
        x = t[(t.by == p) | ((t.by == "none") & (p == "sb3"))]
        x = x[x.backend != "exact"]
        columns = [c for c in d if c in x and c != "accepted"]
        bad += noise5a.unlike(x[columns], d[columns], by=("case", "by", "backend"))
    if bad:
        sys.exit(f"error: driven again, these runs are not those of the comparison: {bad}")
    t.to_csv(out / "differences.csv", index=False, float_format="%.6g")
    print(t[["case", "by", "backend", "failure", "outcome", "time_s", "steps", "steer_off", "position_off", "first_t", "first_error_a", "first_error", "first_polished_a", "first_polished", "error_max"]].to_string())


if __name__ == "__main__":
    main()
