"""Why are two runs far apart that end in the same way? A supplement to afterwards.py, made for the review (docs/phase5b.md, "Far apart, but the same end").

    PYTHONPATH=. uv run python results/phase5b/deviations.py          # six minutes. Writes deviations.csv and deviation_steps.csv.xz in raw/, and nothing else

afterwards.py looked at the runs that end otherwise. Here are those that do not, neither in outcome, verdict and failure nor in steps and times, and in which the
car of B, C or D was more than 3 cm from that of A at the same control step. They are driven again, and what driving.py saved about them has to come out again.
Then parts of the solvers are exchanged for the exact solution (dense linear algebra, replay.py), to see which part the distance comes from:

``exact``     every QP solved exactly.
``attempts``  C or D, but every QP that OSQP solved is solved exactly. What is left of the solver is the attempt without limits. How far is that from ``exact``?
``alone``     exact solutions, but in one step the solution of A, and once more with that of the other one. How far do these two runs get apart? All that happens
              to them after that step is the car and the controller, no solver. ``first_alone`` is for the first step in which the commands are further apart than
              the exact ones (as in afterwards.py), ``worst_alone`` for the step with the largest error of either.

deviation_steps.csv.xz has every control step of the runs of A and of the other one: distance, difference of the steering commands, errors of both, who solved it.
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
import afterwards  # noqa: E402
import analysis  # noqa: E402
import backends as V  # noqa: E402
import replay  # noqa: E402

same5a, STEER, ACCEL = replay.same5a, afterwards.STEER, afterwards.ACCEL
FAR = 0.03  # [m]


def watched(cls, change):
    """The class, keeping what it was asked and what it answered. ``change(mpc, k, qp)`` may give another solution for step ``k``."""

    class Watched(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.kept, self.said, self.gave, self.referee = [], [], [], replay.Exact(self)

        def exact(self, qp):
            e = self.referee.solve(qp)
            return e["x"], e["y"]

        def answer(self, qp):
            self.kept.append(qp.copy())
            found, spent = super().answer(qp)
            other = change(self, len(self.kept) - 1, qp) if change else None
            found = found if other is None else other
            x = np.full(self.nx, np.nan) if found is None else self.full(found)[0].copy()
            self.said.append((*x[7 * self.N: 7 * self.N + 2], self.code, self.iterations, self.polished))
            self.gave.append(None if found is None else tuple(np.array(v) for v in self.full(found)))
            return found, spent

    return Watched


class Driver(replay.Driver):
    """A backend, with ``change`` in the run itself but not in the undisturbed one that tells when a push is over."""

    def __init__(self, letter, seed, policy, change=None):
        super().__init__(letter, seed, policy)
        self.change, self.main = change, None

    def drive(self, s, track):
        self.main = s
        r, pushes = super().drive(s, track)
        return r, pushes, getattr(self.made, "base", self.made).mpc

    def run(self, s, *a, **k):
        self.live = s is self.main
        return super().run(s, *a, **k)

    def controller(self, cfg):
        from pilot import optin

        c = super().controller(cfg)
        base = getattr(c, "base", c)
        base.mpc_class = watched(optin.OptInSlipMPC if self.variant == "A" else base.mpc_class, self.change if self.live else None)
        return c


def apart(a, b) -> np.ndarray:
    n = min(len(a.log), len(b.log))
    return np.hypot(a.log.x.to_numpy()[:n] - b.log.x.to_numpy()[:n], a.log.y.to_numpy()[:n] - b.log.y.to_numpy()[:n])


def look(task) -> tuple[list, list, list]:
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    policy, row, letters = task
    seed, s = row["controller"].partition(":")[2], setup_of(row)
    seed, track = int(seed) if seed else None, same5a.on_rust(track_of(s))
    who = dict(case=row["case"], by=policy if seed is not None else "none")
    always = lambda mpc, k, qp: mpc.exact(qp)  # noqa: E731
    ra, pushes, ma = Driver("A", seed, policy).drive(s, track)
    exact = Driver("A", seed, policy, always).drive(s, track)[0]
    refer = lambda m: np.array([m.referee.solve(q)["x"][140:142] for q in m.kept])  # noqa: E731
    sa, ea = np.array(ma.said), refer(ma)
    out, steps, again = [], [], [dict(**who, backend="A", **same5a.judged(row, s, track, ra, pushes), **same5a.against(ra, ra))]
    for b in letters:
        r, pushes, m = Driver(b, seed, policy).drive(s, track)
        again.append(dict(**who, backend=b, **same5a.judged(row, s, track, r, pushes), **same5a.against(ra, r)))
        sb, eb = np.array(m.said), refer(m)
        n = min(len(sa), len(sb))
        errors, d = [np.abs(x[:n, :2] - e[:n]) for x, e in ((sa, ea), (sb, eb))], apart(ra, r)
        a, own = np.abs(sa[:n, :2] - sb[:n, :2]), np.abs(ea[:n] - eb[:n])
        split = ((a > 10 * own) & (a > [STEER, ACCEL])).any(axis=1)
        about = dict(**who, backend=b, kind=row["kind"], mu_scale=row["mu_scale"], outcome=again[-1]["outcome"], safe=again[-1]["safe"], time_s=again[-1]["time_s"], steps=n, position_off=d.max(), steer_off=again[-1]["steer_off"],
                     from_exact_a=apart(exact, ra).max(), from_exact=apart(exact, r).max(), accepted=int((sb[:, 2] == 0).sum()), accepted_error=float(np.nanmax(np.where(sb[:n, 2] == 0, errors[1][:, 0], 0.0))),
                     inexact_a=int((errors[0][:, 0] > STEER).sum()), inexact=int((errors[1][:, 0] > STEER).sum()))
        if b in "CD":
            left = Driver(b, seed, policy, lambda mpc, k, qp: None if mpc.code == 0 else mpc.exact(qp)).drive(s, track)[0]
            about["attempts_only"] = apart(exact, left).max()
        def alone(k) -> dict:
            """Exact solutions, but in step ``k`` once that of A and once that of the other: how far apart are these two runs?"""
            one = [Driver("A", seed, policy, lambda mpc, i, qp, x=x: x if i == k else mpc.exact(qp)).drive(s, track)[0] for x in (ma.gave[k], m.gave[k])]
            return dict(alone=apart(*one).max(), alone_steer=same5a.against(*one)["steer_off"])

        def step(k) -> dict:
            return dict(step=k, t=r.log.t.iloc[k], slip=abs(r.log.slip.iloc[k]), code=int(sb[k, 2]), error_a=errors[0][k, 0], error=errors[1][k, 0], accel_error_a=errors[0][k, 1], accel_error=errors[1][k, 1], iterations_a=int(sa[k, 3]),
                        iterations=int(sb[k, 3]), polished_a=int(sa[k, 4]), polished=int(sb[k, 4]), before=d[: k + 1].max())

        if split.any():
            first, worst = int(split.argmax()), int(np.maximum(errors[0][:, 0], errors[1][:, 0]).argmax())
            x = {**step(first), **alone(first)}
            y = x if worst == first else {**step(worst), **alone(worst)}
            about.update({f"first_{k}": v for k, v in x.items()} | {f"worst_{k}": v for k, v in y.items()})
        out.append(about)
        steps.append(pd.DataFrame(dict(**who, backend=b, step=np.arange(n), t=r.log.t.to_numpy()[:n], position_apart=d[:n], steer_apart=np.abs(ra.log.delta_cmd.to_numpy()[:n] - r.log.delta_cmd.to_numpy()[:n]), slip=r.log.slip.to_numpy()[:n],
                                       error_a=errors[0][:, 0], error=errors[1][:, 0], code=sb[:n, 2].astype(int), iterations_a=sa[:n, 3].astype(int), iterations=sb[:n, 3].astype(int), polished_a=sa[:n, 4].astype(int), polished=sb[:n, 4].astype(int))))
    return out, steps, again


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=str(HERE / "raw"), help="where driving.py saved its results")
    ap.add_argument("--out", help="default: the same place")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--only", help="one case, to look at")
    a = ap.parse_args()
    if a.only and not a.out:
        ap.error("--only needs --out: the saved results are those of all cases")
    raw = pathlib.Path(a.raw)
    out = pathlib.Path(a.out or raw)
    rows = same5a.recorded_rows()
    rows = rows.astype(object).where(rows.notna(), None).set_index("case", drop=False)
    saved, tasks = {}, []
    for p in V.C["same_driving"]["policies"]:
        d = saved[p] = pd.read_csv(next(raw.glob(f"driving_recorded_{p}.csv*")), low_memory=False)
        d = d.assign(failure=d.failure.fillna(""))
        same = ~analysis.what_differs(d).drop(columns="steering").any(axis=1)
        for case, x in d[same & (d.position_off > FAR)].groupby("case"):
            tasks += [(p, rows.loc[case].to_dict(), [b]) for b in sorted(x.backend) if a.only in (None, case)]
    print(f"{len(tasks)} runs in {len({t[1]['case'] for t in tasks})} cases", flush=True)
    found = list(same5a.spread(look, tasks, min(a.workers, len(tasks)), "runs"))
    again, bad = pd.DataFrame([x for f in found for x in f[2]]).drop_duplicates(["case", "by", "backend"]), []
    for p, d in saved.items():
        x = again[(again.by == p) | ((again.by == "none") & (p == "sb3"))]
        columns = [c for c in d if c in x]
        bad += afterwards.noise5a.unlike(x[columns], d[columns], by=("case", "by", "backend"))
    if bad:
        sys.exit(f"error: driven again, these runs are not those of the comparison: {bad}")
    t = pd.DataFrame([x for f in found for x in f[0]]).sort_values(["position_off", "case", "by", "backend"], ascending=[False, True, True, True])
    t.to_csv(out / "deviations.csv", index=False, float_format="%.6g")
    pd.concat([x for f in found for x in f[1]]).sort_values(["case", "by", "backend", "step"]).to_csv(out / "deviation_steps.csv.xz", index=False, float_format="%.6g")
    print(t.to_string())


if __name__ == "__main__":
    main()
