"""Why does a run end differently? Every recorded hard case that S, F or the control H changes, looked at step by step (docs/phase5c.md).

    PYTHONPATH=. uv run python results/phase5c/afterwards.py --out runs/phase5c          # after driving.py: differences.csv
    PYTHONPATH=. uv run python results/phase5c/afterwards.py --far --out runs/phase5c    # runs that end alike, but were more than 1 mm or 1e-4 rad apart: deviations.csv

As in Phase V-B (results/phase5b/afterwards.py): looked at is every run with another outcome, kind of failure, safety verdict, number of solver failures or of control steps, time at the end
or lap time than C. It is driven again by all four. What driving.py saved about it has to come out again, every value, or nothing is written.

And it is driven twice more with every QP solved exactly by dense linear algebra: ``exact C`` with the dynamics of C and ``exact S`` with those of S. These two have no solver tolerance: what
sets them apart is the dynamics alone, 1e-7 in the matrices.

``first_...``  the first step in which the commands of the two runs are further apart than the exact solutions of their two problems, by more than ten times and by more than 1e-6 rad or
               1e-4 m/s^2: there a solver sets them apart. ``first_error_c`` and ``first_error``: how far the command of C and that of the other one are from the exact one of their own problem.
               ``first_before``: how far apart the two cars were at that step [m]. ``first_slip``: how far the car slides there [rad].
``stop_...``   the first step in which the wheels of the two cars are at least 100 times further apart than any two commands before it were, and by more than 1e-5 rad: there the simulated car
               sets them apart. ``stop_command``: how far the command before it was from the steering stop [rad].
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
import points  # noqa: E402

noise5a, same5a = V.load("phase5a_noise", "results/phase5a/noise.py"), points.same5a
STEER, ACCEL = 1e-6, 1e-4
WHO = (*V.BACKENDS, V.CONTROL, "exact C", "exact S")


def noted(cls, exactly=False):
    """The class, noting what it answered to every QP, and what the exact answer is. ``exactly``: with that one in the place of its own."""

    class Noted(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.said, self.truth, self.referee = [], [], points.replay.Exact(self)
            self.referee.gain = lambda A: np.nan  # not needed here, and slow

        def answer(self, qp):
            e = self.referee.solve(qp.copy())
            if exactly:
                self.code, found = -1, ((e["x"], e["y"]), 0.0)
            else:
                found = super().answer(qp)
            at = slice(7 * self.N, 7 * self.N + 2)
            u = [np.nan, np.nan] if found[0] is None else self.full(found[0])[0][at]
            self.said.append((*u, self.code, self.iterations, self.polished))
            self.truth.append(e["x"][at])
            return found

    return Noted


class Driver(points.Driver):
    def controller(self, cfg):
        exactly, letter = self.variant.startswith("exact"), self.variant[-1]
        self.made = c = V.make(letter, cfg, self.seed, self.policy if self.seed is not None else None)
        b = getattr(c, "base", c)
        b.mpc_class = noted(b.mpc_class, exactly)
        return c


def look(row) -> list[dict]:
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    seed, s = row["controller"].partition(":")[2], setup_of(row)
    track, out, first = same5a.on_rust(track_of(s)), [], None
    for v in WHO:
        d = Driver(v, int(seed) if seed else None, "numpy")
        r, pushes = d.drive(s, track)
        m, log = getattr(d.made, "base", d.made).mpc, r.log
        said, exact = np.array(m.said, float), np.array(m.truth)
        assert len(said) == len(log)
        first = first or (r, said, exact)
        about = dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], by="numpy" if seed else "none", mu_scale=row["mu_scale"], backend=v, saved_failure=row["failure"] or "",
                     **same5a.judged(row, s, track, r, pushes), **same5a.against(first[0], r), track=row["track"], direction=row["direction"], beta_max=r.metrics["beta_max"])
        error = np.abs(said[:, :2] - exact)
        about.update(accepted=int((said[:, 2] == 0).sum()), error_max=np.nanmax(error[:, 0]), inexact=int((error[:, 0] > STEER).sum()))
        if v != "C":
            n = min(len(log), len(first[0].log))
            a, b = np.abs(said[:n, :2] - first[1][:n, :2]), np.abs(exact[:n] - first[2][:n])
            apart = ((a > 10 * b) & (a > [STEER, ACCEL])).any(axis=1)
            place = np.hypot(log.x[:n] - first[0].log.x[:n], log.y[:n] - first[0].log.y[:n]).to_numpy()
            over = np.flatnonzero(place > 1e-3)
            wheel, command = (np.abs(log[c][:n].to_numpy() - first[0].log[c][:n].to_numpy()) for c in ("delta", "delta_cmd"))
            before = np.r_[0.0, np.maximum.accumulate(command)[:-1]]
            jump = np.flatnonzero((wheel > 100 * before) & (wheel > 1e-5))
            if len(jump):
                j = int(jump[0])
                about.update(stop_t=log.t.iloc[j], stop_wheel=wheel[j], stop_before=before[j], stop_command=m.p["s_max"] - abs(log.delta_cmd.iloc[j - 1]))
            about.update(over_1_mm_t=log.t.iloc[over[0]] if len(over) else np.nan)
            if apart.any() and not v.startswith("exact"):
                k = int(apart.argmax())
                about.update(first_t=log.t.iloc[k], first_steer=a[k, 0], first_exact=b[k, 0], first_error_c=np.abs(first[1][k, 0] - first[2][k, 0]), first_error=error[k, 0], first_polished_c=int(first[1][k, 4]), first_polished=int(said[k, 4]),
                             first_iterations_c=int(first[1][k, 3]), first_iterations=int(said[k, 3]), first_code=int(said[k, 2]), first_before=place[k], first_slip=abs(log.slip.iloc[k]))
        out.append(about)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--far", action="store_true", help="the runs that end alike, but were far apart")
    ap.add_argument("--cases", nargs="*", help="look at these instead, and write nothing. To try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    rows = same5a.recorded_rows()
    rows = rows.astype(object).where(rows.notna(), None).set_index("case", drop=False)
    d = pd.read_csv(out / "driving_recorded.csv.xz", low_memory=False)
    f = analysis.what_differs(d.assign(failure=d.failure.fillna("")).reset_index(drop=True))
    other = f.drop(columns="steering").any(axis=1).to_numpy()
    who = a.cases or sorted(set(d.case[other]) if not a.far else set(d.case[(d.position_off > 1e-3) | (d.steer_off > 1e-4)]) - set(d.case[other]))
    print(f"{len(who)} runs to look at", flush=True)
    t = pd.DataFrame([x for r in same5a.spread(look, [rows.loc[c].to_dict() for c in who], min(a.workers, max(len(who), 1)), "runs") for x in r])
    if len(t):
        x = t[~t.backend.str.startswith("exact")]
        bad = noise5a.unlike(x[[c for c in d if c in x and c != "accepted"]], d[[c for c in d if c in x and c != "accepted"]], by=("case", "backend"))
        if bad:
            sys.exit(f"error: driven again, these runs are not those of the comparison: {bad}")
        print(t[["case", "by", "backend", "failure", "outcome", "time_s", "steps", "steer_off", "position_off", "over_1_mm_t", *[c for c in ("first_t", "first_error_c", "first_error") if c in t], "inexact", "error_max", *[c for c in t if c.startswith("stop_")]]].to_string())
    if not a.cases:
        t.to_csv(out / ("deviations.csv" if a.far else "differences.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
