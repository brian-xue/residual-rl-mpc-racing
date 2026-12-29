"""The same control problems with both dynamics, offline (docs/phase5c.md, configs/phase5c.yaml "same_problems"). Not timed, 8 processes, about two minutes:

    PYTHONPATH=. uv run python results/phase5c/problems.py --out runs/phase5c

C drives. At every control step C and S get what it got: the measured state, the commands in force and C's last solution. So both linearise at the same points, but for the
rounding of the state after the delay. Their QPs are solved exactly, and by their own solvers one after the other, as in a lap: ``iterations`` and ``code`` come from those.

Exactly: where the attempt without limits is accepted, that is the solution to 1e-13 (docs/phase5b.md, "The same problems, offline"). Everywhere else dense linear algebra with the
limits that OSQP finds at 1e-11, by the class ``Exact`` of Phase V-B.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402
import points  # noqa: E402


class Exact(points.replay.Exact):
    def gain(self, A):  # not needed here, and slow
        return float("nan")


def first_input(exact, qp, code, found):
    if code == 0:
        return found[1][0], float("nan")
    e = exact.solve(qp)
    return e["x"][7 * exact.N: 7 * exact.N + 2], e["exact_error"]


def task_(task) -> list[dict]:
    from pilot import optin, structured

    rows = []
    for what, run, mpc, log in points.runs_of(task):
        m = {k: points.replay.fresh(mpc, c) for k, c in (("C", optin.EqualitySlipMPC), ("S", structured.StructuredSlipMPC))}
        exact = Exact(m["C"])
        for i, s in enumerate(mpc.kept):
            qp, r = {}, dict(set=what, run=run, step=i, v=s.x[4], beta=s.x[2])
            for k, x in m.items():
                qp[k] = points.problem(x, s)[0]
                found, _ = x.answer(qp[k].copy())
                r[f"code_{k}"], r[f"iterations_{k}"], r[f"polished_{k}"] = x.code, x.iterations, x.polished
                u, error = first_input(exact, qp[k], x.code, found)
                r[f"exact_error_{k}"] = error
                full = None if found is None else x.full(found)[0]
                r[f"steer_{k}"], r[f"accel_{k}"] = u
                r[f"inexact_{k}"] = float("nan") if full is None else abs(full[7 * x.N] - u[0])
            a, b = qp["C"], qp["S"]
            r.update(state=np.abs(a.z0 - b.z0).max(), Phi=np.abs(a.Phi - b.Phi).max(), Gam=np.abs(a.Gam - b.Gam).max(), w=np.abs(a.w - b.w).max(), steer=abs(r.pop("steer_C") - r.pop("steer_S")), accel=abs(r.pop("accel_C") - r.pop("accel_S")))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--few", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = points.replay.tasks(list(points.base.scenarios()))
    d = pd.DataFrame([r for x in points.same5a.spread(task_, t[:: 20 if a.few else 1], a.workers, "problems") for r in x]).sort_values(["set", "run", "step"])
    d.to_csv(out / "problems.csv.xz", index=False, float_format="%.4g")
    for name, g in [*d.groupby("set"), ("all", d)]:
        print(name, len(g), "| matrices", g[["state", "Phi", "Gam", "w"]].max().round(10).to_dict(), "| exact command: steer", g.steer.max(), "accel", g.accel.max(), "p99", g.steer.quantile(0.99),
              "| accepted", {k: int((g[f"code_{k}"] == 0).sum()) for k in "CS"}, "other code", int((g.code_C != g.code_S).sum()), "| iterations", {k: int(g[f"iterations_{k}"].sum()) for k in "CS"},
              "| inexact", {k: int((g[f"inexact_{k}"] > 1e-6).sum()) for k in "CS"}, "| exact_error", g[["exact_error_C", "exact_error_S"]].max().to_dict())


if __name__ == "__main__":
    main()
