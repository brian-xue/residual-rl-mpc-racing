"""What every way costs, on real linearisation points (docs/phase5c.md, configs/phase5c.yaml "prototypes"). One process, the ways in turns, about a minute:

    PYTHONPATH=. uv run python results/phase5c/prototypes.py --out runs/phase5c

The calls are those that a controller makes from Python: arrays in, new arrays out. ``parts``: what the calls consist of, today and in the closed form."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402
from scipy.linalg import expm  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402
import points  # noqa: E402
import ways  # noqa: E402

from pilot import dynamics as D  # noqa: E402

base, ROUNDS = points.base, 15


def inputs(every=10):
    """(an MPC, linearisation points of every 10th control step, inputs of its delay compensation) of the four laps "few", driven by C without the residual."""
    kept, mpc = [], None
    for t in points.replay.tasks(base.C["few"]):
        if t[0] == "lap" and t[2] is None:
            for *_, mpc, _ in points.runs_of(t):
                kept += [points.problem(mpc, s)[1:] for s in mpc.kept[::every]]
    return points.replay.fresh(mpc, type(mpc).__mro__[1]), [k[0] for k in kept], [k[1] for k in kept]


def per_call(f, args, inner=1) -> float:
    """[us]"""
    t = time.perf_counter()
    for _ in range(inner):
        for a in args:
            f(*a)
    return (time.perf_counter() - t) / len(args) / inner * 1e6


def rounds(blocks: dict, rng) -> pd.DataFrame:
    """Every block once per round, in random order. The first round warms up."""
    rows = []
    for r in range(ROUNDS + 1):
        for n in rng.permutation(list(blocks)):
            us = per_call(*blocks[n])
            if r:
                rows.append(dict(block=str(n), round=r, us=us))
    return pd.DataFrame(rows)


@njit(error_model="numpy")
def only_jacobians(X, U, kap, par):
    s = 0.0
    for k in range(len(X)):
        m = D.model(X[k, 2], X[k, 3], X[k, 4], U[k, 0], U[k, 1], par)
        s += m[4] + m[9] + m[13] + np.sin(X[k, 1] + X[k, 2]) + np.cos(X[k, 1] + X[k, 2]) + kap[k]
    return s


@njit(error_model="numpy")
def only_phis(t, d, degree):
    s = 0.0
    for k in range(len(t)):
        x = D.phis(t[k], d[k], degree)
        s += x[0] + x[9]
    return s


@njit
def nothing(X, U, kap, T, par, Phi, Gam, w):
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mpc, S, O = inputs()
    W, rng, par = ways.ways(mpc), np.random.default_rng(V.C["seed"]), D.parameters(mpc.p)
    for w in W.values():  # compiled before anything is timed
        w.stages(*S[0]), w.delay(*O[0])
    base.wait_for_quiet()
    fast = lambda n: 20 if n[0] in "STE" else 1  # noqa: E731
    d = pd.concat([rounds({n: (w.stages, S, fast(n)) for n, w in W.items()}, rng).assign(part="20 stages"), rounds({n: (w.delay, O, fast(n)) for n, w in W.items()}, rng).assign(part="delay")])

    # what the calls consist of
    f, n = W["today"].m, 5

    def copies(X, U, kap, T):
        XX, UU, i = np.repeat(X[:, None], n + 3, 1), np.repeat(U[:, None], n + 3, 1), np.arange(n)
        XX[:, 1 + i, i] += 1e-6
        UU[:, n + 1, 0] += 1e-6
        UU[:, n + 2, 1] += 1e-6
        return XX, UU, np.repeat(kap[:, None], n + 3, 1)

    def assemble(F, X, U):
        M = np.zeros((len(X), 8, 8))
        M[:, :n, :n + 2] = np.swapaxes((F[:, 1:] - F[:, :1]) / 1e-6, 1, 2)
        for k in range(len(X)):
            J = M[k, :n, :n + 2].copy()
            M[k, :n, -1] = F[k, 0] - J[:, :n] @ X[k] - J[:, n:] @ U[k]
        return M

    C1 = [copies(*s) for s in S]
    F = [f._f_all(*c) for c in C1]
    M = [assemble(x, s[0], s[1]) * s[3] for x, s in zip(F, S)]
    Z = [m[:, 2:4, 2:4] for m in M]
    td = [(z[:, 0, 0] + z[:, 1, 1], z[:, 0, 0] * z[:, 1, 1] - z[:, 0, 1] * z[:, 1, 0]) for z in Z]
    one = [(m[0],) for m in M]
    empty = [(*s, par, np.empty((20, 5, 5)), np.empty((20, 5, 2)), np.empty((20, 5))) for s in S]
    parts = {"today: copies": (copies, S), "today: model, 160 states": (f._f_all, C1), "today: differences and affine term": (assemble, [(x, s[0], s[1]) for x, s in zip(F, S)]), "today: exponential, 20 of 8 x 8": (expm, [(m,) for m in M]),
             "delay today: model, one state": (f.f, [(x, u, k) for x, u, k, _ in O]), "delay today: exponential, one 8 x 8": (expm, one),
             "closed form: compiled call, 20 stages": (D.stages, empty, 20), "closed form: a compiled call that does nothing": (nothing, empty, 20), "closed form: derivatives, 20 stages": (only_jacobians, [(*s[:3], par) for s in S], 20),
             "closed form: phi functions, 20 stages": (only_phis, [(*x, D.DEGREE) for x in td], 20), "closed form: phi functions, degree 4": (only_phis, [(*x, 5) for x in td], 20)}
    for b in parts.values():
        b[0](*b[1][0])
    d = pd.concat([d, rounds(parts, rng).assign(part="inside")])
    d.to_csv(out / "prototypes.csv", index=False, float_format="%.5g")
    t = d.groupby(["part", "block"], sort=False).us.agg(["median", "min", "max"]).round(3)
    print(t.to_string())
    # what the matrices look like, for the report
    rho = np.array([np.abs(np.linalg.eigvals(z)).max(axis=1) for z in Z]).ravel()
    norm = np.array([np.abs(m).sum(axis=1).max(axis=1) for m in M]).ravel()
    pd.DataFrame(dict(spectral_radius=rho, norm_of_the_block=np.array([np.abs(z).sum(axis=1).max(axis=1) for z in Z]).ravel(), norm_of_8x8=norm)).describe(percentiles=[0.5, 0.99]).to_csv(out / "prototypes_matrices.csv", float_format="%.4g")
    print(pd.read_csv(out / "prototypes_matrices.csv").to_string())


if __name__ == "__main__":
    main()
