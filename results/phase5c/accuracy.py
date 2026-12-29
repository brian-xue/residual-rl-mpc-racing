"""How exact is every way? Against 50 digits (docs/phase5c.md, configs/phase5c.yaml "accuracy"). Not timed, several processes. First ``record``, then the others in any order:

    PYTHONPATH=. uv run python results/phase5c/accuracy.py record --out runs/phase5c      # the linearisation points of the laps and hard cases
    PYTHONPATH=. uv run python results/phase5c/accuracy.py points --out runs/phase5c      # Phi, Gam, w and the state after the delay
    PYTHONPATH=. uv run python results/phase5c/accuracy.py horizon --out runs/phase5c     # 20 stages one after the other

The reference is written from the equations of ``SlipMPC.f`` and shares no code with pilot/dynamics.py: the model in 60 digits, forward differences with a step of 1e-28, whose
error is far below 50 digits' worth of double precision, and the exponential of the full 8 x 8 matrix by a Taylor series with halving. It knows nothing of the chain, of phi functions or
of the 2 x 2 block.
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
from mpmath import mp, mpf  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402
import points  # noqa: E402
import ways  # noqa: E402

A, KEYS = V.C["accuracy"], ("mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I")
WAYS = ("today", "N1", "N2", "S", "T_4", "T_8", "T_12", "E eigenvalues", "E inverse")
mp.dps = 60


# --------------------------------------------------------------------------------------------------------------------- the reference
def f(x, u, kap, p):
    """The model of ``SlipMPC.f`` in 60 digits. Written again, on purpose."""
    mu, cf, cr, lf, lr, h, m, inertia = p
    _, e_psi, beta, r, v = x
    delta, a = u
    v = max(v, mpf(0.5))
    L, g = lf + lr, mpf(9.81)
    fzf, fzr = m * (g * lr - a * h) / L, m * (g * lf + a * h) / L
    fyf, fyr = mu * cf * fzf * (delta - beta - lf * r / v), mu * cr * fzr * (-beta + lr * r / v)
    return [v * mp.sin(e_psi + beta), r - v * kap, (fyf + fyr) / (m * v) - r, (lf * fyf - lr * fyr) / inertia, a]


def matrix(x, u, kap, p):
    """[A B c] (5 x 8), as today's code defines it: forward differences, here with a step of 1e-28."""
    h, f0 = mpf(10) ** -28, f(x, u, kap, p)
    cols = []
    for i in range(7):
        y = [*x, *u]
        y[i] += h
        cols.append([(b - a) / h for a, b in zip(f0, f(y[:5], y[5:], kap, p))])
    c = [f0[j] - sum(cols[i][j] * (x[i] if i < 5 else u[i - 5]) for i in range(7)) for j in range(5)]
    return [[cols[i][j] for i in range(7)] + [c[j]] for j in range(5)]


def exponential(M, T):
    """The first five rows of exp([M; 0] T), 5 x 8. The three rows below stay those of the unit matrix, so a product needs 5 x 5 x 8 terms."""
    n = max(0, int(mp.ceil(mp.log(max(sum(abs(x) for x in row) for row in M) * T, 2))) + 4)
    M = [[x * T / 2**n for x in row] for row in M]
    mul = lambda X, Y: [[sum(X[i][k] * Y[k][j] for k in range(5) if X[i][k]) + (X[i][j] if j >= 5 else 0) for j in range(8)] for i in range(5)]  # noqa: E731, Y is [Y; 0 I]
    first = lambda X, Y: [[sum(X[i][k] * Y[k][j] for k in range(5) if X[i][k]) for j in range(8)] for i in range(5)]  # noqa: E731, Y is [Y; 0 0]
    E, term, k = [[x + (i == j) for j, x in enumerate(row)] for i, row in enumerate(M)], M, 1
    while max(abs(x) for row in term for x in row) > mpf(10) ** -58:
        k += 1
        term = [[x / k for x in row] for row in first(term, M)]
        E = [[a + b for a, b in zip(r, s)] for r, s in zip(E, term)]
    for _ in range(n):
        E = mul(E, E)
    return E


def reference(x, u, kap, T, p):
    x, u = [mpf(float(a)) for a in x], [mpf(float(a)) for a in u]
    return exponential(matrix(x, u, mpf(float(kap)), p), mpf(float(T)))


def apply(E, x, u):
    y = [*x, *u, mpf(1)]
    return [sum(E[i][j] * y[j] for j in range(8)) for i in range(5)]


# ------------------------------------------------------------------------------------------------------------------------- the points
def record_task(task) -> dict:
    out = dict(X=[], U=[], kap=[], horizons=[])
    for what, run, mpc, _ in points.runs_of(task):
        mpc_ = points.replay.fresh(mpc, type(mpc).__mro__[1])
        for i, s in enumerate(mpc.kept):
            _, (X, U, kap, T), _ = points.problem(mpc_, s)
            out["X"].append(X), out["U"].append(U), out["kap"].append(kap)
            out["horizons"].append((what, run, i))
    return {k: np.array(v) if k != "horizons" else v for k, v in out.items()}


def wide(n, rng, p):
    v = rng.uniform(0, 20, n)
    v[: n // 3] = rng.uniform(0, 1, n // 3)
    sg = lambda x: rng.uniform(-x, x, n)  # noqa: E731
    return np.c_[sg(1.0), sg(1.5), sg(1.2), sg(15.0), v], np.c_[sg(0.4189), sg(p["a_max"])], sg(1.5)


def built(n, rng, p):
    """Points where other closed forms divide by zero, and the clamp."""
    from pilot import dynamics

    par, (X, U, kap) = dynamics.parameters(p), wide(n, rng, p)
    lf, lr, m, inertia, front, rear, fa, ra = par

    def s(v, a):
        kf, kr = front + fa * a, rear + ra * a
        return -(kf + kr) / (m * v), (lr * kr - lf * kf) / (m * v * v) - 1.0, (lr * kr - lf * kf) / inertia, -(lf * lf * kf + lr * lr * kr) / (inertia * v)

    det = lambda v, a: (lambda q: q[0] * q[3] - q[1] * q[2])(s(v, a))  # noqa: E731
    disc = lambda v, a: 0.25 * (s(v, a)[0] - s(v, a)[3]) ** 2 + s(v, a)[1] * s(v, a)[2]  # noqa: E731
    kind = np.array(["S singular", "equal eigenvalues", "clamp"])[np.arange(n) % 3]
    off = np.array([0.0, 1e-12, 1e-8, 1e-4])[(np.arange(n) // 3) % 4] * rng.choice([-1.0, 1.0], n)
    for i in range(n):
        if kind[i] == "clamp":
            X[i, 4] = 0.5 + off[i]
            continue
        g = det if kind[i] == "S singular" else disc
        while True:
            a = rng.uniform(-9.5, -1.0) if kind[i] == "S singular" else rng.uniform(-2.0, 9.5)
            grid = np.linspace(0.6, 20, 400)
            y = np.array([g(v, a) for v in grid])
            at = np.flatnonzero(y[:-1] * y[1:] < 0)
            if len(at):
                lo, hi = grid[at[0]], grid[at[0] + 1]
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if g(lo, a) * g(mid, a) > 0 else (lo, mid)
                X[i, 4], U[i, 1] = lo * (1 + off[i]), a
                break
    return X, U, kap, kind


# ---------------------------------------------------------------------------------------------------------------------- comparing
def an_mpc():
    from pilot.control import make_controller
    from pilot.runner import load_config

    c = make_controller("slip-mpc", load_config(), mpc_backend="structured")
    c.reset(None)
    return c.mpc


def points_task(task) -> list[dict]:
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    where, X, U, kap, kinds = task
    mpc = an_mpc()
    W, p, rows = {n: w for n, w in ways.ways(mpc).items() if n in WAYS}, [mpf(float(mpc.p[k])) for k in KEYS], []
    for i in range(len(X)):
        for T in A["intervals"]:
            E = reference(X[i], U[i], kap[i], T, p)
            x1 = apply(E, [mpf(float(a)) for a in X[i]], [mpf(float(a)) for a in U[i]])
            size = np.array([[max(1.0, abs(float(e))) for e in row] for row in E])
            for n, w in W.items():
                Phi, Gam, c = w.stages(X[i:i + 1].copy(), U[i:i + 1].copy(), kap[i:i + 1].copy(), T)
                mine, d1 = np.concatenate([Phi[0], Gam[0], c[0][:, None]], 1), w.delay(X[i].copy(), U[i].copy(), float(kap[i]), T)
                off = np.array([[abs(float(mpf(float(mine[j, k])) - E[j][k])) if np.isfinite(mine[j, k]) else np.inf for k in range(8)] for j in range(5)]) / size
                late = max(abs(float(mpf(float(a)) - b)) / max(1.0, abs(float(b))) if np.isfinite(a) else np.inf for a, b in zip(d1, x1))
                j, k = np.unravel_index(off.argmax(), off.shape)
                rows.append(dict(where=where, kind=kinds[i], T=T, way=n, v=X[i, 4], a=U[i, 1], beta=X[i, 2], r=X[i, 3], entry=off.max(), row=int(j), column=int(k), in_speed=off[:, 4].max(), elsewhere=np.delete(off, [4, 7], 1).max(), delay=late))
    return rows


def horizon_task(task) -> list[dict]:
    """20 stages one after the other, with the solution's own commands: every way in its own arithmetic, and the reference in 60 digits. And the nonlinear model, for scale."""
    from scipy.integrate import solve_ivp

    from pilot.mpc import SlipMPC

    warnings.simplefilter("ignore")
    mpc, rows = an_mpc(), []
    W, p = {n: w for n, w in ways.ways(mpc).items() if n in ("today", "N1", "S", "T_4", "T_8")}, [mpf(float(mpc.p[k])) for k in KEYS]
    for who, X, U, kap in task:
        T, ref, exact = 0.05, [mpf(float(a)) for a in X[0]], []
        for k in range(len(X)):
            ref = apply(reference(X[k], U[k], kap[k], T, p), ref, [mpf(float(a)) for a in U[k]])
            exact.append(ref)
        true, y = [], X[0].copy()
        for k in range(len(X)):
            y = solve_ivp(lambda t, z: SlipMPC.f(mpc, z, U[k], kap[k]), (0, T), y, method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]  # noqa: B023
            true.append(y)
        size = np.array([[max(1.0, abs(float(b))) for b in x] for x in exact])
        for n, w in W.items():
            Phi, Gam, c = w.stages(X.copy(), U.copy(), kap.copy(), T)
            x, off = X[0].copy(), []
            for k in range(len(X)):
                x = Phi[k] @ x + Gam[k] @ U[k] + c[k]
                off.append([abs(float(mpf(float(a)) - b)) for a, b in zip(x, exact[k])])
            e = np.array(off) / size
            rows.append(dict(zip(("set", "run", "step"), who)) | dict(way=n, stage_1=e[0].max(), stage_10=e[9].max(), stage_20=e[-1].max(), largest=e.max()))
        e = np.abs(np.array(true) - np.array(exact, float)) / size
        rows.append(dict(zip(("set", "run", "step"), who)) | dict(way="nonlinear model", stage_1=e[0].max(), stage_10=e[9].max(), stage_20=e[-1].max(), largest=e.max()))
    return rows


def part_record(out, a, few):
    rec = points.same5a.spread(record_task, points.replay.tasks(list(points.base.scenarios()))[:: few], a.workers, "recording")
    rec.sort(key=lambda r: r["horizons"][0])  # they finish in any order
    X, U, kap, who = np.concatenate([r["X"] for r in rec]), np.concatenate([r["U"] for r in rec]), np.concatenate([r["kap"] for r in rec]), [h for r in rec for h in r["horizons"]]
    np.savez(out / "accuracy_recorded.npz", X=X, U=U, kap=kap, who=np.array(who, str))
    x, u = X.reshape(-1, 5), U.reshape(-1, 2)
    q = [0, 0.01, 0.5, 0.99, 1]
    d = pd.DataFrame({n: np.quantile(v, q) for n, v in (("e_y", x[:, 0]), ("e_psi", x[:, 1]), ("beta", x[:, 2]), ("r", x[:, 3]), ("v", x[:, 4]), ("delta", u[:, 0]), ("a", u[:, 1]), ("kappa", kap.ravel()))}, index=q)
    d.to_csv(out / "accuracy_range.csv", index_label="quantile", float_format="%.4g")
    print("control steps", len(X), "linearisation points", len(x), "\n", d.to_string())


def recorded(out):
    z = np.load(out / "accuracy_recorded.npz")
    return z["X"], z["U"], z["kap"], z["who"]


def part_points(out, a, few):
    (X, U, kap, _), rng = recorded(out), np.random.default_rng([V.C["seed"], 1])
    flat, p, tasks = (X.reshape(-1, 5), U.reshape(-1, 2), kap.reshape(-1)), an_mpc().p, []
    i = rng.choice(len(flat[0]), A["points"]["recorded"] // few, replace=False)
    # half of them at random, half where the driving is most extreme: slowest, most sideslip, most yaw rate
    n = len(i) // 2
    order = [np.argsort(flat[0][:, 4]), np.argsort(-np.abs(flat[0][:, 2])), np.argsort(-np.abs(flat[0][:, 3]))]
    i[:n] = np.concatenate([o[: 10 * n: 10] for o in order])[rng.permutation(3 * n)[:n]]
    b = built(A["points"]["built"] // few, rng, p)
    for where, (x, u, k), kinds in (("recorded", [z[i] for z in flat], [""] * len(i)), ("wide", wide(A["points"]["wide"] // few, rng, p), None), ("built", b[:3], b[3])):
        kinds = [""] * len(x) if kinds is None else list(kinds)
        tasks += [(where, x[j:j + 40], u[j:j + 40], k[j:j + 40], kinds[j:j + 40]) for j in range(0, len(x), 40)]
    d = pd.DataFrame([r for x in points.same5a.spread(points_task, tasks, a.workers, "points") for r in x]).sort_values(["where", "way", "T", "v", "a", "beta"])
    d.to_csv(out / "accuracy_points.csv.xz", index=False, float_format="%.4g")
    print(d.groupby(["where", "way"])[["entry", "in_speed", "elsewhere", "delay"]].agg(["median", "max"]).to_string())


def part_horizon(out, a, few):
    (X, U, kap, who), rng = recorded(out), np.random.default_rng([V.C["seed"], 2])
    todo = [(who[j], X[j], U[j], kap[j]) for j in rng.choice(len(X), A["horizon"] // few, replace=False)]
    e = pd.DataFrame([r for x in points.same5a.spread(horizon_task, [todo[j:j + 5] for j in range(0, len(todo), 5)], a.workers, "horizons") for r in x]).sort_values(["set", "run", "step", "way"])
    e.to_csv(out / "accuracy_horizon.csv", index=False, float_format="%.4g")
    print(e.groupby("way")[["stage_1", "stage_10", "stage_20", "largest"]].agg(["median", "max"]).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=("record", "points", "horizon"))
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--few", action="store_true", help="a small sample, to try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"record": part_record, "points": part_points, "horizon": part_horizon}[a.part](out, a, 20 if a.few else 1)


if __name__ == "__main__":
    main()
