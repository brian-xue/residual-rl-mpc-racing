"""Two questions about the recorded linearisation points (docs/phase5c.md). Not timed, half a minute, after ``accuracy.py record``:

    PYTHONPATH=. uv run python results/phase5c/derivatives.py --out runs/phase5c

What does the 2 x 2 block of the model look like in driving (block.csv)? And where does the error of today's matrices come from (derivatives.csv, H3)? For that, today's finite differences, with one of the seven derivatives after the other, or all of them, replaced by the exact one. What is left of the error says how much that derivative brings.
The reference is N1 (exact derivatives and SciPy's exponential), which accuracy.py found within 1e-14 of 50 digits: a million times closer than what is looked at here."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.linalg import expm  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import accuracy  # noqa: E402
import backends as V  # noqa: E402
import ways  # noqa: E402

from pilot import dynamics as D  # noqa: E402

NAMES = ("e_y", "e_psi", "beta", "r", "v", "delta", "a")
SAMPLE, T, STEP = 20000, 0.05, 1e-6


def matrices(A, B, F0, X, U):
    M = np.zeros((len(X), 8, 8))
    M[:, :5, :5], M[:, :5, 5:7] = A, B
    M[:, :5, 7] = F0 - np.einsum("nij,nj->ni", A, X) - np.einsum("nij,nj->ni", B, U)
    return expm(M * T)[:, :5]


def block(X, U, kap, who, p) -> pd.DataFrame:
    """The block S of every stage, and the matrix of today's exponential: spectral radius, 1-norm, how often S is nearly singular or changes its kind inside a horizon."""
    rows, laps = [], np.char.startswith(who[:, 0], "laps")
    A, B, c = ways.jacobian(X.reshape(-1, 5), U.reshape(-1, 2), kap.reshape(-1), p)
    S = T * A[:, 2:4, 2:4]
    t, d = S[:, 0, 0] + S[:, 1, 1], S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
    q = 0.25 * t * t - d
    rho = np.where(q > 0, np.abs(0.5 * t) + np.sqrt(np.abs(q)), np.sqrt(np.abs(d))).reshape(len(X), -1)
    small, large = np.abs(S).sum(1).max(1).reshape(len(X), -1), T * np.abs(np.concatenate([A, B, c[:, :, None]], 2)).sum(1).max(1).reshape(len(X), -1)
    changes = lambda x: (np.sign(x.reshape(len(X), -1)[:, 1:]) != np.sign(x.reshape(len(X), -1)[:, :-1])).any(1)  # noqa: E731
    for name, i in (("laps", laps), ("hard cases", ~laps), ("all", laps | ~laps)):
        r = rho[i]
        rows.append(dict(set=name, control_steps=int(i.sum()), stages=r.size, radius_median=np.median(r), radius_max=r.max(), norm_median=np.median(small[i]), norm_max=small[i].max(), norm_8x8_median=np.median(large[i]), norm_8x8_max=large[i].max(), halved_percent=100 * (r > D.RADIUS).mean(), slowest=X[i][:, :, 4].min(),
                         unstable_percent=100 * (d.reshape(len(X), -1)[i] < 0).mean(), through_singular_percent=100 * changes(d)[i].mean(), complex_percent=100 * (q.reshape(len(X), -1)[i] < 0).mean(), through_equal_percent=100 * changes(q)[i].mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    out = pathlib.Path(ap.parse_args().out)
    X, U, kap, who = accuracy.recorded(out)
    mpc = accuracy.an_mpc()
    b = block(X, U, kap, who, mpc.p)
    b.to_csv(out / "block.csv", index=False, float_format="%.4g")
    print(b.T.to_string())
    i = np.random.default_rng([V.C["seed"], 3]).choice(X.shape[0] * X.shape[1], SAMPLE, replace=False)
    X, U, kap = X.reshape(-1, 5)[i], U.reshape(-1, 2)[i], kap.reshape(-1)[i]
    Y = np.repeat(np.c_[X, U][:, None], 8, 1)
    Y[:, np.arange(1, 8), np.arange(7)] += STEP
    F = mpc._f_all(Y[:, :, :5], Y[:, :, 5:], np.repeat(kap[:, None], 8, 1))
    J = np.swapaxes((F[:, 1:] - F[:, :1]) / STEP, 1, 2)
    A, B, c = ways.jacobian(X, U, kap, mpc.p)
    exact, M = np.concatenate([A, B], 2), np.zeros((len(X), 8, 8))
    M[:, :5, :5], M[:, :5, 5:7], M[:, :5, 7] = A, B, c
    ref, rows = expm(M * T)[:, :5], []
    size = np.maximum(1.0, np.abs(ref))
    for name, these in (("none", []), *((n, [k]) for k, n in enumerate(NAMES)), ("all", range(7))):
        G = J.copy()
        for k in these:
            G[:, :, k] = exact[:, :, k]
        off = np.abs(matrices(G[:, :, :5], G[:, :, 5:], F[:, 0], X, U) - ref) / size
        rows.append(dict(exact_derivative=name, points=len(X), entry_median=np.median(off.max((1, 2))), entry_max=off.max(), w_median=np.median(off[:, :, 7].max(1)), w_max=off[:, :, 7].max(), others_median=np.median(off[:, :, :7].max((1, 2))), others_max=off[:, :, :7].max()))
    d = pd.DataFrame(rows)
    d.to_csv(out / "derivatives.csv", index=False, float_format="%.4g")
    print(d.to_string())


if __name__ == "__main__":
    main()
