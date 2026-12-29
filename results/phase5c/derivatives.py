"""Where does the error of today's matrices come from? (docs/phase5c.md, H3). Not timed, half a minute, after ``accuracy.py record``:

    PYTHONPATH=. uv run python results/phase5c/derivatives.py --out runs/phase5c

Today's finite differences, with one of the seven derivatives after the other, or all of them, replaced by the exact one. What is left of the error says how much that derivative brings.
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

NAMES = ("e_y", "e_psi", "beta", "r", "v", "delta", "a")
SAMPLE, T, STEP = 20000, 0.05, 1e-6


def matrices(A, B, F0, X, U):
    M = np.zeros((len(X), 8, 8))
    M[:, :5, :5], M[:, :5, 5:7] = A, B
    M[:, :5, 7] = F0 - np.einsum("nij,nj->ni", A, X) - np.einsum("nij,nj->ni", B, U)
    return expm(M * T)[:, :5]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    out = pathlib.Path(ap.parse_args().out)
    X, U, kap, _ = accuracy.recorded(out)
    i = np.random.default_rng([V.C["seed"], 3]).choice(X.shape[0] * X.shape[1], SAMPLE, replace=False)
    X, U, kap = X.reshape(-1, 5)[i], U.reshape(-1, 2)[i], kap.reshape(-1)[i]
    mpc = accuracy.an_mpc()
    Y = np.repeat(np.c_[X, U][:, None], 8, 1)
    Y[:, np.arange(1, 8), np.arange(7)] += STEP
    F = mpc._f_all(Y[:, :, :5], Y[:, :, 5:], np.repeat(kap[:, None], 8, 1))
    J = np.swapaxes((F[:, 1:] - F[:, :1]) / STEP, 1, 2)
    A, B, c = ways.jacobian(X, U, kap, mpc.p)
    exact, M = np.concatenate([A, B], 2), np.zeros((len(X), 8, 8))
    M[:, :5, :5], M[:, :5, 5:7], M[:, :5, 7] = A, B, c
    ref, rows = expm(M * T)[:, :5], []
    size = np.maximum(1.0, np.abs(ref))
    for name, who in (("none", []), *((n, [k]) for k, n in enumerate(NAMES)), ("all", range(7))):
        G = J.copy()
        for k in who:
            G[:, :, k] = exact[:, :, k]
        off = np.abs(matrices(G[:, :, :5], G[:, :, 5:], F[:, 0], X, U) - ref) / size
        rows.append(dict(exact_derivative=name, points=len(X), entry_median=np.median(off.max((1, 2))), entry_max=off.max(), w_median=np.median(off[:, :, 7].max(1)), w_max=off[:, :, 7].max(), others_median=np.median(off[:, :, :7].max((1, 2))), others_max=off[:, :, :7].max()))
    d = pd.DataFrame(rows)
    d.to_csv(out / "derivatives.csv", index=False, float_format="%.4g")
    print(d.to_string())


if __name__ == "__main__":
    main()
