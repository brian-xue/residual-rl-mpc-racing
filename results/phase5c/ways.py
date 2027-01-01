"""The other ways of docs/phase5c_plan.md, "Candidates", for prototypes.py and accuracy.py. None of them drives.

Every way has ``stages(X, U, kap, T)``, which gives Phi, Gam, w of all stages, and ``delay(x, u, kappa, tau)``, which gives the state after the delay."""

from __future__ import annotations

import inspect
import math
import pathlib
import sys

import numpy as np
from numba import njit
from scipy.linalg import expm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pilot import dynamics as D  # noqa: E402

G = 9.81
TAYLOR = (4, 6, 8, 12)


# ------------------------------------------------------------------------------------------------------------------ in NumPy
def jacobian(X, U, kap, p):
    """(A (N, 5, 5), B (N, 5, 2), c (N, 5)) with exact derivatives, all stages at once."""
    N, L = len(X), p["lf"] + p["lr"]
    course, beta, r, v, delta, a = X[:, 1] + X[:, 2], X[:, 2], X[:, 3], X[:, 4], U[:, 0], U[:, 1]
    lf, lr, m, inertia, vc, on = p["lf"], p["lr"], p["m"], p["I"], np.maximum(v, 0.5), (v >= 0.5).astype(float)
    cf, cr = p["mu"] * p["C_Sf"] * m / L, p["mu"] * p["C_Sr"] * m / L
    kf, kr, kfa, kra = cf * (G * lr - a * p["h"]), cr * (G * lf + a * p["h"]), -cf * p["h"], cr * p["h"]
    af, ar = delta - beta - lf * r / vc, -beta + lr * r / vc
    mv, moment, damping = m * vc, lr * kr - lf * kf, (lf * lf * kf + lr * lr * kr) / (inertia * vc)
    sin, p_, side = np.sin(course), vc * np.cos(course), (kf * af + kr * ar) / mv
    A, B, c = np.zeros((N, 5, 5)), np.zeros((N, 5, 2)), np.zeros((N, 5))
    A[:, 0, 1] = A[:, 0, 2] = p_
    A[:, 0, 4], A[:, 1, 3], A[:, 1, 4] = on * sin, 1.0, -on * kap
    A[:, 2, 2], A[:, 2, 3], A[:, 2, 4] = -(kf + kr) / mv, moment / (mv * vc) - 1.0, -on * (moment * r / (mv * vc * vc) + side / vc)
    A[:, 3, 2], A[:, 3, 3], A[:, 3, 4] = moment / inertia, -damping, on * damping * r / vc
    B[:, 2, 0], B[:, 3, 0] = kf / mv, lf * kf / inertia
    B[:, 2, 1], B[:, 3, 1], B[:, 4, 1] = (kfa * af + kra * ar) / mv, (lf * kfa * af - lr * kra * ar) / inertia, 1.0
    low = 1.0 - on
    c[:, 0], c[:, 1] = low * vc * sin - p_ * course, -low * vc * kap
    c[:, 2:4] = -v[:, None] * A[:, 2:4, 4] - a[:, None] * B[:, 2:4, 1]
    return A, B, c


class Today:
    def __init__(self, mpc):
        self.m, self.p = mpc, mpc.p

    def stages(self, X, U, kap, T):
        from pilot.fastmpc import FastSlipMPC

        return FastSlipMPC._disc_all(self.m, X, U, kap, T)

    def delay(self, x, u, kappa, tau):
        from pilot.mpc import SlipMPC

        Phi, Gam, w = SlipMPC._disc(self.m, x, u, kappa, tau)
        return Phi @ x + Gam @ np.asarray(u, float) + w


class N1(Today):
    """Exact derivatives, SciPy's exponential of the 8 x 8 matrix."""

    def stages(self, X, U, kap, T):
        A, B, c = jacobian(X, U, kap, self.p)
        M = np.zeros((len(X), 8, 8))
        M[:, :5, :5], M[:, :5, 5:7], M[:, :5, 7] = A, B, c
        E = expm(M * T)
        return E[:, :5, :5], E[:, :5, 5:7], E[:, :5, 7]

    def delay(self, x, u, kappa, tau):
        Phi, Gam, w = self.stages(x[None], np.array(u, float)[None], np.array([kappa]), tau)
        return Phi[0] @ x + Gam[0] @ np.asarray(u, float) + w[0]


class N2(N1):
    """The closed discretisation on arrays, one Horner loop for all stages."""

    def stages(self, X, U, kap, T):
        A, B, c = jacobian(X, U, kap, self.p)
        S = T * A[:, 2:4, 2:4]
        t, d = S[:, 0, 0] + S[:, 1, 1], S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
        q = 0.25 * t * t - d
        n = max(0, math.ceil(math.log2(max((np.where(q > 0, np.abs(0.5 * t) + np.sqrt(np.abs(q)), np.sqrt(np.abs(d)))).max() / D.RADIUS, 1e-9))))  # the same number of halvings for all
        t, d = t / 2**n, d / 4**n
        a, b, out = np.full(len(X), D.INVERSE_FACTORIALS[-1]), np.zeros(len(X)), []
        for k in range(D.DEGREE - 1, -1, -1):
            a, b = D.INVERSE_FACTORIALS[k] - d * b, a + t * b
            if k < 5:
                out.append((a, b))
        phi = out[::-1]
        for _ in range(n):
            a0, b0 = phi[0]
            phi = [(a0 * a0 - d * b0 * b0, (2 * a0 * b0 + t * b0 * b0) / 2)] + [((a0 * phi[k][0] - d * b0 * phi[k][1] + sum(phi[j][0] * D.INVERSE_FACTORIALS[k - j] for j in range(1, k + 1))) / 2**k,
                                                                                (a0 * phi[k][1] + b0 * phi[k][0] + t * b0 * phi[k][1] + sum(phi[j][1] * D.INVERSE_FACTORIALS[k - j] for j in range(1, k + 1))) / 2 ** (k + 1)) for k in range(1, 5)]
            t, d = 2 * t, 4 * d
        eye = np.eye(2)
        E0, E1, E2, E3, E4 = (T**k * (a[:, None, None] * eye + b[:, None, None] * S) for k, (a, b) in enumerate(phi))
        N, p, s, curve = len(X), A[:, 0, 1], A[:, 0, 4], -A[:, 1, 4]
        gv, g = A[:, 2:4, 4:5], np.concatenate([B[:, 2:4], c[:, 2:4, None]], 2)  # forcing by the speed; by delta, a and 1
        v1, v2, v3 = (E @ gv for E in (E1, E2, E3))
        g1, g2, g3, v4 = E1 @ g, E2 @ g, E3 @ g, E4 @ gv
        g1[:, :, 1:2] += v2
        g2[:, :, 1:2] += v3
        g3[:, :, 1:2] += v4
        Phi, H = np.zeros((N, 5, 5)), np.zeros((N, 5, 3))
        Phi[:, 0, 0] = Phi[:, 1, 1] = Phi[:, 4, 4] = 1.0
        Phi[:, 2:4, 2:4], Phi[:, 2:4, 4:5], Phi[:, 1, 2:4], Phi[:, 1, 4] = E0, v1, E1[:, 1], v2[:, 1, 0] - curve * T
        Phi[:, 0, 1], Phi[:, 0, 2:4], Phi[:, 0, 4] = p * T, p[:, None] * (E1[:, 0] + E2[:, 1]), p * (v2[:, 0, 0] + v3[:, 1, 0] - curve * T * T / 2) + s * T
        H[:, 2:4], H[:, 1], H[:, 0], H[:, 4, 1] = g1, g2[:, 1], p[:, None] * (g2[:, 0] + g3[:, 1]), T
        H[:, 1, 1] -= curve * T * T / 2
        H[:, 1, 2] += c[:, 1] * T
        H[:, 0, 1] += s * T * T / 2 - p * curve * T**3 / 6
        H[:, 0, 2] += p * c[:, 1] * T * T / 2 + c[:, 0] * T
        return Phi, H[:, :, :2], H[:, :, 2]


# --------------------------------------------------------------------------------------------------------------------- compiled
class S:
    """pilot.dynamics, as it is."""

    def __init__(self, mpc):
        self.par, self.f, self.g = D.parameters(mpc.p, mpc.G), D.stages, D.delay

    def stages(self, X, U, kap, T):
        N = len(X)
        out = np.empty((N, 5, 5)), np.empty((N, 5, 2)), np.empty((N, 5))
        self.f(X, U, kap, T, self.par, *out)
        return out

    def delay(self, x, u, kappa, tau):
        out = np.empty(5)
        self.g(x, float(u[0]), float(u[1]), kappa, tau, self.par, out)
        return out


_made: dict = {}


def with_phis(name, phis):
    """``stages`` and ``delay`` of pilot.dynamics with another function in the place of ``phis``."""
    if name not in _made:
        space = {**vars(D), "phis": phis, "_compile": lambda: njit(error_model="numpy")}
        for f in (D.stages, D.delay):
            exec(compile(inspect.getsource(f.py_func), f"<{f.__name__} with {name}>", "exec"), space)
        _made[name] = space["stages"], space["delay"]
    return _made[name]


def taylor(M):
    """The Horner loop from a low degree, without halving: the Taylor polynomial of degree M of the exponential of the 8 x 8 matrix. M = 4: one RK4 step."""
    fact = np.array([1.0 / math.factorial(k) for k in range(M + 1)])

    @njit(error_model="numpy")
    def phis(t, d, degree=0):
        a, b = fact[M], 0.0
        for k in range(M - 1, 3, -1):
            a, b = fact[k] - d * b, a + t * b
        a4, b4 = a, b
        a3, b3 = 1.0 / 6.0 - d * b4, a4 + t * b4
        a2, b2 = 0.5 - d * b3, a3 + t * b3
        a1, b1 = 1.0 - d * b2, a2 + t * b2
        return 1.0 - d * b1, a1 + t * b1, a1, b1, a2, b2, a3, b3, a4, b4

    return phis


@njit(error_model="numpy")
def by_eigenvalues(t, d, degree=0):
    """phi_k of both eigenvalues, each from the one before by a division, and the line through them."""
    root = np.sqrt(complex(0.25 * t * t - d))
    x, y = 0.5 * t + root, 0.5 * t - root
    if x == y or x == 0.0 or y == 0.0:  # a division by zero below. NaN stands for it
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    px, py, out, f = np.exp(x), np.exp(y), np.empty(10), 1.0
    for k in range(5):
        b = (px - py) / (x - y)
        out[2 * k], out[2 * k + 1] = (px - b * x).real, b.real
        px, py, f = (px - f) / x, (py - f) / y, f / (k + 1)
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9]


@njit(error_model="numpy")
def by_inverse(t, d, degree=0):
    """The exponential itself without trouble, then phi_k+1 = Z^-1 (phi_k - 1 / k!)."""
    half, q = 0.5 * t, 0.25 * t * t - d
    root = math.sqrt(abs(q))
    if root < 1e-4:
        ch, sh = 1.0 + 0.5 * q, 1.0 + q / 6.0
    elif q > 0:
        ch, sh = math.cosh(root), math.sinh(root) / root
    else:
        ch, sh = math.cos(root), math.sin(root) / root
    e = math.exp(half)
    a, b, out, f = e * (ch - half * sh), e * sh, np.empty(10), 1.0
    for k in range(5):
        out[2 * k], out[2 * k + 1] = a, b
        b, a, f = (f - a) / d, b - t * (f - a) / d, f / (k + 1)
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9]


class Other(S):
    def __init__(self, mpc, name, phis):
        super().__init__(mpc)
        self.f, self.g = with_phis(name, phis)


def ways(mpc) -> dict:
    return {"today": Today(mpc), "N1": N1(mpc), "N2": N2(mpc), "S": S(mpc), **{f"T_{M}": Other(mpc, f"T_{M}", taylor(M)) for M in TAYLOR},
            "E eigenvalues": Other(mpc, "eigenvalues", by_eigenvalues), "E inverse": Other(mpc, "inverse", by_inverse)}
