"""The same SlipMPC, computed faster. It drives if nobody chooses another backend (``pilot.control.BACKENDS``).

``FastSlipMPC`` does the arithmetic of the frozen ``pilot.mpc.SlipMPC`` on arrays instead of in Python loops, operation by operation in the same
order, so that every number it hands to the solver, and hence every lap, is the same to the last bit. A whole control step takes about 0.6 times as long.
The tests compare both on laps, disturbed starts and pushes; docs/phase5a.md has the comparison on several thousand hard cases.

    make_controller("slip-mpc", cfg)                            # this one
    make_controller("slip-mpc", cfg, mpc_backend="reference")   # the frozen one
"""

from __future__ import annotations

import time

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.linalg import expm

from .mpc import SlipMPC  # the frozen one

FOR_STUDIES = None  # see enable()


class FastSlipMPC(SlipMPC):
    """Only what the Phase I controller uses is fast. With a friction ellipse or a scaled speed reference it calls the frozen code."""

    _static = None

    def _f_all(self, X, U, kap):
        """``SlipMPC.f`` for many states at once: X (..., 5), U (..., 2), kap (...)."""
        p = self.p
        e_psi, beta, r, v = X[..., 1], X[..., 2], X[..., 3], np.maximum(X[..., 4], 0.5)
        delta, a = U[..., 0], U[..., 1]
        fzf, fzr = self._loads(a)
        af = delta - beta - p["lf"] * r / v
        ar = -beta + p["lr"] * r / v
        fyf, fyr = p["mu"] * p["C_Sf"] * fzf * af, p["mu"] * p["C_Sr"] * fzr * ar
        return np.stack([v * np.sin(e_psi + beta), r - v * kap, (fyf + fyr) / (p["m"] * v) - r, (p["lf"] * fyf - p["lr"] * fyr) / p["I"], a], -1)

    def _disc_all(self, X, U, kap, T):
        """``SlipMPC._disc`` for every stage: Phi (N, 5, 5), Gam (N, 5, 2), w (N, 5)."""
        n, N, h = self.NX, len(X), 1e-6
        XX, UU, i = np.repeat(X[:, None], n + 3, 1), np.repeat(U[:, None], n + 3, 1), np.arange(n)  # one more row per finite difference
        XX[:, 1 + i, i] += h
        UU[:, n + 1, 0] += h
        UU[:, n + 2, 1] += h
        F = self._f_all(XX, UU, np.repeat(kap[:, None], n + 3, 1))
        M = np.zeros((N, n + 3, n + 3))
        M[:, :n, :n + 2] = np.swapaxes((F[:, 1:] - F[:, :1]) / h, 1, 2)
        for k in range(N):
            J = M[k, :n, :n + 2].copy()
            M[k, :n, -1] = F[k, 0] - J[:, :n] @ X[k] - J[:, n:] @ U[k]
        E = expm(M * T)
        return E[:, :n, :n], E[:, :n, n:n + 2], E[:, :n, -1]

    def _layout(self):
        """Which entries of the sparse constraint matrix change from solve to solve, and the value of all others."""
        N, nz = self.N, self.NZ
        one, none = (([np.full((nz, nz), x)] * N, [np.full((nz, 2), x)] * N) for x in (1.0, 0.0))
        self._mask = self._build(*one, np.ones((N, nz)), np.ones(N)) != 0
        at = np.full(self._mask.shape, -1)
        cols, rows = np.nonzero(self._mask.T)
        at[rows, cols] = np.arange(len(rows))
        self._static = self._build(*none, np.ones((N, nz)), np.ones(N)).T[self._mask.T]
        self._at_a = np.array([at[nz * k:nz * k + nz, self._z(k):self._z(k) + nz] for k in range(1, N)])
        self._at_b = np.array([at[nz * k:nz * k + nz, self._u(k):self._u(k) + 2] for k in range(N)])
        r0 = self.n_eq + 5 * N  # first soft row; per stage: (front, rear) for the sign +, then for -
        self._at_soft = np.array([[[at[r0 + 4 * k + 2 * i + j, self._z(k + 1) + c] for j in (0, 1) for c in (3, 4)] for i in (0, 1)] for k in range(N)])

    def solve(self, e_y, e_psi, beta, r, v, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, tau=0.0, v_min=0.5):
        if self.ell or self.speed_scale != 1.0:
            return super().solve(e_y, e_psi, beta, r, v, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, tau, v_min)
        N, Ts, nz, w, p = self.N, self.Ts, self.NZ, self.w, self.p
        x0 = np.array([e_y, e_psi, beta, r, v], float)
        if tau > 0:
            x0 = self.predict(x0, (delta_prev, a_prev), float(kappa_at(s0)), tau)
            s0 = s0 + tau * v
        if self.guess is None:
            g = np.zeros((N, nz))
            s, vv = s0, x0[4]
            for k in range(N):
                s += Ts * max(vv, 0.5)
                vv = max(float(v_ref_at(s)), 0.5)
                xs, ds = self.steady(vv, float(a_ref_at(s)), float(kappa_at(s)))
                g[k, :5], g[k, 5], g[k, 6] = xs, ds, float(a_ref_at(s))
        else:
            g = np.concatenate([self.guess[1:], self.guess[-1:]])
        x_start = np.concatenate([[x0], g[:-1, :5]])
        pos = s0 + Ts * np.concatenate([[0.0], np.cumsum(np.maximum(x_start[:, 4], 0.5))])
        kap = kappa_at(pos)
        v_ref, a_ref = v_ref_at(pos[1:]), a_ref_at(pos[1:])
        Phi, Gam, wv = self._disc_all(x_start, g[:, 5:7], kap[:N], Ts)
        Ad, Bd, beq = np.zeros((N, nz, nz)), np.zeros((N, nz, 2)), np.zeros((N, nz))
        Ad[:, :5, :5], Ad[:, :5, 5:7], Ad[:, 5, 5], Ad[:, 6, 6] = Phi, Gam, 1.0, 1.0
        Bd[:, :5], Bd[:, 5, 0], Bd[:, 6, 1] = Gam, 1.0, 1.0
        beq[:, :5] = wv
        beq += 0.0
        beq[0] += Ad[0] @ np.concatenate([x0, [delta_prev, a_prev]])
        # bounds, in the order of _build: dynamics, (delta, a, v), (d_delta, d_a), slip angles, slacks
        vb, rb = np.maximum(g[:, 4], 0.5), g[:, 3]
        cf, cr = p["lf"] * rb / vb, p["lr"] * rb / vb
        front, rear = w["alpha_f_max"] * self.alpha_scale[0], w["alpha_r_max"] * self.alpha_scale[1]
        a_up = self.a_max * np.minimum(1.0, self.v_switch / np.maximum(g[:, 4], 1e-3))
        step = np.tile([self.du_max, w["da_max"]], N)
        l = np.concatenate([beq.ravel(), np.tile([-self.s_max, -self.a_max, v_min], N), -step, np.full(4 * N, -1e9), np.zeros(N)])
        u = np.concatenate([beq.ravel(), np.stack([np.full(N, self.s_max), a_up, np.full(N, 1e9)], 1).ravel(), step,
                            np.stack([front + cf, rear - cr, front - cf, rear + cr], 1).ravel(), np.full(N, 1e9)])
        q, z, last = np.zeros(self.nx), nz * np.arange(N), np.ones(N)
        last[-1] = self.lw["q_terminal"]
        q[z + 4], q[z + 6], q[self._e(0):self._e(0) + N] = -w["q_v"] * last * v_ref, -w["q_a"] * a_ref, w["slack_l1"]
        if self._static is None:
            self._layout()
        A, v2 = self._static.copy(), np.array([x**2 for x in vb])  # one by one: NumPy rounds the square of an array differently
        A[self._at_a], A[self._at_b] = -Ad[1:], -Bd
        for i, sgn in enumerate((1.0, -1.0)):
            for j, x in enumerate((-sgn * p["lf"] / vb, sgn * p["lf"] * rb / v2, sgn * p["lr"] / vb, -sgn * p["lr"] * rb / v2)):
                A[self._at_soft[:, i, j]] = x
        t0 = time.perf_counter()
        if self.solver is None:
            Acsc = sp.csc_matrix(self._mask.astype(float))
            Acsc.data = A
            self.solver = osqp.OSQP()
            self.solver.setup(self._P, q, Acsc, l, u, verbose=False, eps_abs=1e-5, eps_rel=1e-5, polishing=True, warm_starting=True, max_iter=4000)
        else:
            self.solver.update(q=q, l=l, u=u, Ax=A)
        res = self.solver.solve()
        dt = time.perf_counter() - t0
        if not (res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))):
            self.guess = None
            return delta_prev, a_prev, False, dt, None
        x = res.x
        self.guess, self.last_slack = x[:nz * N].reshape(N, nz).copy(), x[self._e(0):self._e(0) + N].copy()
        u0 = x[self._u(0):self._u(0) + 2]
        return float(delta_prev + u0[0]), float(a_prev + u0[1]), True, dt, x[:nz * N].reshape(N, nz)


def enable(on: bool | None = True):
    """Only for the programs of finished studies, which are frozen and call it: which backend this process takes where neither the caller nor the config
    chooses. True: "fast", False: "reference", None: as if it had never been called. New code says ``mpc_backend=...`` instead."""
    global FOR_STUDIES
    FOR_STUDIES = None if on is None else "fast" if on else "reference"
