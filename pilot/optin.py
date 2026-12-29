"""Experimental ways to solve the QP of the MPC (Phase V-B, docs/phase5b.md). Nobody gets one who does not ask for it by name:

    make_controller("slip-mpc", cfg, mpc_backend="shifted")            # OSQP begins with its last solution, moved on by one stage
    make_controller("slip-mpc", cfg, mpc_backend="equality")           # first without limits (pilot.riccati), then OSQP if one matters
    make_controller("slip-mpc", cfg, mpc_backend="equality-shifted")   # both

The problem is the one of ``FastSlipMPC``, number by number, and OSQP has the same settings. Only who finds the solution is different, and where OSQP begins.
So the commands are the same up to rounding where OSQP's polishing succeeds, and within its tolerance where it does not. They are not the same bits.
"""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np
import osqp
import scipy.sparse as sp

from . import riccati
from .fastmpc import FastSlipMPC


class Stages(NamedTuple):
    """One QP, by stages. Everything that changes from solve to solve is in here."""

    z0: np.ndarray  # (7,) measured state, delay compensated, with the commands in force
    Phi: np.ndarray  # (N, 5, 5)
    Gam: np.ndarray  # (N, 5, 2)
    w: np.ndarray  # (N, 5)
    v_ref: np.ndarray  # (N,)
    a_ref: np.ndarray  # (N,)
    vb: np.ndarray  # (N,) speed and yaw rate at which the slip angles are linearised
    rb: np.ndarray  # (N,)
    a_up: np.ndarray  # (N,) upper limit of the acceleration
    front: float  # limits of the slip angles [rad]
    rear: float
    v_min: float

    def copy(self) -> Stages:
        return Stages(*(x.copy() if isinstance(x, np.ndarray) else x for x in self))


class OptInSlipMPC(FastSlipMPC):
    """``FastSlipMPC`` in three parts: the QP by stages, an attempt without limits, OSQP. With both switches off it gives the same bits."""

    first_without_limits = False
    start = None  # where OSQP begins. None: where it stopped. "last": the solution of the last step, whoever found it. "shifted": that one moved on by a stage.
    #               "attempt": the solution without limits that was rejected
    terminal = "repeat"  # the new last stage of a shifted start. "repeat": the old one again. "rollout": hold the commands for one stage more

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.last = None  # solution of the last step: (z, u, y) of an attempt, or (x, y) of OSQP
        self.code, self.iterations, self.polished = -1, 0, 0  # of the last step: what riccati.attempt said (-1: not asked), and OSQP (0 iterations: not asked)
        self.about = np.zeros(3)
        self._tol = np.array([riccati.DYNAMICS_TOL, riccati.GRADIENT_TOL, riccati.MARGIN])
        self._next = self._moves() if self.start == "shifted" else None
        if self.first_without_limits:
            riccati.ready()

    # ------------------------------------------------------------------------------------------------------------- the QP
    def stages(self, x0, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, v_min) -> Stages:
        """The same operations in the same order as in ``FastSlipMPC.solve``."""
        N, Ts, w = self.N, self.Ts, self.w
        if self.guess is None:
            g = np.zeros((N, self.NZ))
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
        Phi, Gam, wv = (np.ascontiguousarray(x) for x in self._disc_all(x_start, g[:, 5:7], kap[:N], Ts))  # riccati.attempt is compiled for contiguous arrays
        a_up = self.a_max * np.minimum(1.0, self.v_switch / np.maximum(g[:, 4], 1e-3))
        return Stages(np.concatenate([x0, [delta_prev, a_prev]]), Phi, Gam, wv, v_ref, a_ref, np.maximum(g[:, 4], 0.5), g[:, 3].copy(), a_up,
                      w["alpha_f_max"] * self.alpha_scale[0], w["alpha_r_max"] * self.alpha_scale[1], v_min)

    def sparse(self, qp: Stages) -> tuple:
        """(q, l, u, entries of A): what OSQP needs. As in ``FastSlipMPC.solve``."""
        N, nz, w, p = self.N, self.NZ, self.w, self.p
        Ad, Bd, beq = np.zeros((N, nz, nz)), np.zeros((N, nz, 2)), np.zeros((N, nz))
        Ad[:, :5, :5], Ad[:, :5, 5:7], Ad[:, 5, 5], Ad[:, 6, 6] = qp.Phi, qp.Gam, 1.0, 1.0
        Bd[:, :5], Bd[:, 5, 0], Bd[:, 6, 1] = qp.Gam, 1.0, 1.0
        beq[:, :5] = qp.w
        beq += 0.0
        beq[0] += Ad[0] @ qp.z0
        vb, rb, front, rear = qp.vb, qp.rb, qp.front, qp.rear
        cf, cr = p["lf"] * rb / vb, p["lr"] * rb / vb
        step = np.tile([self.du_max, w["da_max"]], N)
        l = np.concatenate([beq.ravel(), np.tile([-self.s_max, -self.a_max, qp.v_min], N), -step, np.full(4 * N, -1e9), np.zeros(N)])  # noqa: E741
        u = np.concatenate([beq.ravel(), np.stack([np.full(N, self.s_max), qp.a_up, np.full(N, 1e9)], 1).ravel(), step,
                            np.stack([front + cf, rear - cr, front - cf, rear + cr], 1).ravel(), np.full(N, 1e9)])
        q, z, last = np.zeros(self.nx), nz * np.arange(N), np.ones(N)
        last[-1] = self.lw["q_terminal"]
        q[z + 4], q[z + 6], q[self._e(0):self._e(0) + N] = -w["q_v"] * last * qp.v_ref, -w["q_a"] * qp.a_ref, w["slack_l1"]
        if self._static is None:
            self._layout()
        A, v2 = self._static.copy(), np.array([x**2 for x in vb])
        A[self._at_a], A[self._at_b] = -Ad[1:], -Bd
        for i, sgn in enumerate((1.0, -1.0)):
            for j, x in enumerate((-sgn * p["lf"] / vb, sgn * p["lf"] * rb / v2, sgn * p["lr"] / vb, -sgn * p["lr"] * rb / v2)):
                A[self._at_soft[:, i, j]] = x
        return q, l, u, A

    # ---------------------------------------------------------------------------------------------------- without the limits
    def attempt(self, qp: Stages) -> tuple:
        """(z, u, y of the dynamics). ``self.code`` says whether this is the solution of the QP."""
        N, w, lw = self.N, self.w, self.lw
        par = np.array([lw["q_y"], lw["q_psi"], w["q_v"], w["q_a"], lw["r_du"], w["r_da"], lw["q_terminal"], self.s_max, self.a_max, self.du_max, w["da_max"], self.p["lf"], self.p["lr"], qp.front, qp.rear, qp.v_min])
        z, u, y = np.empty((N, self.NZ)), np.empty((N, 2)), np.empty((N, self.NZ))
        self.code = riccati.attempt(qp.z0, qp.Phi, qp.Gam, qp.w, qp.v_ref, qp.a_ref, qp.vb, qp.rb, qp.a_up, par, self._tol, z, u, y, self.about)
        return z, u, y

    # ------------------------------------------------------------------------------------------------------------------ OSQP
    def load(self, data: tuple):
        """Gives OSQP the whole problem: every number that can have changed since it was last asked."""
        q, l, u, A = data  # noqa: E741
        if self.solver is None:
            Acsc = sp.csc_matrix(self._mask.astype(float))
            Acsc.data = A
            self.solver = osqp.OSQP()
            self.solver.setup(self._P, q, Acsc, l, u, verbose=False, eps_abs=1e-5, eps_rel=1e-5, polishing=True, warm_starting=True, max_iter=4000)
        else:
            self.solver.update(q=q, l=l, u=u, Ax=A)

    def prepare(self, qp: Stages) -> float:
        """Sets OSQP up with a problem that it does not have to solve. Returns the time for it [s], as ``FastSlipMPC`` counts it: without putting the matrix together."""
        data = self.sparse(qp)
        t0 = time.perf_counter()
        self.load(data)
        return time.perf_counter() - t0

    def full(self, last: tuple) -> tuple:
        """A solution as OSQP has it: all 200 variables and 340 multipliers."""
        if len(last) == 2:
            return last
        z, u, yd = last
        y = np.zeros(self.m)
        y[:self.n_eq], y[-self.N:] = yd.ravel(), -self.w["slack_l1"]
        return np.concatenate([z.ravel(), u.ravel(), np.zeros(self.N)]), y

    def _moves(self) -> tuple:
        """For every variable and every multiplier: the place of the one a stage later. The last stage keeps its own."""
        N, after = self.N, np.minimum(np.arange(self.N) + 1, self.N - 1)
        blocks = lambda widths: np.concatenate([(at + n * after[:, None] + np.arange(n)).ravel() for at, n in zip(N * np.cumsum([0, *widths[:-1]]), widths)])  # noqa: E731
        return blocks((self.NZ, 2, 1)), blocks((self.NZ, 3, 2, 4, 1))

    def shifted(self, last: tuple, qp: Stages) -> tuple:
        """The last solution one stage further on. ``terminal`` says what its new last stage is."""
        (x, y), (i, j), N, nz = self.full(last), self._next, self.N, self.NZ
        x, y = x[i], y[j]
        if self.terminal == "rollout":
            z, end = x[:nz * N].reshape(N, nz), self.lw["q_terminal"]
            before = z[-2]
            z[-1, :5], z[-1, 5:] = qp.Phi[-1] @ before[:5] + qp.Gam[-1] @ before[5:] + qp.w[-1], before[5:]
            x[self._u(N - 1):self._u(N - 1) + 2], x[-1] = 0.0, 0.0
            e_y, e_psi, beta, _, v, _, a = z[-1]
            course = self.lw["q_psi"] * end * (e_psi + beta)
            y[self.n_eq - nz:self.n_eq] = -np.array([self.lw["q_y"] * end * e_y, course, course, 0.0, self.w["q_v"] * end * (v - qp.v_ref[-1]), 0.0, self.w["q_a"] * (a - qp.a_ref[-1])])
            r = self.n_eq
            for n in (3, 2, 4):
                r += n * N
                y[r - n:r] = 0.0
            y[-1] = -self.w["slack_l1"]
        return x, y

    def answer(self, qp: Stages) -> tuple:
        """Solves the QP. (x, y) as OSQP has them or (z, u, y) of an attempt, None if there is no solution, and the time for solving [s]: the attempt with its checks,
        and OSQP's setup or update, start and solve, whatever of it this step needed. Until c804955 the setup was missing in it where the attempt of a lap's first step
        was accepted, so also in the "solve" of results/phase5b/raw (docs/phase5b.md, "Solver time in the first step")."""
        spent, tried, self.iterations, self.polished, self.code = 0.0, None, 0, 0, -1
        if self.first_without_limits:
            t0 = time.perf_counter()
            tried = self.attempt(qp)
            spent = time.perf_counter() - t0
            if self.code == riccati.ACCEPTED:
                if self.solver is None:  # in the first step of a lap, so that the first step with limits does not have to wait for it
                    spent += self.prepare(qp)
                self.last = tried
                return tried, spent
        data = self.sparse(qp)
        t0 = time.perf_counter()
        self.load(data)
        if self.start is not None and self.last is not None:
            self.solver.warm_start(*(self.shifted(self.last, qp) if self.start == "shifted" else self.full(tried if self.start == "attempt" else self.last)))
        res = self.solver.solve()
        spent += time.perf_counter() - t0
        self.iterations, self.polished = res.info.iter, res.info.status_polish
        if not (res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))):
            self.last = None
            return None, spent
        self.last = None if self.start is None else (res.x.copy(), res.y.copy())
        return (res.x, res.y), spent

    # ------------------------------------------------------------------------------------------------------- one control step
    def solve(self, e_y, e_psi, beta, r, v, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, tau=0.0, v_min=0.5):
        if self.ell or self.speed_scale != 1.0:
            self.last = None
            return super().solve(e_y, e_psi, beta, r, v, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, tau, v_min)
        x0 = np.array([e_y, e_psi, beta, r, v], float)
        if tau > 0:
            x0 = self.predict(x0, (delta_prev, a_prev), float(kappa_at(s0)), tau)
            s0 = s0 + tau * v
        qp = self.stages(x0, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, v_min)
        found, dt = self.answer(qp)
        if found is None:
            self.guess = None
            return delta_prev, a_prev, False, dt, None
        N, nz = self.N, self.NZ
        if len(found) == 3:
            z, u, _ = found
            self.guess, self.last_slack = z.copy(), np.zeros(N)
            return float(delta_prev + u[0, 0]), float(a_prev + u[0, 1]), True, dt, z.copy()
        x = found[0]
        self.guess, self.last_slack = x[:nz * N].reshape(N, nz).copy(), x[self._e(0):self._e(0) + N].copy()
        u0 = x[self._u(0):self._u(0) + 2]
        return float(delta_prev + u0[0]), float(a_prev + u0[1]), True, dt, x[:nz * N].reshape(N, nz)


class ShiftedSlipMPC(OptInSlipMPC):
    start = "shifted"


class EqualitySlipMPC(OptInSlipMPC):
    first_without_limits, start = True, "last"


class EqualityShiftedSlipMPC(OptInSlipMPC):
    first_without_limits, start = True, "shifted"


BACKENDS = {"shifted": ShiftedSlipMPC, "equality": EqualitySlipMPC, "equality-shifted": EqualityShiftedSlipMPC}
