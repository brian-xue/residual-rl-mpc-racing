"""Experimental dynamics of the MPC in closed form (Phase V-C, docs/phase5c.md). Nobody gets them who does not ask for them by name:

    make_controller("slip-mpc", cfg, mpc_backend="structured")         # "equality" of pilot.optin, linearised and discretised by pilot.dynamics
    make_controller("slip-mpc", cfg, mpc_backend="structured-fused")   # the same numbers with fewer calls from Python

The model, the points at which it is linearised, zero-order hold, cost and limits are those of ``FastSlipMPC``. The derivatives are exact and not finite differences,
so the matrices differ from today's by about 1e-7, and the commands by about as much where the QP is solved exactly. What solves the QP is ``pilot.optin``, unchanged.
"""

from __future__ import annotations

import time

import numpy as np
from numba import njit

from . import dynamics, riccati
from .optin import EqualitySlipMPC, Stages


class StructuredSlipMPC(EqualitySlipMPC):
    """``EqualitySlipMPC`` with everything that linearises or discretises replaced, also for what only the frozen code can do (friction ellipse, scaled speed)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._par = dynamics.parameters(self.p, self.G)
        dynamics.ready()

    def _disc_all(self, X, U, kap, T):
        N = len(X)
        Phi, Gam, w = np.empty((N, 5, 5)), np.empty((N, 5, 2)), np.empty((N, 5))
        dynamics.stages(X, U, kap, T, self._par, Phi, Gam, w)
        return Phi, Gam, w

    def _disc(self, x, u, kappa, T):
        Phi, Gam, w = self._disc_all(np.array(x, float)[None], np.array(u, float)[None], np.array([kappa], float), T)
        return Phi[0], Gam[0], w[0]

    def predict(self, x, u, kappa, T):
        out = np.empty(5)
        dynamics.delay(x, float(u[0]), float(u[1]), kappa, T, self._par, out)
        return out


@njit(cache=True, error_model="numpy")
def _step(x, delta, a, kap, tau, Ts, g, v_ref, a_ref, a_max, v_switch, car, par, tol, z0, Phi, Gam, w, vb, rb, a_up, z, u, y, about):
    """From the measured state to the attempt without limits. kap (N + 2,): curvature at the measured position, then at that of z_0 to z_N. g (N, 7): the last solution,
    moved on by one stage. The rest as in ``dynamics.stages`` and ``riccati.attempt``; z0 to a_up are written, too."""
    N = len(g)
    if tau > 0.0:
        dynamics.delay(x, delta, a, kap[0], tau, car, z0)
    else:
        z0[:5] = x
    z0[5], z0[6] = delta, a
    X = np.empty((N, 5))
    X[0], X[1:] = z0[:5], g[:N - 1, :5]
    dynamics.stages(X, g[:, 5:], kap[1:N + 1], Ts, car, Phi, Gam, w)
    for k in range(N):
        v = g[k, 4]
        vb[k], rb[k] = 0.5 if v < 0.5 else v, g[k, 3]
        share = v_switch / (1e-3 if v < 1e-3 else v)
        a_up[k] = a_max * (1.0 if share > 1.0 else share)
    return riccati.attempt(z0, Phi, Gam, w, v_ref, a_ref, vb, rb, a_up, par, tol, z, u, y, about)


class FusedSlipMPC(StructuredSlipMPC):
    """``StructuredSlipMPC`` in one compiled call, bit for bit. The first step of a lap, and the one after a failed solve, are left to it: they have no last solution.
    ``solve_time_s`` is that of the whole compiled call here, not of the attempt alone."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._limits, self._ready = None, None  # (what they depend on, parameters of riccati.attempt); a result that ``attempt`` hands over
        n = 2
        _step(np.ones(5), 0.0, 0.0, np.zeros(n + 2), 0.03, 0.05, np.ones((n, 7)), np.ones(n), np.ones(n), 1.0, 1.0, self._par, np.ones(len(riccati.PARAMETERS)), np.ones(3), np.empty(7), np.empty((n, 5, 5)),
              np.empty((n, 5, 2)), np.empty((n, 5)), np.empty(n), np.empty(n), np.empty(n), np.empty((n, 7)), np.empty((n, 2)), np.empty((n, 7)), np.empty(3))  # compiles it, or loads it

    def attempt(self, qp):
        if self._ready is None:
            return super().attempt(qp)
        found, self._ready = self._ready, None
        self.code = found[0]
        return found[1:]

    def solve(self, e_y, e_psi, beta, r, v, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, tau=0.0, v_min=0.5):
        if self.guess is None or self.ell or self.speed_scale != 1.0:
            return super().solve(e_y, e_psi, beta, r, v, delta_prev, a_prev, s0, v_ref_at, a_ref_at, kappa_at, tau, v_min)
        N, lw, w = self.N, self.lw, self.w
        if self._limits is None or self._limits[0] != (self.alpha_scale, v_min):
            self._limits = (self.alpha_scale, v_min), np.array([lw["q_y"], lw["q_psi"], w["q_v"], w["q_a"], lw["r_du"], w["r_da"], lw["q_terminal"], self.s_max, self.a_max, self.du_max, w["da_max"],
                                                                self.p["lf"], self.p["lr"], w["alpha_f_max"] * self.alpha_scale[0], w["alpha_r_max"] * self.alpha_scale[1], v_min])
        par, g = self._limits[1], np.concatenate([self.guess[1:], self.guess[-1:]])
        # the speed after the delay is known without the model, so all curvatures can be looked up at once
        speed = np.concatenate([[v + tau * a_prev if tau > 0 else v], g[:-1, 4]])
        pos = (s0 + tau * v if tau > 0 else s0) + self.Ts * np.concatenate([[0.0], np.cumsum(np.maximum(speed, 0.5))])
        kap, v_ref, a_ref = kappa_at(np.concatenate([[s0], pos])), v_ref_at(pos[1:]), a_ref_at(pos[1:])
        z0, Phi, Gam, wv, vb, rb, a_up = np.empty(7), np.empty((N, 5, 5)), np.empty((N, 5, 2)), np.empty((N, 5)), np.empty(N), np.empty(N), np.empty(N)
        z, u, y = np.empty((N, 7)), np.empty((N, 2)), np.empty((N, 7))
        t0 = time.perf_counter()
        code = _step(np.array([e_y, e_psi, beta, r, v], float), float(delta_prev), float(a_prev), kap, tau, self.Ts, g, v_ref, a_ref, self.a_max, self.v_switch, self._par, par, self._tol,
                     z0, Phi, Gam, wv, vb, rb, a_up, z, u, y, self.about)
        spent = time.perf_counter() - t0
        self._ready = code, z, u, y
        found, dt = self.answer(Stages(z0, Phi, Gam, wv, v_ref, a_ref, vb, rb, a_up, par[13], par[14], v_min))
        dt += spent
        if found is None:
            self.guess = None
            return delta_prev, a_prev, False, dt, None
        if len(found) == 3:
            self.guess, self.last_slack = z.copy(), np.zeros(N)
            return float(delta_prev + u[0, 0]), float(a_prev + u[0, 1]), True, dt, z.copy()
        x = found[0]
        self.guess, self.last_slack = x[:7 * N].reshape(N, 7).copy(), x[self._e(0):self._e(0) + N].copy()
        u0 = x[self._u(0):self._u(0) + 2]
        return float(delta_prev + u0[0]), float(a_prev + u0[1]), True, dt, x[:7 * N].reshape(N, 7)


BACKENDS = {"structured": StructuredSlipMPC, "structured-fused": FusedSlipMPC}
