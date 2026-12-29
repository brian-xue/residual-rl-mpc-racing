"""The QP of ``SlipMPC`` without its limits, and the proof that they do not matter. Experimental, see ``pilot.optin``; mathematics: docs/phase5b_plan.md.

``attempt`` minimises the cost under the dynamics alone, all slacks zero, by a Riccati recursion over the stages. If the result keeps every limit of every
stage with a margin, it is the solution of the whole QP: the slacks only cost. It then returns ``ACCEPTED``. Whatever else it returns means that nothing
is proven, and the QP has to be solved with its limits.

The checks do not trust the recursion. The dynamics and the gradient are evaluated again from the matrices, and the gradient bounds the error of the inputs,
because the cost is strongly convex in them with modulus min(r_du, r_da). Every comparison is written so that a NaN rejects.

Compiled with Numba, which Gym-Khana needs anyway. ``ready()`` compiles it, or loads it from Numba's cache, so that no control step has to wait for that.
"""

from __future__ import annotations

import functools

import numpy as np
from numba import njit

ACCEPTED, NOT_FINITE, DYNAMICS, GRADIENT, LIMIT = range(5)
WHY = ("accepted", "a number is not finite", "the dynamics are not met", "not stationary", "a limit matters, or almost")
DYNAMICS_TOL, GRADIENT_TOL, MARGIN = 1e-12, 1e-9, 1e-4  # configs/phase5b.yaml, "accept" and "chosen": the margin had to be raised
PARAMETERS = ("q_y", "q_psi", "q_v", "q_a", "r_du", "r_da", "q_terminal", "s_max", "a_max", "du_max", "da_max", "lf", "lr", "front", "rear", "v_min")
NX, NZ = 5, 7


@njit(cache=True)
def attempt(z0, Phi, Gam, w, v_ref, a_ref, vb, rb, a_up, par, tol, z, u, y, about):
    """z0 (7,): measured state with the commands in force. Phi (N, 5, 5), Gam (N, 5, 2), w (N, 5): x_k+1 = Phi x_k + Gam (delta, a)_k+1 + w. v_ref, a_ref (N,).
    vb, rb, a_up (N,): speed and yaw rate at which the slip angles are linearised, and the upper limit of the acceleration. par: ``PARAMETERS``.
    tol: (dynamics, gradient, margin). Written: z (N, 7), u (N, 2), y (N, 7) the multipliers of the dynamics in OSQP's sign, about (3,): the residual of the
    dynamics, the norm of the gradient, and the smallest distance to a limit."""
    N = len(Phi)
    qy, qp, qv, qa, r0, r1, qT, s_max, a_max, du_max, da_max, lf, lr, front, rear, v_min = par
    V, v = np.zeros((7, 7)), np.zeros(7)  # cost to go: 1/2 z' V z + v' z
    T, W, t, m = np.empty((7, 7)), np.empty((7, 7)), np.empty(7), np.empty(7)
    Kx, Kd, kk, L = np.empty((N, 2, 5)), np.empty((N, 2, 2)), np.empty((N, 2)), np.empty((5, 2))

    V[0, 0], V[1, 1], V[1, 2], V[2, 1], V[2, 2], V[4, 4], V[6, 6] = qy * qT, qp * qT, qp * qT, qp * qT, qp * qT, qv * qT, qa
    v[4], v[6] = -qv * qT * v_ref[N - 1], -qa * a_ref[N - 1]
    # backwards. The new commands c = (delta, a)_k+1 are the free variable: x+ = Phi x + Gam c + w, and the input is c minus the commands before
    for k in range(N - 1, -1, -1):
        P, G = Phi[k], Gam[k]
        for i in range(7):  # T = V M, with M = [[Phi, Gam], [0, I]]
            for j in range(5):
                s = 0.0
                for n in range(5):
                    s += V[i, n] * P[n, j]
                T[i, j] = s
            for j in range(2):
                s = V[i, 5 + j]
                for n in range(5):
                    s += V[i, n] * G[n, j]
                T[i, 5 + j] = s
            s = v[i]
            for n in range(5):
                s += V[i, n] * w[k, n]
            t[i] = s
        for j in range(7):  # W = M' T, m = M' (V w + v)
            for i in range(5):
                s = 0.0
                for n in range(5):
                    s += P[n, i] * T[n, j]
                W[i, j] = s
            for i in range(2):
                s = T[5 + i, j]
                for n in range(5):
                    s += G[n, i] * T[n, j]
                W[5 + i, j] = s
        for i in range(5):
            s = 0.0
            for n in range(5):
                s += P[n, i] * t[n]
            m[i] = s
        for i in range(2):
            s = t[5 + i]
            for n in range(5):
                s += G[n, i] * t[n]
            m[5 + i] = s
        a, b, d = W[5, 5] + r0, 0.5 * (W[5, 6] + W[6, 5]), W[6, 6] + r1
        det = a * d - b * b
        i00, i01, i11 = d / det, -b / det, a / det  # inverse of W_cc + R
        for i in range(5):
            L[i, 0], L[i, 1] = W[i, 5] * i00 + W[i, 6] * i01, W[i, 5] * i01 + W[i, 6] * i11
            Kx[k, 0, i], Kx[k, 1, i] = L[i, 0], L[i, 1]
        Kd[k, 0, 0], Kd[k, 0, 1], Kd[k, 1, 0], Kd[k, 1, 1] = i00 * r0, i01 * r1, i01 * r0, i11 * r1
        kk[k, 0], kk[k, 1] = i00 * m[5] + i01 * m[6], i01 * m[5] + i11 * m[6]
        if k == 0:
            break
        for i in range(5):
            for j in range(i + 1):
                V[i, j] = V[j, i] = 0.5 * (W[i, j] + W[j, i]) - L[i, 0] * W[j, 5] - L[i, 1] * W[j, 6]
            V[i, 5] = V[5, i] = L[i, 0] * r0
            V[i, 6] = V[6, i] = L[i, 1] * r1
            v[i] = m[i] - L[i, 0] * m[5] - L[i, 1] * m[6]
        V[5, 5], V[6, 6] = r0 - r0 * i00 * r0, r1 - r1 * i11 * r1
        V[5, 6] = V[6, 5] = -r0 * i01 * r1
        v[5], v[6] = r0 * kk[k, 0], r1 * kk[k, 1]
        V[0, 0] += qy  # and the cost of z_k itself
        V[1, 1] += qp
        V[1, 2] += qp
        V[2, 1] += qp
        V[2, 2] += qp
        V[4, 4] += qv
        V[6, 6] += qa
        v[4] -= qv * v_ref[k - 1]
        v[6] -= qa * a_ref[k - 1]

    # forwards, and everything that is asked about the result
    total, dynamics, margin = 0.0, 0.0, np.inf
    before = z0
    for k in range(N):
        now = z[k]
        for i in range(2):
            c = Kd[k, i, 0] * before[5] + Kd[k, i, 1] * before[6] - kk[k, i]
            for n in range(5):
                c -= Kx[k, i, n] * before[n]
            u[k, i] = c - before[5 + i]
            now[5 + i] = before[5 + i] + u[k, i]
        for i in range(5):
            s = w[k, i] + Gam[k, i, 0] * now[5] + Gam[k, i, 1] * now[6]
            for n in range(5):
                s += Phi[k, i, n] * before[n]
            now[i] = s
        for i in range(5):  # again, as the QP has it: A z + B u + c
            s = 0.0
            for n in range(5):
                s += Phi[k, i, n] * before[n]
            s += Gam[k, i, 0] * before[5] + Gam[k, i, 1] * before[6] + Gam[k, i, 0] * u[k, 0] + Gam[k, i, 1] * u[k, 1] + w[k, i]
            dynamics = max(dynamics, abs(now[i] - s))
            total += abs(now[i] - s)
        total += abs(vb[k])  # an infinite one would only divide, and leave no trace
        cf, cr = lf * rb[k] / vb[k], lr * rb[k] / vb[k]
        af = now[5] - now[2] - lf / vb[k] * now[3] + lf * rb[k] / (vb[k] * vb[k]) * now[4]
        ar = -now[2] + lr / vb[k] * now[3] - lr * rb[k] / (vb[k] * vb[k]) * now[4]
        for d in (s_max - abs(now[5]), now[6] + a_max, a_up[k] - now[6], now[4] - v_min, 1e9 - now[4], du_max - abs(u[k, 0]), da_max - abs(u[k, 1]),
                  front + cf - af, front - cf + af, rear - cr - ar, rear + cr + ar):
            margin = min(margin, d)
            total += abs(d)
        before = now

    square = 0.0
    for k in range(N - 1, -1, -1):  # multipliers of the dynamics: y_k-1 = A_k' y_k - (Q z_k + q_k), with z_k = z[k - 1]
        e, at = qT if k == N - 1 else 1.0, z[k]
        course = qp * e * (at[1] + at[2])
        for i in range(5):
            s = 0.0
            if k < N - 1:
                for n in range(5):
                    s += Phi[k + 1, n, i] * y[k + 1, n]
            y[k, i] = s
        for i in range(2):
            s = 0.0
            if k < N - 1:
                s = y[k + 1, 5 + i]
                for n in range(5):
                    s += Gam[k + 1, n, i] * y[k + 1, n]
            y[k, 5 + i] = s
        y[k, 0] -= qy * e * at[0]
        y[k, 1] -= course
        y[k, 2] -= course
        y[k, 4] -= qv * e * at[4] - qv * e * v_ref[k]
        y[k, 6] -= qa * at[6] - qa * a_ref[k]
        for i in range(2):  # gradient of the reduced cost: R u_k - B_k' y_k
            s = (r0 if i == 0 else r1) * u[k, i] - y[k, 5 + i]
            for n in range(5):
                s -= Gam[k, n, i] * y[k, n]
            square += s * s
    about[0], about[1], about[2] = dynamics, np.sqrt(square), margin
    if not (total + square < np.inf):  # NaN and infinity end up in these sums, wherever they come from
        return NOT_FINITE
    if not dynamics <= tol[0]:
        return DYNAMICS
    if not about[1] <= tol[1]:
        return GRADIENT
    if not margin >= tol[2]:
        return LIMIT
    return ACCEPTED


@functools.lru_cache(maxsize=1)
def ready() -> bool:
    """Compiles ``attempt`` for the types that ``pilot.optin`` calls it with, by calling it once."""
    N = 2
    a = [np.zeros(7), np.zeros((N, 5, 5)), np.zeros((N, 5, 2)), np.zeros((N, 5)), *(np.ones(N) for _ in range(5)), np.ones(len(PARAMETERS)), np.ones(3)]
    attempt(*a, np.zeros((N, 7)), np.zeros((N, 2)), np.zeros((N, 7)), np.zeros(3))
    return True
