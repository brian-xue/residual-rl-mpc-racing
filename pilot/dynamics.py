"""The prediction model of ``SlipMPC``, linearised and discretised in closed form. Experimental, see ``pilot.structured``; mathematics: docs/phase5c_plan.md.

``SlipMPC`` differentiates its model with seven finite differences and takes the exponential of an 8 x 8 matrix. Written out, the model is a chain: the speed
depends on the acceleration alone, sideslip and yaw rate on each other and on the speed, the heading error integrates the yaw rate, the lateral error integrates
the course. So the zero-order hold needs one 2 x 2 matrix S and four integrals of its exponential, T^k phi_k(T S), and by Cayley-Hamilton each of these is
alpha + beta T S with two numbers. All of them come out of one Horner loop, ``phis``, which divides by nothing and asks for no eigenvalues: S has two equal
eigenvalues in every lap, and is singular under strong braking in hard cases.

    stages(X, U, kap, T, par, Phi, Gam, w)    x_k+1 = Phi x_k + Gam u_k + w for every stage: what ``FastSlipMPC._disc_all`` gives, with exact derivatives
    delay(x, delta, a, kap, tau, par, out)    the state after tau: what ``SlipMPC.predict`` gives. One step of the exponential Rosenbrock-Euler method

Compiled with Numba, as ``pilot.riccati``. ``ready()`` compiles everything, so that no control step has to wait for that.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numba import njit

DEGREE = 24  # of the Taylor polynomial. With a spectral radius of at most RADIUS the rest is below 1e-16
RADIUS = 2.0  # above it the interval is halved, and the result doubled back
HALVINGS = 40  # at most. Only a state that is not finite, or absurd, gets there: the clamp at 0.5 m/s needs 3
CLAMP = 0.5  # [m/s] the model divides by max(v, CLAMP), as SlipMPC.f
INVERSE_FACTORIALS = np.array([1.0 / math.factorial(k) for k in range(DEGREE + 1)])
PARAMETERS = ("lf", "lr", "m", "I", "front", "rear", "front_a", "rear_a")
_compile = functools.partial(njit, cache=True, error_model="numpy")


def parameters(p: dict, g: float = 9.81) -> np.ndarray:
    """``PARAMETERS`` from those of the vehicle. front, rear [N/rad]: cornering stiffness of an axle without acceleration. front_a, rear_a: its change per m/s^2."""
    L = p["lf"] + p["lr"]
    f, r = p["mu"] * p["C_Sf"] * p["m"] / L, p["mu"] * p["C_Sr"] * p["m"] / L
    return np.array([p["lf"], p["lr"], p["m"], p["I"], f * g * p["lr"], r * g * p["lf"], -f * p["h"], r * p["h"]])


@_compile()
def phis(t, d, degree=DEGREE):
    """phi_k(Z) = sum of Z^n / (n + k)! for k = 0 to 4 and a 2 x 2 matrix Z with trace ``t`` and determinant ``d``, as alpha_k + beta_k Z.
    Returns (alpha_0, beta_0, ..., alpha_4, beta_4)."""
    half = 0.5 * t
    q = half * half - d
    rho = abs(half) + math.sqrt(q) if q > 0.0 else math.sqrt(abs(d))  # spectral radius
    n = 0
    while rho > RADIUS and n < HALVINGS:
        rho, t, d, n = 0.5 * rho, 0.5 * t, 0.25 * d, n + 1
    a, b = INVERSE_FACTORIALS[degree], 0.0
    for k in range(degree - 1, 3, -1):  # phi_k = Z phi_k+1 + 1 / k!, with Z^2 = t Z - d
        a, b = INVERSE_FACTORIALS[k] - d * b, a + t * b
    a4, b4 = a, b
    a3, b3 = 1.0 / 6.0 - d * b4, a4 + t * b4
    a2, b2 = 0.5 - d * b3, a3 + t * b3
    a1, b1 = 1.0 - d * b2, a2 + t * b2
    a0, b0 = 1.0 - d * b1, a1 + t * b1
    for _ in range(n):  # phi_k(2 Z) = 2^-k (phi_0 phi_k + sum over j = 1..k of phi_j / (k - j)!). The factor of 2 Z is half that of Z
        a4, b4 = (a0 * a4 - d * b0 * b4 + a1 / 6.0 + 0.5 * a2 + a3 + a4) / 16.0, (a0 * b4 + b0 * a4 + t * b0 * b4 + b1 / 6.0 + 0.5 * b2 + b3 + b4) / 32.0
        a3, b3 = (a0 * a3 - d * b0 * b3 + 0.5 * a1 + a2 + a3) / 8.0, (a0 * b3 + b0 * a3 + t * b0 * b3 + 0.5 * b1 + b2 + b3) / 16.0
        a2, b2 = (a0 * a2 - d * b0 * b2 + a1 + a2) / 4.0, (a0 * b2 + b0 * a2 + t * b0 * b2 + b1 + b2) / 8.0
        a1, b1 = (a0 * a1 - d * b0 * b1 + a1) / 2.0, (a0 * b1 + b0 * a1 + t * b0 * b1 + b1) / 4.0
        a0, b0 = a0 * a0 - d * b0 * b0, (2.0 * a0 * b0 + t * b0 * b0) / 2.0
        t, d = 2.0 * t, 4.0 * d
    return a0, b0, a1, b1, a2, b2, a3, b3, a4, b4


@_compile()
def model(beta, r, v, delta, a, par):
    """(v clamped, 1 or 0 below the clamp, forces / (m v), moment / I, S row by row, derivatives of sideslip rate and yaw acceleration in v, in delta and in a)."""
    lf, lr, m, inertia, front, rear, front_a, rear_a = par
    vc = CLAMP if v < CLAMP else v  # NaN stays NaN
    on = 0.0 if v < CLAMP else 1.0  # at the clamp itself the derivative looks upwards, as the forward difference does
    kf, kr = front + front_a * a, rear + rear_a * a
    i, mi, ii = 1.0 / vc, 1.0 / (m * vc), 1.0 / inertia
    af, ar = delta - beta - lf * r * i, -beta + lr * r * i
    ff, fr = kf * af, kr * ar
    moment, damping = lr * kr - lf * kf, (lf * lf * kf + lr * lr * kr) * ii * i
    return (vc, on, (ff + fr) * mi, (lf * ff - lr * fr) * ii,
            -(kf + kr) * mi, moment * mi * i - 1.0, moment * ii, -damping,
            -on * i * (moment * r * mi * i + (ff + fr) * mi), on * damping * r * i,
            kf * mi, lf * kf * ii,
            (front_a * af + rear_a * ar) * mi, (lf * front_a * af - lr * rear_a * ar) * ii)


@_compile()
def stages(X, U, kap, T, par, Phi, Gam, w, degree=DEGREE):
    """X (N, 5): e_y, e_psi, beta, r, v. U (N, 2): delta, a. kap (N,). Written: Phi (N, 5, 5), Gam (N, 5, 2), w (N, 5)."""
    T2, T3 = 0.5 * T * T, T * T * T / 6.0
    for k in range(len(X)):
        course, r, v, a = X[k, 1] + X[k, 2], X[k, 3], X[k, 4], U[k, 1]
        vc, on, _, _, s11, s12, s21, s22, gv1, gv2, gd1, gd2, ga1, ga2 = model(X[k, 2], r, v, U[k, 0], a, par)
        s11, s12, s21, s22 = T * s11, T * s12, T * s21, T * s22
        sin, p, curve = on * math.sin(course), vc * math.cos(course), on * kap[k]
        gc1, gc2 = -v * gv1 - a * ga1, -v * gv2 - a * ga2  # the affine term: what is linear in (beta, r, delta) cancels
        cy, cp = -p * course, 0.0
        if on == 0.0:
            cy, cp = cy + vc * math.sin(course), -vc * kap[k]
        a0, b0, a1, b1, a2, b2, a3, b3, a4, b4 = phis(s11 + s22, s11 * s22 - s12 * s21, degree)
        # E1, E2 = T phi_1, T^2 phi_2 as matrices. Of T^3 phi_3 and T^4 phi_4 only products are needed
        a1, b1, a2, b2, a3, b3, a4, b4 = T * a1, T * b1, T * T * a2, T * T * b2, T * T * T * a3, T * T * T * b3, T * T * T * T * a4, T * T * T * T * b4
        m11, m12, m21, m22 = a1 + b1 * s11, b1 * s12, b1 * s21, a1 + b1 * s22
        n11, n12, n21, n22 = a2 + b2 * s11, b2 * s12, b2 * s21, a2 + b2 * s22
        o11, o12, o21, o22 = a3 + b3 * s11, b3 * s12, b3 * s21, a3 + b3 * s22
        P, G, c = Phi[k], Gam[k], w[k]
        P[:] = 0.0
        P[0, 0] = P[1, 1] = P[4, 4] = 1.0
        P[2, 2], P[2, 3], P[2, 4] = a0 + b0 * s11, b0 * s12, m11 * gv1 + m12 * gv2
        P[3, 2], P[3, 3], P[3, 4] = b0 * s21, a0 + b0 * s22, m21 * gv1 + m22 * gv2
        v1, v2 = n11 * gv1 + n12 * gv2, n21 * gv1 + n22 * gv2
        P[1, 2], P[1, 3], P[1, 4] = m21, m22, v2 - curve * T
        u1, u2 = o11 * gv1 + o12 * gv2, o21 * gv1 + o22 * gv2
        P[0, 1], P[0, 2], P[0, 3], P[0, 4] = p * T, p * (m11 + n21), p * (m12 + n22), p * (v1 + u2 - curve * T2) + sin * T
        G[2, 0], G[3, 0], G[4, 0] = m11 * gd1 + m12 * gd2, m21 * gd1 + m22 * gd2, 0.0
        G[1, 0] = n21 * gd1 + n22 * gd2
        G[0, 0] = p * (n11 * gd1 + n12 * gd2 + o21 * gd1 + o22 * gd2)
        G[2, 1], G[3, 1], G[4, 1] = m11 * ga1 + m12 * ga2 + v1, m21 * ga1 + m22 * ga2 + v2, T
        G[1, 1] = n21 * ga1 + n22 * ga2 + u2 - curve * T2
        G[0, 1] = p * (n11 * ga1 + n12 * ga2 + u1 + o21 * ga1 + o22 * ga2 + b4 * s21 * gv1 + (a4 + b4 * s22) * gv2 - curve * T3) + sin * T2
        c[2], c[3], c[4] = m11 * gc1 + m12 * gc2, m21 * gc1 + m22 * gc2, 0.0
        c[1] = n21 * gc1 + n22 * gc2 + cp * T
        c[0] = p * (n11 * gc1 + n12 * gc2 + o21 * gc1 + o22 * gc2 + cp * T2) + cy * T


@_compile()
def delay(x, delta, a, kap, tau, par, out):
    """The state after ``tau`` with the commands held: x + tau phi_1(tau A) f(x, u), with A the Jacobian at x. The linearisation is applied to the point it was made at,
    so the derivatives in the inputs and the affine term drop out."""
    course, r, v = x[1] + x[2], x[3], x[4]
    vc, on, side, turn, s11, s12, s21, s22, gv1, gv2, _, _, _, _ = model(x[2], r, v, delta, a, par)
    f3 = side - r
    s11, s12, s21, s22 = tau * s11, tau * s12, tau * s21, tau * s22
    _, _, a1, b1, a2, b2, a3, b3, a4, b4 = phis(s11 + s22, s11 * s22 - s12 * s21)
    t2, t3, t4 = tau * tau, tau * tau * tau, tau * tau * tau * tau
    h1, h2 = a * gv1, a * gv2  # the speed changes, and with it the forces
    sf1, sf2, sh1, sh2 = s11 * f3 + s12 * turn, s21 * f3 + s22 * turn, s11 * h1 + s12 * h2, s21 * h1 + s22 * h2
    sin, p, curve = math.sin(course), vc * math.cos(course), on * kap * a
    f1, f2 = vc * sin, r - vc * kap
    once1, once2 = t2 * (a2 * f3 + b2 * sf1) + t3 * (a3 * h1 + b3 * sh1), t2 * (a2 * turn + b2 * sf2) + t3 * (a3 * h2 + b3 * sh2)  # integrals of the changes of beta and r
    twice2 = t3 * (a3 * turn + b3 * sf2) + t4 * (a4 * h2 + b4 * sh2)
    out[0] = x[0] + (tau * f1 + p * (0.5 * t2 * f2 + once1 + twice2 - curve * t3 / 6.0) + 0.5 * on * sin * a * t2)
    out[1] = x[1] + (tau * f2 + once2 - 0.5 * curve * t2)
    out[2] = x[2] + (tau * (a1 * f3 + b1 * sf1) + t2 * (a2 * h1 + b2 * sh1))
    out[3] = r + (tau * (a1 * turn + b1 * sf2) + t2 * (a2 * h2 + b2 * sh2))
    out[4] = v + tau * a


@functools.lru_cache(maxsize=1)
def ready() -> bool:
    """Compiles for the types that ``pilot.structured`` calls with, by calling once."""
    N, par = 2, np.ones(len(PARAMETERS))
    stages(np.ones((N, 5)), np.ones((N, 2)), np.ones(N), 0.05, par, np.empty((N, 5, 5)), np.empty((N, 5, 2)), np.empty((N, 5)))
    delay(np.ones(5), 0.0, 0.0, 0.0, 0.03, par, np.empty(5))
    return True
