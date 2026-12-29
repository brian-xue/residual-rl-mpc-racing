"""Ways to compute the attempt without limits, for the choice in configs/phase5b.yaml ("choose", implementation). Only here: the one that was chosen is
``pilot.riccati``. Each takes a ``pilot.optin.Stages`` and gives (code, z, u, y, about), checks included, as ``pilot.riccati.attempt`` does.

    dense       the whole KKT system, 320 x 320. The reference
    banded      the same system, ordered by stages: 15 diagonals on each side, LAPACK's gbsv
    condensed   the states written as a function of the inputs, 40 x 40, LAPACK's posv
    recursion   the Riccati recursion with NumPy, stage by stage
    compiled    pilot.riccati, compiled with Numba
"""

import numpy as np
from scipy.linalg.lapack import dgbsv, dposv

from pilot import riccati

TOL = np.array([riccati.DYNAMICS_TOL, riccati.GRADIENT_TOL, riccati.MARGIN])


class Ways:
    """``mpc``: an OptInSlipMPC, for its parameters."""

    def __init__(self, mpc):
        self.m, N = mpc, mpc.N
        w, lw = mpc.w, mpc.lw
        self.N, self.R = N, np.array([lw["r_du"], w["r_da"]])
        Q = np.zeros((7, 7))
        Q[0, 0], Q[4, 4] = lw["q_y"], w["q_v"]
        Q[1:3, 1:3] = lw["q_psi"]
        self.Q = np.repeat(Q[None], N, 0)
        self.Q[-1] *= lw["q_terminal"]
        self.Q[:, 6, 6] = w["q_a"]
        self.last = np.ones(N)
        self.last[-1] = lw["q_terminal"]
        riccati.ready()
        # banded: unknowns per stage (u_k, y_k, z_k+1). Row and column of every entry that changes
        k, i, j = np.meshgrid(np.arange(N), np.arange(7), np.arange(7), indexing="ij")
        b = 16 * k
        kb, ib, jb = np.meshgrid(np.arange(N), np.arange(7), np.arange(2), indexing="ij")
        self.at_b = (16 * kb + 2 + ib).ravel(), (16 * kb + jb).ravel()  # dynamics k, u_k
        self.at_a = (b + 2 + i)[1:].ravel(), (b - 16 + 9 + j)[1:].ravel()  # dynamics k, z_k
        ab = np.zeros((46, 16 * N))
        for s in range(N):
            for n in range(2):
                ab[30, 16 * s + n] = self.R[n]
            for n in range(7):
                r, c = 16 * s + 2 + n, 16 * s + 9 + n
                ab[30 + r - c, c] = ab[30 + c - r, r] = 1.0
                for q in range(7):
                    ab[30 + n - q, 16 * s + 9 + q] = self.Q[s, n, q]
        self.ab = np.asfortranarray(ab)

    # what all of them need
    def matrices(self, qp):
        N = self.N
        A, B, c = np.zeros((N, 7, 7)), np.zeros((N, 7, 2)), np.zeros((N, 7))
        A[:, :5, :5], A[:, :5, 5:], A[:, 5, 5], A[:, 6, 6] = qp.Phi, qp.Gam, 1.0, 1.0
        B[:, :5], B[:, 5, 0], B[:, 6, 1] = qp.Gam, 1.0, 1.0
        c[:, :5] = qp.w
        q = np.zeros((N, 7))
        q[:, 4], q[:, 6] = -self.m.w["q_v"] * self.last * qp.v_ref, -self.m.w["q_a"] * qp.a_ref
        return A, B, c, q

    def checked(self, qp, A, B, c, q, z, u, y=None):
        """The checks of ``riccati.attempt`` on arrays. Without ``y`` the multipliers are worked out from the states."""
        N, m = self.N, self.m
        before = np.concatenate([qp.z0[None], z[:-1]])
        dynamics = np.abs(z - (A @ before[..., None])[..., 0] - (B @ u[..., None])[..., 0] - c).max()
        if y is None:
            y, r = np.empty((N, 7)), (self.Q @ z[..., None])[..., 0] + q
            y[-1] = -r[-1]
            for k in range(N - 2, -1, -1):
                y[k] = A[k + 1].T @ y[k + 1] - r[k]
        g = self.R * u - (np.swapaxes(B, 1, 2) @ y[..., None])[..., 0]
        cf, cr = m.p["lf"] * qp.rb / qp.vb, m.p["lr"] * qp.rb / qp.vb
        af = z[:, 5] - z[:, 2] - m.p["lf"] / qp.vb * z[:, 3] + cf / qp.vb * z[:, 4]
        ar = -z[:, 2] + m.p["lr"] / qp.vb * z[:, 3] - cr / qp.vb * z[:, 4]
        d = np.concatenate([m.s_max - np.abs(z[:, 5]), z[:, 6] + m.a_max, qp.a_up - z[:, 6], z[:, 4] - qp.v_min, m.du_max - np.abs(u[:, 0]), m.w["da_max"] - np.abs(u[:, 1]), qp.front + cf - af, qp.front - cf + af, qp.rear - cr - ar, qp.rear + cr + ar])
        about = dynamics, np.sqrt((g * g).sum()), d.min()
        if not np.isfinite(d.sum() + g.sum()):
            return 1, z, u, y, about
        code = 2 if not about[0] <= TOL[0] else 3 if not about[1] <= TOL[1] else 4 if not about[2] >= TOL[2] else 0
        return code, z, u, y, about

    def forward(self, qp, A, B, c, u):
        z, x = np.empty((self.N, 7)), qp.z0
        for k in range(self.N):
            x = z[k] = A[k] @ x + B[k] @ u[k] + c[k]
        return z

    # the ways
    def dense(self, qp):
        A, B, c, q = self.matrices(qp)
        N = self.N
        K, rhs = np.zeros((16 * N, 16 * N)), np.zeros(16 * N)
        for k in range(N):  # unknowns: all states, all inputs, all multipliers
            zi, ui, yi = 7 * k, 7 * N + 2 * k, 9 * N + 7 * k
            K[zi:zi + 7, zi:zi + 7] = self.Q[k]
            K[ui, ui], K[ui + 1, ui + 1] = self.R
            K[yi:yi + 7, zi:zi + 7] = np.eye(7)
            K[yi:yi + 7, ui:ui + 2] = -B[k]
            if k:
                K[yi:yi + 7, zi - 7:zi] = -A[k]
            rhs[zi:zi + 7], rhs[yi:yi + 7] = -q[k], c[k] + (A[0] @ qp.z0 if k == 0 else 0.0)
        low = np.tril(K, -1)
        K[: 9 * N, 9 * N:] = low[9 * N:, : 9 * N].T
        s = np.linalg.solve(K, rhs)
        s += np.linalg.solve(K, rhs - K @ s)
        z, u, y = s[: 7 * N].reshape(N, 7), s[7 * N: 9 * N].reshape(N, 2), s[9 * N:].reshape(N, 7)
        return self.checked(qp, A, B, c, q, z, u, y)

    def banded(self, qp):
        A, B, c, q = self.matrices(qp)
        ab, rhs = self.ab.copy(order="F"), np.zeros((self.N, 16))
        for (r, k), x in ((self.at_b, -B.ravel()), (self.at_a, -A[1:].ravel())):
            ab[30 + r - k, k] = x
            ab[30 + k - r, r] = x
        rhs[:, 2:9], rhs[:, 9:] = c, -q
        rhs[0, 2:9] += A[0] @ qp.z0
        s = dgbsv(15, 15, ab, rhs.ravel(), overwrite_ab=1, overwrite_b=1)[2].reshape(self.N, 16)
        u = s[:, :2].copy()
        return self.checked(qp, A, B, c, q, self.forward(qp, A, B, c, u), u)

    def condensed(self, qp):
        A, B, c, q = self.matrices(qp)
        N = self.N
        S, d = np.zeros((N, 7, 2 * N)), self.forward(qp, A, B, c, np.zeros((N, 2)))
        S[0, :, :2] = B[0]
        for k in range(1, N):
            S[k, :, : 2 * k] = A[k] @ S[k - 1, :, : 2 * k]
            S[k, :, 2 * k: 2 * k + 2] = B[k]
        QS = (self.Q @ S).reshape(7 * N, -1)
        H = S.reshape(7 * N, -1).T @ QS
        H[np.arange(2 * N), np.arange(2 * N)] += np.tile(self.R, N)
        u = dposv(H, -(QS.T @ d.ravel() + S.reshape(7 * N, -1).T @ q.ravel()), lower=1, overwrite_a=1, overwrite_b=1)[1].reshape(N, 2)
        return self.checked(qp, A, B, c, q, self.forward(qp, A, B, c, u), u)

    def recursion(self, qp):
        A, B, c, q = self.matrices(qp)
        N, Q, R = self.N, self.Q, np.diag(self.R)
        V, v, K, f = Q[-1], q[-1], np.empty((N, 2, 7)), np.empty((N, 2))
        for k in range(N - 1, -1, -1):
            VA, VB, t = V @ A[k], V @ B[k], V @ c[k] + v
            G = R + B[k].T @ VB
            inv = np.array([[G[1, 1], -G[0, 1]], [-G[1, 0], G[0, 0]]]) / (G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0])
            K[k], f[k] = -inv @ (VB.T @ A[k]), -inv @ (B[k].T @ t)
            if k:
                V = Q[k - 1] + A[k].T @ VA + (A[k].T @ VB) @ K[k]
                V = 0.5 * (V + V.T)
                v = q[k - 1] + A[k].T @ t + (A[k].T @ VB) @ f[k]
        z, u, x = np.empty((N, 7)), np.empty((N, 2)), qp.z0
        for k in range(N):
            u[k] = K[k] @ x + f[k]
            x = z[k] = A[k] @ x + B[k] @ u[k] + c[k]
        return self.checked(qp, A, B, c, q, z, u)

    def compiled(self, qp):
        z, u, y = self.m.attempt(qp)
        return self.m.code, z, u, y, tuple(self.m.about)


NAMES = {"banded": "banded KKT system with LAPACK", "condensed": "condensed with NumPy and LAPACK", "recursion": "Riccati recursion in NumPy", "compiled": "Riccati recursion compiled with Numba"}
WITHOUT_COMPILING = ("banded", "condensed", "recursion")
