"""The QP of ``SlipMPC`` without its limits, and the proof that they do not matter. Experimental, see ``pilot.optin``; mathematics: docs/phase5b_plan.md.

``attempt`` minimises the cost under the dynamics alone, all slacks zero, by a Riccati recursion over the stages. If the result keeps every limit of every
stage with a margin, it is the solution of the whole QP: the slacks only cost. It then returns ``ACCEPTED``. Whatever else it returns means that nothing
is proven, and the QP has to be solved with its limits.

The checks do not trust the recursion. The dynamics and the gradient are evaluated again from the matrices, and the gradient bounds the error of the inputs,
because the cost is strongly convex in them with modulus min(r_du, r_da). Every comparison is written so that a NaN rejects.

Compiled with Numba in research or Cython in the native export. ``ready()`` compiles it, or loads it from Numba's cache, so that no control step has to wait for that.
"""

from __future__ import annotations

import functools

import numpy as np
from . import riccati_core
from .riccati_core import ACCEPTED, NOT_FINITE, DYNAMICS, GRADIENT, LIMIT
from .runtime import runtime

WHY = ("accepted", "a number is not finite", "the dynamics are not met", "not stationary", "a limit matters, or almost")
DYNAMICS_TOL, GRADIENT_TOL, MARGIN = 1e-12, 1e-9, 1e-4  # configs/phase5b.yaml, "accept" and "chosen": the margin had to be raised
PARAMETERS = ("q_y", "q_psi", "q_v", "q_a", "r_du", "r_da", "q_terminal", "s_max", "a_max", "du_max", "da_max", "lf", "lr", "front", "rear", "v_min")
NX, NZ = 5, 7


if runtime is None or runtime.engine == "jit":
    from numba import njit
    attempt = njit(cache=True)(riccati_core.attempt)
else:
    runtime.require_native(riccati_core)
    attempt = riccati_core.attempt


@functools.lru_cache(maxsize=1)
def ready() -> bool:
    """Compiles ``attempt`` for the types that ``pilot.optin`` calls it with, by calling it once."""
    N = 2
    a = [np.zeros(7), np.zeros((N, 5, 5)), np.zeros((N, 5, 2)), np.zeros((N, 5)), *(np.ones(N) for _ in range(5)), np.ones(len(PARAMETERS)), np.ones(3)]
    attempt(*a, np.zeros((N, 7)), np.zeros((N, 2)), np.zeros((N, 7)), np.zeros(3))
    return True
