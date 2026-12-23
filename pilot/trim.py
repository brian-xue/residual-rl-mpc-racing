"""Steady cornering ("trim") state of the ST plant: a start state the car can actually be in.

Given speed v, path curvature kappa and longitudinal acceleration a, find sideslip beta and steering delta with
beta' = r' = 0 at r = v kappa, using the plant's own tire law and friction (``pilot.tires``). This is a property
of the simulator's start state; no controller is told the friction.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import root

from .mpc import SlipMPC
from .sim import vehicle_params
from .tires import axle_forces, st_force_dynamics


def trim_state(v: float, a: float, kappa: float, mu_scale: float) -> dict:
    """{beta, delta, r, a, resid, use_f, use_r}; ``resid`` = max(|r'|, |beta'|), ``use_*`` = |Fy| / peak per axle.

    Raises ValueError when no steady state exists (the corner asks for more grip than there is)."""
    p = vehicle_params(mu_scale, "st")
    law, r = p["tire_model"], v * kappa

    def rates(z):
        return st_force_dynamics(np.array([0.0, 0.0, z[1], v, 0.0, r, z[0]]), np.array([0.0, a]), p, law)[5:7]

    nom = SlipMPC.__new__(SlipMPC)  # its linear-tire steady state is the initial guess
    nom.p = vehicle_params(1.0, "st")
    x0, d0 = nom.steady(v, a, kappa)
    sol = root(rates, [x0[2], d0], tol=1e-12)
    resid = float(np.abs(rates(sol.x)).max())
    beta, delta = map(float, sol.x)
    if resid > 1e-3 or not p["s_min"] <= delta <= p["s_max"]:
        raise ValueError(f"no steady state at v={v:.2f}, a={a:.2f}, kappa={kappa:.3f}, mu_scale={mu_scale} (residual {resid:.2g})")
    f = axle_forces(np.array([0.0, 0.0, delta, v, 0.0, r, beta]), a, p, law)
    peak = [xi * p["mu"] * fz for xi, fz in ((f["xif"], f["fzf"]), (f["xir"], f["fzr"]))]
    return dict(beta=beta, delta=delta, r=r, a=a, resid=resid, use_f=abs(f["fyf"]) / peak[0], use_r=abs(f["fyr"]) / peak[1])
