"""Plant definitions for the vehicle-model audit (analysis only; nothing under pilot/ or site-packages is changed).

Plants, all F1TENTH-sized, all with the same "core" state c = [x, y, delta, v, yaw, r, beta]:
  st_pac   our current plant: ST + simplified Pacejka + friction circle (pilot.tires), mu scales the peak only
  std      Gym-Khana STD: ST + wheel-spin states + PAC2002 tires (f1tenth_std_vehicle_params), mu scales p_dy1/p_dx1
  mb       Gym-Khana MB (CommonRoad multi-body, 29 states) with an F1TENTH parameter set built HERE (none ships
           with Gym-Khana): Froude-scaled from CommonRoad vehicle 1, known F1TENTH values overriding, STD's tire
  mb_sttire  the same MB, but PAC2002 small-slip stiffness and peak set to ST's identified values, so the tire law
           is close to st_pac's and what remains is multi-body structure (suspension, 4 wheels, wheel spin)

Friction: mu_scale multiplies the peak coefficients (p_dy1, p_dx1) or ST's mu; small-slip stiffness is kept.
"""

from __future__ import annotations

import copy

import numpy as np
from gymkhana.envs.dynamic_models import init_mb, init_std, vehicle_dynamics_mb, vehicle_dynamics_std
from gymkhana.envs.gymkhana_env import GKEnv

from pilot.sim import set_plant, vehicle_params
from pilot.tires import vehicle_dynamics_st_tire

ST = GKEnv.f1tenth_vehicle_params()
FULL = GKEnv.fullscale_vehicle_params()
STDP = GKEnv.f1tenth_std_vehicle_params()

# ---------------------------------------------------------------------- MB parameters for a 1:10 car
LAM_L = (ST["lf"] + ST["lr"]) / (FULL["lf"] + FULL["lr"])  # length scale (wheelbase) 0.138
LAM_M = ST["m"] / FULL["m"]  # mass scale 0.00305
# Froude scaling (same g): time ~ sqrt(L); stiffness ~ m/L; damping ~ m/sqrt(L); torsion ~ m L; inertia ~ m L^2
_SCALE = {
    "K_sf": LAM_M / LAM_L, "K_sr": LAM_M / LAM_L, "K_ras": LAM_M / LAM_L, "K_zt": LAM_M / LAM_L,
    "K_sdf": LAM_M / LAM_L**0.5, "K_sdr": LAM_M / LAM_L**0.5, "K_rad": LAM_M / LAM_L**0.5,
    "K_tsf": LAM_M * LAM_L, "K_tsr": LAM_M * LAM_L,
    "I_Phi_s": LAM_M * LAM_L**2, "I_y_s": LAM_M * LAM_L**2, "I_uf": LAM_M * LAM_L**2, "I_ur": LAM_M * LAM_L**2,
    "I_xz_s": LAM_M * LAM_L**2,
    "h_raf": LAM_L, "h_rar": LAM_L,
    "D_f": 1 / LAM_L, "D_r": 1 / LAM_L, "E_f": 1.0, "E_r": 1.0,
    "K_lt": LAM_L / LAM_M,
}
MB_OVERRIDES = {  # known (or STD-assumed) F1TENTH values
    "m_uf": 0.25, "m_ur": 0.25,  # 2 wheels x 107.5 g (STD's wheel mass) + hub, per axle (assumed)
    "T_f": 0.24, "T_r": 0.24,  # track width, = 2 x geometry.tire_half_track_m
    "h_s": 0.074, "h_cg": 0.074,  # ST's h (CG height); Froude-scaled value would be 0.077
    "R_w": STDP["R_w"], "I_y_w": STDP["I_y_w"], "T_sb": STDP["T_sb"], "T_se": STDP["T_se"],
}


def mb_params(mu_scale: float = 1.0, tire: str = "std") -> dict:
    p = {k: FULL[k] * s for k, s in _SCALE.items()}
    p.update(MB_OVERRIDES)
    for k in ("lf", "lr", "h", "m", "s_min", "s_max", "sv_min", "sv_max", "v_switch", "a_max", "v_min", "v_max",
              "width", "length", "C_Sf", "C_Sr", "mu"):
        p[k] = ST[k]
    p["I_z"] = p["I"] = ST["I"]
    p["m_s"] = p["m"] - p["m_uf"] - p["m_ur"]
    p.update({k: v for k, v in STDP.items() if k.startswith("tire_")})
    if tire == "st":  # ST-identified small-slip stiffness and mu0 peak (one value for both axles: MB has one tire)
        mu0 = ST["mu"]
        p["tire_p_ky1"] = -mu0 * 0.5 * (ST["C_Sf"] + ST["C_Sr"])
        p["tire_p_dy1"] = mu0
        p["tire_p_dx1"] = mu0
        p["tire_p_cy1"] = 1.3  # st_pac's shape factor
        p["tire_p_ey1"] = 0.0
    p["tire_p_dy1"] *= mu_scale
    p["tire_p_dx1"] *= mu_scale
    p["mu"] = ST["mu"] * mu_scale
    return p


def std_params(mu_scale: float = 1.0) -> dict:
    p = copy.deepcopy(STDP)
    for k in ("s_min", "s_max", "a_max"):  # STD's own set widens these; use the ST stack's limits
        p[k] = ST[k]
    p["I"] = p["I_z"]
    p["tire_p_dy1"] *= mu_scale
    p["tire_p_dx1"] *= mu_scale
    p["mu"] *= mu_scale
    return p


def st_pac_params(mu_scale: float = 1.0) -> dict:
    set_plant("st", {"model": "pacejka"})
    return vehicle_params(mu_scale)


# ---------------------------------------------------------------------- state maps
def to_core(name: str, x: np.ndarray) -> np.ndarray:
    if name.startswith("mb"):
        vx, vy = x[3], x[10]
        return np.array([x[0], x[1], x[2], np.hypot(vx, vy), x[4], x[5], np.arctan2(vy, vx)])
    return np.asarray(x[:7], float).copy()


def from_core(name: str, c: np.ndarray, p: dict) -> np.ndarray:
    c = np.asarray(c, float)
    if name.startswith("mb"):
        return init_mb(c, p)
    if name == "std":
        return init_std(c, p)
    return c.copy()


class Plant:
    def __init__(self, name: str, mu_scale: float = 1.0, dt: float = 0.001):
        self.name, self.mu, self.dt = name, mu_scale, dt
        if name == "st_pac":
            self.p, self.f = st_pac_params(mu_scale), vehicle_dynamics_st_tire
        elif name == "std":
            self.p, self.f = std_params(mu_scale), vehicle_dynamics_std
        elif name == "mb":
            self.p, self.f = mb_params(mu_scale, "std"), vehicle_dynamics_mb
        elif name == "mb_sttire":
            self.p, self.f = mb_params(mu_scale, "st"), vehicle_dynamics_mb
        else:
            raise ValueError(name)

    def init(self, core):
        return from_core(self.name, core, self.p)

    def step(self, x, u, T):
        """RK4 with inputs u = [steering velocity, acceleration] held for T seconds, in steps of self.dt."""
        n = max(1, int(round(T / self.dt)))
        h = T / n
        f, p = self.f, self.p
        for _ in range(n):
            k1 = f(x, u, p)
            k2 = f(x + h / 2 * k1, u, p)
            k3 = f(x + h / 2 * k2, u, p)
            k4 = f(x + h * k3, u, p)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def core(self, x):
        return to_core(self.name, x)


PLANTS = ("st_pac", "std", "mb", "mb_sttire")
