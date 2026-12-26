"""Reads what a run does not write down itself: the memory of car, actuators and controller, the MPC's prediction, the tires, the limits.

Everything here looks at objects that the simulation or the controller has finished with. Nothing is changed, so a watched run is the same to the
last bit as one that nobody watches (tests/test_phase3_console.py).
"""

from __future__ import annotations

import math

import numpy as np

from ..diagnostics import INPUTS, InputRecorder
from ..sim import agent
from ..tires import accl_constraints, axle_forces

# What decides how a run goes on. group: (whose, what it is, names of the numbers)
MEMORY = {
    "car": ("plant", "state of the car", ("x", "y", "delta", "v", "yaw", "yaw_rate", "slip")),
    "steering delay": ("actuator", "steering rates on their way through the simulator's delay, newest first [rad/s]", None),
    "servo": ("actuator", "the servo's own list of rates that have not acted yet, oldest first [rad/s]", None),
    "commands": ("actuator", "commands in force", ("delta_cmd", "accel_cmd")),
    "lap": ("simulation", "clock and place on the line", ("t", "step", "s", "s_prev", "progress", "e_y", "e_psi", "v_plan", "line point", "max_ey", "off_track_steps")),
    "mpc memory": ("controller", "the MPC's own last commands; its next ones may differ only so much", ("steer_prev", "accel_prev")),
    "mpc plan": ("controller", "the MPC's last prediction, where its next linearization starts: e_y, e_psi, slip, yaw_rate, v, delta, accel for each of 20 steps", None),
    "solver": ("controller", "OSQP: solution, multipliers and step size, where its next solve starts", None),
    "policy memory": ("controller", "the residuals of the last interval, which the policy sees", ("steer", "accel")),
    "pushes": ("simulation", "for each push of the setup: when it began [s], and how many control intervals it still acts", None),  # written by pilot.session.core
}
_NONE = np.empty(0)


def base_of(controller):
    """The MPC controller underneath a learned residual, or the controller itself."""
    return getattr(controller, "base", controller)


def _osqp(controller):
    return getattr(getattr(getattr(base_of(controller), "mpc", None), "solver", None), "_solver", None)


def snapshot(sim, controller) -> dict[str, np.ndarray]:
    """``MEMORY`` at a control instant, before the controller acts: exact copies. Needs the Python kernel; the Rust kernel keeps the queues to itself.

    A controller of another kind may offer ``memory() -> {group: numbers}`` for its own. OSQP keeps more inside than it shows (its slack iterate and
    the factorized matrix). If those differed, the next solution would, and that is compared."""
    car, base, policy, solver = agent(sim.env), base_of(controller), getattr(controller, "policy", None), _osqp(controller)
    mpc = getattr(base, "mpc", None)
    out = {
        "car": car.state,
        "steering delay": car.steer_buffer,
        "servo": sim.servo.pending,
        "commands": [sim.delta_cmd, math.nan if sim.a_mpc is None else sim.a_mpc],
        "lap": [sim.t, sim.step, sim.s, sim.s_prev, sim.progress, sim.e_y, sim.e_psi, sim.vp, sim.i_g, sim.max_ey, sim.n_off],
        "mpc memory": [base.steer_prev, base.accel_prev] if mpc is not None else _NONE,
        "mpc plan": mpc.guess.ravel() if getattr(mpc, "guess", None) is not None else _NONE,
        "solver": np.r_[solver.solution.x, solver.solution.y, solver.get_settings().rho] if solver is not None else _NONE,
        "policy memory": [policy.prev, policy.prev_a] if policy is not None else _NONE,
    }
    if hasattr(controller, "memory"):
        out.update(controller.memory())
    return {k: np.array(v, float) for k, v in out.items()}


def solver_info(controller) -> dict:
    """What OSQP says about the last solve."""
    s = _osqp(controller)
    if s is None:
        return {}
    i = s.info
    return dict(solver_status=str(i.status), solver_iterations=int(i.iter), solver_primal=float(i.prim_res), solver_dual=float(i.dual_res), solver_rho_updates=int(i.rho_updates))


# ------------------------------------------------------------------------------------------------ the MPC's prediction
def on_line(ref, s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, heading) of the reference line at any s, between its points too."""
    s, k = np.mod(s, ref.length), np.r_[ref.s, ref.length]
    x, y = (np.interp(s, k, np.r_[z, z[0]]) for z in (ref.x, ref.y))
    psi = np.unwrap(np.r_[ref.psi, ref.psi[0]])
    return x, y, np.interp(s, k, psi)


def stages(mpc, last_plan: np.ndarray, accel_prev: float, s: float, v: float, tau: float, v_plan_at) -> np.ndarray:
    """Where on the line the MPC puts its predicted states [m]: the places at which it looked up curvature and planned speed.

    They come from its previous prediction, shifted by one step, not from the new one: the same steps as in ``pilot.mpc.SlipMPC.solve``."""
    N, Ts, s, v = mpc.N, mpc.Ts, s + tau * v, v + tau * accel_prev
    if len(last_plan):
        z = last_plan.reshape(N, -1)[:, 4]
        speeds = np.r_[z[1:], z[-1]]
    else:  # first solve of a lap or after a failure: along the speed plan
        speeds, p, u = [], s, v
        for _ in range(N):
            p += Ts * max(u, 0.5)
            u = max(float(v_plan_at(p)) * mpc.speed_scale, 0.5)
            speeds.append(u)
    return s + Ts * np.cumsum(np.maximum(np.r_[v, speeds[:-1]], 0.5))


def prediction(sim, controller, memory: dict) -> dict | None:
    """The MPC's plan for the coming second, on the map. Read between ``sim.plan()`` and the next physics step. None if there is none.

    ``memory``: the snapshot from before the controller acted. ``t``: when the car should be there, the actuator delay included."""
    base = base_of(controller)
    mpc = getattr(base, "mpc", None)
    if mpc is None or not sim.solver_ok or mpc.guess is None:
        return None
    z, p = mpc.guess, mpc.p
    s = stages(mpc, memory["mpc plan"], float(memory["mpc memory"][1]), float(sim.s), float(sim.v), base.tau, sim.vplan_at)
    x, y, psi = on_line(sim.ref, s)
    v = np.maximum(z[:, 4], 0.5)
    return dict(t=sim.t + base.tau + mpc.Ts * np.arange(1, mpc.N + 1), s=np.mod(s, sim.ref.length), x=x - z[:, 0] * np.sin(psi), y=y + z[:, 0] * np.cos(psi),
                e_y=z[:, 0].copy(), e_psi=z[:, 1].copy(), slip=z[:, 2].copy(), yaw_rate=z[:, 3].copy(), v=z[:, 4].copy(), delta=z[:, 5].copy(), accel=z[:, 6].copy(),
                alpha_front=z[:, 5] - z[:, 2] - p["lf"] * z[:, 3] / v, alpha_rear=-z[:, 2] + p["lr"] * z[:, 3] / v, slack=mpc.last_slack.copy())


# ------------------------------------------------------------------------------------------------ tires
def _slide(alpha: float, stiffness: float, peak: float, p: dict) -> float:
    """Slip angle / slip angle of the largest side force. Above 1, more slip gives less force. NaN for tire laws without a peak."""
    if p["tire_model"] != "pacejka" or peak <= 0:
        return math.nan
    c = p["tire_shape_C"]
    return stiffness * abs(alpha) / (c * peak * math.tan(math.pi / (2 * c)))


def tires(state, accel_cmd: float, p: dict) -> dict:
    """Slip and forces at the tires for one state and acceleration command: the numbers of ``pilot.telemetry``, and how far each axle slides.

    ``p``: the parameters of the simulated car, true friction included. No controller sees any of this."""
    x = np.array(state[:7], float)
    x[3] = max(x[3], 0.5)
    a = accl_constraints(state[3], float(np.clip(accel_cmd, -p["a_max"], p["a_max"])), p["v_switch"], p["a_max"], p["v_min"], p["v_max"])
    f = axle_forces(x, a, p, p["tire_model"])
    stiff = p["mu"] if p.get("tire_stiffness_scales_with_mu") else p.get("mu0", p["mu"])
    out = dict(accel_applied=float(a), a_lat=float((f["fyf"] + f["fyr"]) / p["m"]))
    for name, k, cs in (("front", "f", "C_Sf"), ("rear", "r", "C_Sr")):
        fz, xi = f["fz" + k], f["xi" + k] if p.get("tire_derate", "peak") == "peak" else 1.0
        out.update({f"alpha_{name}": float(f["a" + k]), f"fy_{name}": float(f["fy" + k]), f"tire_use_{name}": float(np.hypot(f["fx" + k], f["fy" + k]) / (p["mu"] * fz)) if fz > 0 else 0.0,
                    f"slide_{name}": _slide(f["a" + k], stiff * p[cs] * fz, xi * p["mu"] * fz, p)})
    return out


# ------------------------------------------------------------------------------------------------ limits
FLAGS = {  # code: (lane, level, label, meaning). "broken": a rule or a soft limit is broken; "limit": a hard limit holds something back; "note"
    "solver_failed": ("Solver", "broken", "Solver failed", "the MPC found no solution and repeats its last command"),
    "solver_inexact": ("Solver", "limit", "Solver inexact", "OSQP stopped at a less accurate solution, which the MPC accepts"),
    "plan_slip": ("Slip limit", "broken", "MPC plans too much slip", "the MPC's own plan breaks its soft slip limit"),
    "slip_front": ("Slip limit", "broken", "Front slip above the MPC's limit", "the car's front slip angle is above the limit the MPC plans with"),
    "slip_rear": ("Slip limit", "broken", "Rear slip above the MPC's limit", "the car's rear slip angle is above the limit the MPC plans with"),
    "slide_front": ("Tire grip", "broken", "Front tires slide", "past the slip of the largest side force: more slip gives less force (known to the simulator only)"),
    "slide_rear": ("Tire grip", "broken", "Rear tires slide", "past the slip of the largest side force: more slip gives less force (known to the simulator only)"),
    "steer_angle": ("Steering limit", "limit", "Steering at full lock", "the command is at the largest steering angle, or cut there"),
    "steer_rate": ("Steering limit", "limit", "Steering servo at full speed", "the wheels turn as fast as they can"),
    "steer_step": ("Steering limit", "limit", "MPC steering step at its limit", "the MPC changes its steering command as much as it may in one interval"),
    "accel_step": ("Acceleration limit", "limit", "MPC acceleration step at its limit", "the MPC changes its acceleration command as much as it may in one interval"),
    "motor": ("Acceleration limit", "limit", "Motor or brake at its limit", "the car gives less acceleration than was commanded"),
    "off_line": ("Track", "broken", "Too far from the line", "lateral error above the limit for a safe lap"),
    "tires_off": ("Track", "limit", "Tires off the track", "one to three tires are outside the white lines, which is allowed"),
    "off_track": ("Track", "broken", "Off the track", "all four tires are outside the white lines"),
    "wall_collision": ("Track", "broken", "Hit a wall", "the body touches a wall, which ends the run"),
    "spin": ("Track", "broken", "Spun", "sideslip above the spin limit, which ends the run"),
    "timeout": ("Track", "broken", "Out of time", "the time limit ends the run"),
    "policy_range": ("Policy inputs", "note", "Policy input outside its training range", "the policy sees numbers it was not trained on"),
    "pushed": ("Push", "note", "Pushed from outside", "a side force or a yaw moment from outside acts on the car. No controller is told"),
}
LANES = tuple(dict.fromkeys(f[0] for f in FLAGS.values()))
SLACK, STEER_STEP, ACCEL_STEP = 1e-4, 1e-4, 1e-3  # what counts as reached: the values of pilot.diagnostics.sector_profile


def limits_of(cfg: dict, p: dict) -> dict:
    """The limits of controller, car and rules, in the units of the frames. ``p``: vehicle parameters."""
    w, lim, Ts = cfg["longitudinal"].get("slip_mpc", {}), cfg["limits"], cfg["mpc"]["Ts"]
    return dict(steer=lim["s_max"], steer_rate=lim["sv_max"], steer_step=lim["sv_max"] * Ts, accel=p["a_max"], accel_step=w.get("da_max", math.inf), alpha_front=w.get("alpha_f_max", math.inf),
                alpha_rear=w.get("alpha_r_max", math.inf), e_y=cfg["qualifying"]["max_abs_ey_m"], slip=cfg["geometry"].get("spin_beta_max_rad") or math.inf, residual=cfg.get("residual", {}).get("r_max", 0.0),
                interval_ms=Ts * 1e3, grip=p["mu"] * 9.81)


def flags_of(frame: dict, fine: dict, limits: dict, memory: dict) -> list[str]:
    """Which limits were reached or broken in one control interval, both ends included. ``fine``: {name: every physics step}."""
    top = lambda name: float(np.abs(fine[name]).max())  # noqa: E731
    on = [k for k in ("front", "rear") if top(f"alpha_{k}") > limits[f"alpha_{k}"]]
    out = dict(
        solver_failed=not frame["solver_ok"], solver_inexact=frame.get("solver_status") == "solved inaccurate",
        plan_slip=frame["slack_max"] > SLACK, slip_front="front" in on, slip_rear="rear" in on, slide_front=top("slide_front") > 1.0, slide_rear=top("slide_rear") > 1.0,
        steer_angle=abs(frame["delta_req"]) >= limits["steer"] - STEER_STEP, steer_rate=top("steer_rate_cmd") >= limits["steer_rate"] - 1e-9,
        motor=float(np.abs(fine["accel_applied"] - frame["accel_cmd"]).max()) > 1e-9, off_line=top("e_y") > limits["e_y"], tires_off=1 <= fine["tires_in"].min() <= 3, off_track=fine["tires_in"].min() == 0,
        policy_range=bool(frame["policy_outside"]), pushed=bool(frame["push_force"] or frame["push_moment"]),
    )
    if len(memory["mpc memory"]):
        steer, accel = memory["mpc memory"]
        out.update(steer_step=abs(frame["delta_mpc"] - steer) >= limits["steer_step"] - STEER_STEP, accel_step=abs(frame["a_mpc"] - accel) >= limits["accel_step"] - ACCEL_STEP)
    if frame["ended"] in FLAGS:
        out[frame["ended"]] = True
    return [k for k in FLAGS if out.get(k)]


def policy_seen(controller) -> tuple[np.ndarray, list[str]]:
    """What the policy was shown last, and the names of the inputs that were outside their training range. Empty without a recorder."""
    rec = getattr(getattr(controller, "policy", None), "model", None)
    if not isinstance(rec, InputRecorder) or not rec.seen:
        return _NONE, []
    x = np.array(rec.seen[-1], float)
    rec.seen.clear()
    return x, [INPUTS[i] for i in np.flatnonzero((x < rec.lo) | (x > rec.hi))]
