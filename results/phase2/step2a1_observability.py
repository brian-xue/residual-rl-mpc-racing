"""How much of the friction can be seen in the car's motion? Step 2A-1, part 1 (docs/phase2_step2a1.md).

    PYTHONPATH=. uv run python results/phase2/step2a1_observability.py     # needs runs/phase2_step2a1/dev.npz

Everything here uses the plant's own tire law with the true parameters, so it is about the information in the signals, not about an
estimator. The precision given is the best that comparing one-step predictions with noisy measurements allows (Cramer-Rao). Smoothing the
signals over several steps could do better.
"""

import pathlib

import numpy as np
import pandas as pd

from pilot.sim import NOMINAL_PARAMS, set_plant, vehicle_params
from pilot.tires import axle_forces, st_force_dynamics
from pilot.runner import load_config

HERE = pathlib.Path(__file__).parent
OUT = HERE / "step2a1_tables"
MU = (0.6, 0.65, 0.8, 1.0)
TS, SUB = 0.05, 2  # control interval [s] and RK4 steps in it (5 steps give the same to 1e-6)
# Assumed 1-sigma measurement noise (yaw rate [rad/s], sideslip [rad], speed [m/s]). The simulator has none; without noise any difference,
# however small, would identify the friction exactly.
NOISE = {"low": (0.005, 0.005, 0.02), "medium": (0.02, 0.02, 0.05)}
FLOOR = (0.02, 0.01)  # nobody is surer than this about yaw rate [rad/s] and sideslip [rad] one step ahead, whatever the noise


def params(mu, stiffness=1.0):
    """Vehicle parameters. ``stiffness``: of the tires, relative to the nominal value; one number or (front, rear)."""
    p, (f, r) = vehicle_params(mu, "st"), np.broadcast_to(stiffness, 2)
    return {**p, "C_Sf": p["C_Sf"] * f, "C_Sr": p["C_Sr"] * r}


def step(rows, col, mu, stiffness=1.0, after=None):
    """Yaw rate and sideslip after one control interval, from the measured state, with the measured steering movement and acceleration.
    ``rows``: consecutive samples of one lap (``after``: the samples at the end of each interval, if they are to be others). Fully
    vectorised copy of the plant's lateral dynamics (checked in ``check``)."""
    p = params(mu, stiffness)
    x, y = rows[:-1], rows[1:] if after is None else after
    v0, v1 = np.maximum(x[:, col["v"]], 0.5), np.maximum(y[:, col["v"]], 0.5)
    d0, d1 = x[:, col["delta"]], y[:, col["delta"]]
    a = (v1 - v0) / TS
    r, b = x[:, col["yaw_rate"]].copy(), x[:, col["slip"]].copy()
    h = TS / SUB
    L, m, g = p["lf"] + p["lr"], p["m"], 9.81
    fzf, fzr = m * (g * p["lr"] - a * p["h"]) / L, m * (g * p["lf"] + a * p["h"]) / L
    top = p["mu"]
    lam = fzf / (fzf + fzr)
    fxf, fxr = np.clip(lam * m * a, -top * fzf, top * fzf), np.clip((1 - lam) * m * a, -top * fzr, top * fzr)
    df, dr = np.sqrt(np.maximum((top * fzf) ** 2 - fxf**2, 1e-12)), np.sqrt(np.maximum((top * fzr) ** 2 - fxr**2, 1e-12))
    cf, cr, C = p["mu0"] * p["C_Sf"] * fzf, p["mu0"] * p["C_Sr"] * fzr, p["tire_shape_C"]

    def rate(r, b, k):
        w = k / TS
        v, d = v0 + w * (v1 - v0), d0 + w * (d1 - d0)
        ff = df * np.sin(C * np.arctan(cf / (C * df) * (d - b - p["lf"] * r / v)))
        fr = dr * np.sin(C * np.arctan(cr / (C * dr) * (-b + p["lr"] * r / v)))
        return (p["lf"] * ff - p["lr"] * fr) / p["I"], (ff + fr) / (m * v) - r

    for i in range(SUB):
        t = i * h
        k1 = rate(r, b, t)
        k2 = rate(r + h / 2 * k1[0], b + h / 2 * k1[1], t + h / 2)
        k3 = rate(r + h / 2 * k2[0], b + h / 2 * k2[1], t + h / 2)
        k4 = rate(r + h * k3[0], b + h * k3[1], t + h)
        r, b = r + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), b + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return np.c_[r, b]


def whitener(rows, col, noise=None, mu=0.8, trust=1.0):
    """Turns prediction errors of one step (yaw rate, sideslip) into units of their own uncertainty. A noisy start state is carried through
    the step: 0.005 rad of sideslip alone moves the predicted yaw rate by several hundredths of a rad/s. ``trust``: divides FLOOR."""
    s = np.zeros((len(rows) - 1, 2, 2)) + np.diag(np.square(FLOOR)) / trust**2
    if noise is not None:
        s += np.diag(np.square(noise[:2]))  # the measurement at the end of the step
        z, e = step(rows, col, mu), 1e-4
        for k, sd in zip(("yaw_rate", "slip", "v"), noise):
            moved = rows.copy()
            moved[:, col[k]] += e
            for g in ((step(moved, col, mu, after=rows[1:]) - z) / e, *([(step(rows, col, mu, after=moved[1:]) - z) / e] if k == "v" else [])):
                s += sd**2 * g[:, :, None] * g[:, None, :]
    a = np.sqrt(s[:, 0, 0])
    b = s[:, 0, 1] / a
    c = np.sqrt(s[:, 1, 1] - b**2)
    return lambda q: np.c_[q[:, 0] / a, (q[:, 1] - b * q[:, 0] / a) / c]


def sensitivity(rows, col, mu, e=0.005):
    """d(next yaw rate, next sideslip) / d(friction), and / d(relative stiffness of the front, rear tires); one row per control interval."""
    dmu = (step(rows, col, mu + e) - step(rows, col, mu - e)) / (2 * e)
    df, dr = ((step(rows, col, mu, 1 + e * k) - step(rows, col, mu, 1 - e * k)) / (2 * e) for k in np.eye(2))
    return dmu, df, dr


def usage(rows, col, mu):
    """Share of the peak force used by each axle (privileged)."""
    p = params(mu)
    a = np.r_[np.diff(rows[:, col["v"]]) / TS, 0.0]
    out = []
    for q, ax in zip(rows, a):
        f = axle_forces(np.array([0, 0, q[col["delta"]], max(q[col["v"]], 0.5), 0, q[col["yaw_rate"]], q[col["slip"]]]), ax, p, "pacejka")
        out.append([np.hypot(f["fx" + k], f["fy" + k]) / (p["mu"] * f["fz" + k]) for k in "fr"] + [f["af"], f["ar"]])
    return np.array(out)


def curve() -> pd.DataFrame:
    """The tire curve: how far the force lies below the friction-independent straight line, and what 1% of stiffness error costs."""
    C, rows = NOMINAL_PARAMS.get("tire_shape_C", 1.3), []
    for u in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        z = np.tan(np.arcsin(u) / C)  # B alpha
        short = 1 - u / (C * z)  # force missing against the linear tire
        dF_dmu = u - C * z * np.cos(C * np.arctan(z)) / (1 + z**2)  # dF/dmu at fixed slip, in units of (mu0 Fz)
        dF_dC = C * z * np.cos(C * np.arctan(z)) / (1 + z**2)  # dF/dln(stiffness), in units of (mu Fz)
        rows.append(dict(share_of_peak=u, below_linear_percent=100 * short, force_change_percent_for_10_percent_friction=100 * 0.1 * dF_dmu / u, stiffness_error_percent_that_looks_the_same=100 * 0.1 * dF_dmu / dF_dC))
    return pd.DataFrame(rows)


def combined() -> pd.DataFrame:
    """The rear axle alone, with the plant's own tire law: by how many percent its side force changes when the friction changes by 10%, at
    three slip angles, coasting, braking and accelerating with the 4 m/s^2 of the plan."""
    rows = []
    for mu in MU:
        p = params(mu)
        for slip in (0.02, 0.05, 0.10, 0.15):
            for name, a in (("coasting", 0.0), ("braking", -4.0), ("accelerating", 4.0)):
                f = [axle_forces(np.array([0, 0, 0, 6.0, 0, 0, -slip]), a, {**p, "mu": p["mu"] * k}, "pacejka") for k in (1.0, 1.05, 0.95)]
                rows.append(dict(mu=mu, rear_slip_rad=slip, longitudinal=name, share_of_peak=float(np.hypot(f[0]["fxr"], f[0]["fyr"]) / (p["mu"] * f[0]["fzr"])), side_force_change_percent=float(100 * (f[1]["fyr"] - f[2]["fyr"]) / f[0]["fyr"])))
    return pd.DataFrame(rows)


def steady(v=5.0) -> pd.DataFrame:
    """A steady corner: how much of the low noise one control interval shows of a friction that is 0.05 higher, and how long it would take
    to be sure (two standard deviations). At shares of the 4.94 m/s^2 that the Phase I plan allows, and at 80% of the true grip, coasting
    and with 4 m/s^2 of braking: what a deliberate probe would have to do."""
    from pilot.trim import trim_state

    col, rows = {k: i for i, k in enumerate(("v", "yaw_rate", "slip", "delta"))}, []
    for mu in MU:
        grip = 0.8 * mu * NOMINAL_PARAMS["mu"] * 9.81
        for what, lat, a in (("30% of the plan's limit", 0.3 * 4.93906, 0.0), ("60% of the plan's limit", 0.6 * 4.93906, 0.0), ("the plan's limit", 4.93906, 0.0), ("80% of the true grip", grip, 0.0),
                             ("80% of the true grip, braking", (grip**2 - 16) ** 0.5, -4.0)):
            kappa = lat / v**2
            t = trim_state(v, a, kappa, mu)
            two = np.array([[v, v * kappa, t["beta"], t["delta"]], [v + a * TS, v * kappa, t["beta"], t["delta"]]])
            z = whitener(two, col, NOISE["low"], mu=mu)(step(two, col, mu + 0.05) - step(two, col, mu))[0]
            rows.append(dict(mu=mu, corner=what, lateral=lat, sigmas_per_step=float(np.hypot(*z)), seconds_to_two_sigma=float(TS * (2 / np.hypot(*z)) ** 2)))
    return pd.DataFrame(rows)


def check(rows, col, mu) -> tuple[float, float]:
    """Largest difference between ``step`` and the plant itself (``pilot.tires``), over every 25th row: the vectorised copy is right."""
    p, worst = params(mu), 0.0
    pred = step(rows, col, mu)
    for k in range(20, len(rows) - 1, 25):
        q, z = rows[k], rows[k + 1]
        a, dd = (z[col["v"]] - q[col["v"]]) / TS, (z[col["delta"]] - q[col["delta"]]) / TS
        x = np.array([0, 0, q[col["delta"]], q[col["v"]], 0, q[col["yaw_rate"]], q[col["slip"]]])
        h = TS / SUB
        free = {**p, "sv_min": -1e9, "sv_max": 1e9, "a_max": 1e9, "v_switch": 1e9}
        for _ in range(SUB):
            k1 = st_force_dynamics(x, np.array([dd, a]), free, "pacejka")
            k2 = st_force_dynamics(x + h / 2 * k1, np.array([dd, a]), free, "pacejka")
            k3 = st_force_dynamics(x + h / 2 * k2, np.array([dd, a]), free, "pacejka")
            k4 = st_force_dynamics(x + h * k3, np.array([dd, a]), free, "pacejka")
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        worst = max(worst, float(np.abs(pred[k] - x[[5, 6]]).max()))
    real = np.abs(pred[20:] - rows[21:][:, [col["yaw_rate"], col["slip"]]])
    return worst, float(np.quantile(real, 0.99))


def bound(rows, col, mu, noise, stiffness_sd=None, start=20):
    """Smallest standard deviation (Cramer-Rao) of a friction estimate after each control interval, from the one-step prediction errors of
    yaw rate and sideslip so far. ``stiffness_sd``: front and rear tire stiffness are not known better than this (relative)."""
    w = whitener(rows, col, noise)
    d = [w(z)[start:] for z in sensitivity(rows, col, mu)]
    info = lambda i, j: np.cumsum((d[i] * d[j]).sum(axis=1))  # noqa: E731
    i11 = info(0, 0)
    if stiffness_sd is not None:
        a, b, c, e, f = info(1, 1) + 1 / stiffness_sd**2, info(1, 2), info(2, 2) + 1 / stiffness_sd**2, info(0, 1), info(0, 2)
        i11 = i11 - (e**2 * c - 2 * e * f * b + f**2 * a) / (a * c - b**2)
    return 1 / np.sqrt(np.maximum(i11, 1e-12))


def on_laps(which="dev") -> dict:
    """Operating range, information per place and time to a useful estimate, on driven laps (residual seed 2 and SlipMPC, start 0)."""
    from step2a1_data import load

    laps, rows, col = load(which)
    q = laps[laps.mu.isin(MU) & (laps.start == 0) & laps.controller.isin(["slip-mpc", "slip-rl:2"]) & (laps.failure == "")]
    use, info, first, worst = [], [], [], []
    for x in q.itertuples():
        d = rows[x.first:x.last]
        ids = dict(plan=x.plan, controller=x.controller, track=x.track, mu=x.mu)
        u = usage(d, col, x.mu)
        use.append(dict(**ids, **{f"use_rear_{n}": float(np.quantile(u[:, 1], p)) for n, p in (("50", .5), ("90", .9), ("max", 1))}, **{f"slip_rear_{n}": float(np.quantile(np.abs(u[:, 3]), p)) for n, p in (("50", .5), ("90", .9), ("max", 1))},
                        time_above_half=float((u[:, :2].max(axis=1) > 0.5).mean()), use_front_max=float(u[:, 0].max())))
        worst.append(dict(**ids, copy_error=check(d, col, x.mu)[0], unexplained_99=check(d, col, x.mu)[1]))
        dmu = sensitivity(d, col, x.mu)[0]
        gain = (dmu**2).sum(axis=1)
        ax, lat = np.diff(d[:, col["v"]]) / TS, np.abs(d[:-1, col["kappa"]]) * d[:-1, col["v_plan"]] ** 2
        kind = np.select([(lat > 1.5) & (ax < -1), (lat > 1.5) & (ax > 1), lat > 1.5, ax < -1], ["braking in a corner", "accelerating in a corner", "steady corner", "braking, straight"], "straight")
        for k in ("steady corner", "braking in a corner", "accelerating in a corner", "braking, straight", "straight"):
            info.append(dict(**ids, where=k, time_share=float((kind == k).mean()), information_share=float(gain[kind == k].sum() / gain.sum())))
        prog = d[20:-1, col["progress"]]
        for n, sd in NOISE.items():
            for name, c in (("stiffness known", None), ("stiffness within 5%", 0.05)):
                b = bound(d, col, x.mu, sd, c)
                k = np.flatnonzero(b <= 0.025)  # then an estimate is within 0.05 in 95% of the cases, at best
                first.append(dict(**ids, noise=n, tires=name, seconds=float((k[0] + 20) * TS) if len(k) else np.nan, metres=float(prog[k[0]]) if len(k) else np.nan, sd_after_lap=float(b[-1])))
    return dict(operating_range=pd.DataFrame(use), information=pd.DataFrame(info), time_to_estimate=pd.DataFrame(first), model_check=pd.DataFrame(worst))


def corners(which="dev") -> pd.DataFrame:
    """Which corners say the most: the share of a lap's friction information that every corner gives, Phase I plan, start 0, all controllers.
    A corner is a stretch where the plan asks for more than 1.5 m/s^2 of lateral acceleration in one direction."""
    from step2a1_data import load

    laps, rows, col = load(which)
    q = laps[laps.mu.isin(MU) & (laps.start == 0) & (laps.plan == "v8.4_a4_b4") & (laps.failure == "")]
    out = []
    for x in q.itertuples():
        d = rows[x.first:x.last]
        gain = (sensitivity(d, col, x.mu)[0] ** 2).sum(axis=1)
        prog, v, k, vp = (d[:-1, col[c]] for c in ("progress", "v", "kappa", "v_plan"))
        side = np.where(np.abs(k) * vp**2 > 1.5, np.sign(k), 0).astype(int)
        edge = np.flatnonzero(np.diff(np.r_[0, side, 0]))
        for a, b in zip(edge[:-1], edge[1:]):
            if side[a] == 0 or prog[b - 1] - prog[a] < 1.0:
                continue
            ahead = slice(max(0, a - 40), b)  # 2 s before the corner: how much speed is lost on the way in
            out.append(dict(track=x.track, controller=x.controller, mu=x.mu, at_m=float(prog[a:b].mean()), length_m=float(prog[b - 1] - prog[a]), slowest=float(vp[a:b].min()), speed_drop=float(vp[ahead].max() - vp[a:b].min()),
                            turned_deg=float(np.degrees(np.abs((k[a:b] * v[a:b]).sum() * TS))), time_share=float((b - a) / len(gain)), information_share=float(gain[a:b].sum() / gain.sum())))
    d = pd.DataFrame(out)
    # the same corner in different laps lies at almost the same distance from the start
    d = d.sort_values(["track", "at_m"])
    d["corner"] = d.groupby("track").at_m.transform(lambda s: (s.diff() > 2.0).cumsum() + 1)
    n = q.groupby("track").size()
    g = d.groupby(["track", "corner"])
    t = g[["at_m", "length_m", "slowest", "speed_drop", "turned_deg"]].median()
    return t.join(g[["time_share", "information_share"]].sum().div(n, level="track", axis=0)).assign(laps=g.size()).reset_index()


def transients(which="dev") -> pd.DataFrame:
    """Steady against transient cornering at the same lateral acceleration: friction information per second in every state the car passes
    through, Phase I plan, start 0, all controllers. In units of the information that makes +-0.05 a two-sigma effect in one second."""
    from step2a1_data import load

    laps, rows, col = load(which)
    q = laps[laps.mu.isin(MU) & (laps.start == 0) & (laps.plan == "v8.4_a4_b4") & (laps.failure == "")]
    out = []
    for x in q.itertuples():
        d = rows[x.first:x.last]
        gain = (whitened_sensitivity(d, col, x.mu) ** 2).sum(axis=1) / TS * 0.025**2
        v, r = (d[:, col[c]] for c in ("v", "yaw_rate"))
        lat, turn, ax = np.abs(v * r)[:-1], np.abs(np.diff(r)) / TS, np.abs(np.diff(v)) / TS
        out.append(pd.DataFrame(dict(mu=x.mu, gain=gain, lat=pd.cut(lat, [1.5, 3, 4, 6]), yaw=np.where(turn < 3, "steady", "turning in or out"), long=np.where(ax < 1.5, "coasting", "braking or accelerating"))))
    d = pd.concat(out).dropna()
    return d.groupby(["mu", "lat", "long", "yaw"], observed=True).gain.agg(["size", "mean"]).rename(columns=dict(size="steps", mean="information_per_second")).reset_index()


def whitened_sensitivity(rows, col, mu, e=0.005):
    """Change of the predicted yaw rate and sideslip per unit of friction, in units of the low noise."""
    w = whitener(rows, col, NOISE["low"], mu=mu)
    return w((step(rows, col, mu + e) - step(rows, col, mu - e)) / (2 * e))


if __name__ == "__main__":
    c = load_config()
    set_plant(c["model"], c["tire"])
    OUT.mkdir(exist_ok=True)
    t = curve()
    t.to_csv(OUT / "tire_curve.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string(index=False))
    t = combined()
    t.to_csv(OUT / "combined_slip.csv", index=False, float_format="%.4g")
    print(t.pivot_table(index=["mu", "rear_slip_rad"], columns="longitudinal", values=["share_of_peak", "side_force_change_percent"]).round(2).to_string())
    t = steady()
    t.to_csv(OUT / "steady_corner.csv", index=False, float_format="%.4g")
    print(t.pivot(index="corner", columns="mu", values="seconds_to_two_sigma").round(1).to_string())
    for name, d in on_laps().items():
        d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4g")
        keys = [k for k in ("mu", "plan", "noise", "tires", "where") if k in d]
        print(f"\n{name}\n", d.groupby(keys, sort=False).mean(numeric_only=True).round(4).to_string())
    t = transients()
    t.to_csv(OUT / "transients.csv", index=False, float_format="%.4g")
    print("\ntransients\n", t.pivot_table(index=["lat", "long", "yaw"], columns="mu", values=["information_per_second", "steps"], observed=True).round(3).to_string())
    t = corners()
    t.to_csv(OUT / "corners.csv", index=False, float_format="%.4g")
    print("\ncorners\n", t.sort_values(["track", "information_share"], ascending=[True, False]).groupby("track").head(4).round(3).to_string(index=False))
