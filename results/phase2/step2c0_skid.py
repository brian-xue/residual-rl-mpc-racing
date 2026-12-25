"""What does the skid itself tell about the friction? An addition to docs/phase2_step2c0.md, made after its results were known: exploratory, it decides nothing.

    PYTHONPATH=. uv run python results/phase2/step2c0_skid.py               # after ``step2c0_run.py audit``; writes results/phase2/step2c0_tables/skid.csv

Only recorded signals, no car is driven. For every failed yaw push on L1: the state at the end of the push (0.1 s) and the commands are known, so the model of
the car says for each friction ratio what the yaw rate and the sideslip will be one interval (or two) later. The estimate is the friction ratio that fits
the recorded values best. Noise, tire errors and the smallest error that is believed are those of step 2A-1.
"""

import numba
import numpy as np
import pandas as pd
import step2c0_analysis as an
import step2c0_run as run

from pilot import recover as rc

MU = np.round(np.arange(0.40, 1.3001, 0.005), 4)
FLOOR = (0.02, 0.01)  # [rad/s], [rad]: no model of a car is better than that over one interval (step 2A-1)
NOISE = {"exact signals": (0.0, 0.0, 0.0), "small noise": (0.005, 0.005, 0.02), "medium noise": (0.02, 0.02, 0.05)}  # yaw rate, sideslip, speed (step 2A-1)
CASES = [("exact signals", 1.0), ("small noise", 1.0), ("small noise", 0.95), ("small noise", 1.05), ("medium noise", 1.0)]  # and the tire stiffness that the car believes in, times the true one
L = rc.P["lf"] + rc.P["lr"]


@numba.njit(cache=True)
def _wheels(delta, cmds, sv_max):
    """Angle and queue of the steering at every control instant, from the commands alone."""
    n, m = cmds.shape
    out, pends = np.empty((n, m)), np.empty((n, m, 2))
    for i in range(n):
        d, pend = delta[i], np.zeros(2)
        for j in range(m):
            out[i, j], pends[i, j] = d, pend
            for _ in range(5):
                d += 0.01 * rc._servo(cmds[i, j], d, pend, 0.01, sv_max, False)
    return out, pends


@numba.njit(cache=True)
def _ahead(x0, pend0, steer, accel, ps):
    """Yaw rate and sideslip after each interval, for each push and friction ratio."""
    n, m, k = len(x0), steer.shape[1], len(ps)
    out, zero = np.empty((n, k, m, 2)), np.zeros(2)
    for i in range(n):
        for q in range(k):
            x, pend = x0[i].copy(), pend0[i].copy()
            for j in range(m):
                rc._interval(x, pend, steer[i, j], accel[i, j], zero, ps[q])
                out[i, q, j] = x[5], x[6]
    return out


def table() -> pd.DataFrame:
    s = an.read(f"signals_{run.C['line']}", run.BIG)
    s = s[s.failure != ""].assign(yaw_rate=lambda d: d.dr + d.v * d.steer_line / L)
    w = {c: s[s.k.between(-1, 4)].pivot(index=an.AIDS, columns="k", values=c) for c in ("v", "yaw_rate", "slip", "delta", "delta_cmd", "accel_cmd")}
    ok = np.all([w[c].notna().all(axis=1) for c in w], axis=0)  # not over within 0.2 s
    w = {c: d[ok] for c, d in w.items()}
    wheel, pend = _wheels(w["delta"][-1].to_numpy(), w["delta_cmd"].to_numpy(), rc.SV_MAX)
    err = np.abs(wheel - w["delta"].to_numpy()).max(axis=0)
    print(f"{ok.sum()} of {len(ok)} failed pushes last longer than 0.2 s. Largest error of the wheel angle worked out from the commands, 0 to 0.2 s: {err[1:].max():.4f} rad")
    true = w["v"].index.get_level_values("mu_scale").to_numpy(float)
    rng, rows = np.random.default_rng(3), []
    for name, stiff in CASES:
        noise = NOISE[name]
        seen = {c: w[c].to_numpy() + a * rng.standard_normal(w[c].shape) for c, a in zip(("yaw_rate", "slip", "v"), noise)}
        n = len(true)
        x0 = np.c_[np.zeros((n, 2)), wheel[:, 3], seen["v"][:, 3], np.zeros(n), seen["yaw_rate"][:, 3], seen["slip"][:, 3]]  # column 3: k = 2, the push is over
        ps = [list(rc.params_of(float(m))) for m in MU]
        for p in ps:
            p[2], p[3] = p[2] * stiff, p[3] * stiff
        ps = np.array(ps)
        got = _ahead(x0, pend[:, 3], w["delta_cmd"].to_numpy()[:, 3:5], w["accel_cmd"].to_numpy()[:, 3:5], ps)
        sig = [np.sqrt(f**2 + 2 * a**2) for f, a in zip(FLOOR, noise)]
        fit = sum(((got[..., i] - seen[c][:, None, 4:6]) / sig[i]) ** 2 for i, c in enumerate(("yaw_rate", "slip")))
        for steps in (1, 2):
            est = MU[fit[:, :, :steps].sum(axis=2).argmin(axis=1)]
            for road, g in [("all", np.ones(n, bool)), *((f"{m0:g}", true == m0) for m0 in np.unique(true))]:
                e = est[g] - true[g]
                rows.append(dict(signals=name, stiffness=stiff, seen_until=0.1 + 0.05 * steps, friction=road, n=int(g.sum()), median=float(np.median(e)), median_abs=float(np.median(np.abs(e))), p90_abs=float(np.quantile(np.abs(e), 0.9)),
                                 too_high=100 * float((e > 0.02).mean()), too_low=100 * float((e < -0.02).mean())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = table()
    t.to_csv(an.OUT / "skid.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(t[t.friction == "all"].round(4).to_string(index=False))
