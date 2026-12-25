"""Why the same share of the grip fails on better roads (docs/phase2_step2a0.md). Records laps on the plan c0.80_v8.4 and compares the rear
slip angle with SlipMPC's soft limit of 0.12 rad: the car's, and the one the MPC plans for the next second. Nothing is changed in the
controllers; the limit does not know the friction. The limit can hold the car back without any slack (exact penalty), so the slack is no test.

    PYTHONPATH=. uv run python results/phase2/step2a0_slip_limit.py [workers]        # 144 laps, 5 to 10 minutes; then table and figure
    PYTHONPATH=. uv run python results/phase2/step2a0_slip_limit.py --tables
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot import bench, oracle
from pilot.checkpoints import find
from pilot.control import make_controller
from pilot.runner import load_config, run
from pilot.sim import NOMINAL_PARAMS as P
from pilot.tires import pacejka

HERE = pathlib.Path(__file__).parent
FIG = HERE.parents[1] / "docs/assets/phase2/step2a0_slip_limit.png"
RUNS = HERE.parents[1] / "runs/step2a0_slip_limit.csv.gz"  # not in git; the same laps come out again
AHEAD = 10  # control steps, 0.5 s
PLAN, MUS, CTL = "c0.80_v8.4", (0.65, 0.8, 1.0), bench.spec()["controllers"]
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#222222", "#6b6b6b", "#e4e4e1"
SHAPE = load_config()["tire"]["C"]


def tire_accel(alpha, mu):
    """Steady lateral acceleration [m/s^2] at which the rear tires run at the slip angle ``alpha`` (Pacejka tires of the plant)."""
    return 9.81 * pacejka(alpha, P["mu"] * P["C_Sr"], mu * P["mu"], SHAPE)


def watch(ctl, rows):
    """A ``stop`` hook that reads the MPC's last plan before every control step and never ends the run."""
    base = getattr(ctl, "base", ctl)

    def stop(sim):
        if sim.n_ctrl:
            z = base.mpc.guess  # (N, 7): e_y, e_psi, beta, r, v, steering, acceleration at the N steps of the horizon
            if z is None:
                rows.append((np.nan,) * 4)
            else:
                v = np.maximum(z[:, 4], 0.5)
                rear, front = -z[:, 2] + P["lr"] * z[:, 3] / v, z[:, 5] - z[:, 2] - P["lf"] * z[:, 3] / v
                rows.append((abs(rear).max(), abs(front).max(), z[AHEAD - 1, 0], z[AHEAD - 1, 4]))
        return False

    return stop


def laps_of(job):
    track, mu, name = job
    oracle.register()
    tk = bench.planned_track(track, oracle.tag(PLAN, mu))
    c, _, seed = name.partition(":")
    ctl, out = make_controller(c, tk.cfg, find(int(seed)) if seed else None), []
    for k, s0 in enumerate(bench.scenarios_of(track)["starts"].s):
        rows = []
        r = run(tk, ctl, bench.requested(tk), mu, float(s0), stop=watch(ctl, rows))
        d = r.log[["t", "progress", "s", "e_y", "v", "v_plan", "yaw_rate", "slip", "slack_max"]].assign(line_kappa=tk.ref.kappa_at(r.log.s.to_numpy()))
        plan = pd.DataFrame(rows, columns=["rear_plan", "front_plan", "ey_plan", "v_ahead"]).reindex(range(len(d)))  # the last plan is not read
        later = AHEAD + round(tk.cfg["mpc"]["delay_comp_s"] / tk.cfg["mpc"]["Ts"])  # the MPC's prediction starts after the delay
        d = pd.concat([d.reset_index(drop=True), plan], axis=1).assign(ey_later=d.e_y.shift(-later).to_numpy())
        out.append(d.assign(track=track, mu=mu, controller=name, start=k, failure=bench.failure(r.metrics)))
    return pd.concat(out)


def table(d) -> pd.DataFrame:
    """Per friction and controller family, over all control steps in corners (planned lateral acceleration above 60% of the cap)."""
    d = d.assign(rear=(-d.slip + P["lr"] * d.yaw_rate / d.v).abs(), need=d.line_kappa.abs() * d.v_plan**2, got=(d.v * d.yaw_rate).abs(), outside=-d.e_y * np.sign(d.line_kappa), family=np.where(d.controller == "slip-mpc", "SlipMPC", "residual"))
    rows = []
    for (mu, fam), g in d.groupby(["mu", "family"], sort=False):
        cap = oracle.limits(PLAN, mu)["a_lat_cap"]
        q = g[(g.need > 0.6 * cap) & (g.progress > 5)]
        laps = g.drop_duplicates(["track", "controller", "start"])
        rows.append(dict(mu_scale=mu, family=fam, laps=len(laps), unsafe=int((laps.failure != "").sum()), cap=cap, at_limit=float(tire_accel(0.12, mu)), rear_95=q.rear.quantile(0.95), rear_max=q.rear.max(),
                         over_limit_percent=100 * (q.rear > 0.12).mean(), slack_percent=100 * (q.slack_max > 1e-4).mean(), plans_at_limit_percent=100 * (q.rear_plan > 0.119).mean(), front_plan_95=q.front_plan.quantile(0.95),
                         expects_outside_cm=100 * (-q.ey_plan * np.sign(q.line_kappa))[q.ey_later.notna()].mean(), is_outside_cm=100 * (-q.ey_later * np.sign(q.line_kappa)).mean(), got_95=q.got.quantile(0.95), speed_share=(q.v / q.v_plan).mean(), outside_95_cm=100 * q.outside.quantile(0.95), steps=len(q)))
    return pd.DataFrame(rows)


def room(d) -> pd.DataFrame:
    """Every corner of the development tracks: distance from the line to the wall on the outside (150 cm: that much or more), and how far to
    the outside of the line each controller gets there [cm], per friction."""
    rows = []
    for t, q in d.groupby("track", sort=False):
        tk, g = bench.bench_track(t), bench.scenarios_of(t)["gates"]
        s_wall, left, right = tk.wall_side_clearance()
        s = np.arange(0, tk.ref.length, 0.1)
        at = lambda x: np.array([bench.sector_at(g, v, g.s.iloc[0], tk.ref.length) for v in x])  # noqa: B023, E731
        k, here, q = tk.ref.kappa_at(s), at(s), q.assign(sector=at(q.s))
        for c in [x for x in g.sector if x.startswith("C")]:
            m = here == c
            turn = np.sign(k[m][np.abs(k[m]).argmax()])  # +1: to the left, the outside is on the right
            wall = np.interp(s[m], s_wall, right if turn > 0 else left).min()
            wide = (-turn * q[q.sector == c].e_y).groupby([q.controller, q.mu]).max()
            rows.append(dict(track=t, corner=c, turn="left" if turn > 0 else "right", wall_cm=100 * wall, **{f"{n}_{mu:g}": 100 * wide.get((x, mu), np.nan) for x, n in zip(CTL, ("SlipMPC", "s0", "s1", "s2")) for mu in MUS}))
    return pd.DataFrame(rows).sort_values(["wall_cm", "track", "corner"])


def figure(d, track="Spielberg", mu=1.0, start=0):
    """One corner: planned and driven speed, rear slip angle, distance to the line."""
    q = d[(d.track == track) & (d.mu == mu) & (d.start == start)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    end = 1.0 + max(q[q.controller == "slip-mpc"].progress.max(), 1)
    for c, col, name in (("slip-mpc", ORANGE, "SlipMPC"), ("slip-rl:2", BLUE, "residual s2")):
        g = q[(q.controller == c) & (q.progress <= end + 12)]
        x = g.progress
        axes[0].plot(x, (-g.slip + P["lr"] * g.yaw_rate / g.v).abs(), color=col, lw=2, label=name)
        axes[1].plot(x, -100 * g.e_y * np.sign(g.line_kappa.where(g.line_kappa.abs() > 0.05).ffill().bfill()), color=col, lw=2, label=name)
        if (g.failure != "").any() and g.progress.max() < end + 1:
            for ax, y in ((axes[0], (-g.slip + P["lr"] * g.yaw_rate / g.v).abs().iloc[-1]), (axes[1], -100 * (g.e_y * np.sign(g.line_kappa.where(g.line_kappa.abs() > 0.05).ffill().bfill())).iloc[-1])):
                ax.plot(x.iloc[-1], y, marker="X", ms=11, color=col, mec="white", mew=1.2, zorder=5)
    axes[0].axhline(0.12, color=MUTED, lw=1, ls=":")
    axes[0].text(0.01, 0.123, "SlipMPC's limit, 0.12 rad", fontsize=8.5, color=MUTED, transform=axes[0].get_yaxis_transform())
    axes[0].set_title("rear slip angle, rad", loc="left", fontsize=10.5, color=INK)
    axes[1].set_title("distance to the outside of the line, cm", loc="left", fontsize=10.5, color=INK)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("distance from the start, m", fontsize=9, color=INK)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    axes[1].annotate("hits the wall", (end - 1, 52), xytext=(8, -14), textcoords="offset points", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)


if __name__ == "__main__":
    if "--tables" not in sys.argv:
        jobs = [(t, mu, c) for t in bench.spec()["tracks"]["dev"] for mu in MUS for c in bench.available(CTL)]
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
            d = pd.concat(ex.map(laps_of, jobs), ignore_index=True)
        RUNS.parent.mkdir(exist_ok=True)
        d.to_csv(RUNS, index=False, float_format="%.6g")
    d = pd.read_csv(RUNS, low_memory=False).fillna({"failure": ""})
    t = table(d)
    (HERE / "step2a0_tables").mkdir(exist_ok=True)
    t.to_csv(HERE / "step2a0_tables/slip_limit.csv", index=False, float_format="%.4g")
    print(t.round(3).to_string())
    w = room(d)
    w.to_csv(HERE / "step2a0_tables/corner_room.csv", index=False, float_format="%.4g")
    print(w.head(8).round(0).to_string())
    print("largest distance to the outside [cm], left and right turns:", w.groupby("turn")[[c for c in w if c[0] == "s"]].max().round(0).to_dict("index"))
    figure(d)
