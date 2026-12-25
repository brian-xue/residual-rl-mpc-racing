"""Tables and figures of docs/phase2_step15.md from the saved step 1.5 runs. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step15_analysis.py
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot import bench, disturb
from pilot.sim import NOMINAL_PARAMS

HERE = pathlib.Path(__file__).parent
FIG = HERE.parents[1] / "docs/assets/phase2"
P1, TEN, FOURTEEN = disturb.spec()["plans"]
PLANS, SPEED = (P1, TEN, FOURTEEN), {P1: 8.4, TEN: 10.0, FOURTEEN: 14.0}
MPC, RL = "slip-mpc", ("slip-rl:0", "slip-rl:1", "slip-rl:2")
CTL = (MPC, *RL)
FIXED = disturb.spec()["places"]["fixed"]
CASE = ["track", "corner", "place", "mu_scale", "kind", "level", "side"]  # one push; the same for every plan and controller
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#222222", "#6b6b6b", "#e4e4e1"
CRIT = disturb.spec()["criteria"]


def interval(d: pd.DataFrame, num: str, den: str):
    """95% bootstrap interval of sum(num) / sum(den) in percent, resampling corners."""
    g = d.groupby(["track", "corner"])[[num, den]].sum().to_numpy(float)
    w = np.random.default_rng(0).multinomial(len(g), np.full(len(g), 1 / len(g)), CRIT["bootstrap"])
    x = 100 * (w @ g[:, 0]) / (w @ g[:, 1])
    a = (100 - CRIT["interval_percent"]) / 2
    return tuple(np.percentile(x, [a, 100 - a]))


def main_set(d):
    """What H1 and H2 use: moderate and strong pushes at the fixed places."""
    return d[d.place.isin(FIXED) & d.level.isin(["moderate", "strong"])]


def paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Run b against run a, push by push, where both have a safe reference."""
    m = a.merge(b, on=CASE, suffixes=("_a", "_b"), validate="one_to_one")
    m = m[(m.twin_failure_a == "") & (m.twin_failure_b == "")]
    m = m.assign(new=(m.safe_a & ~m.safe_b).astype(int), saved=(~m.safe_a & m.safe_b).astype(int), n=1)
    m["net"] = m.new - m.saved
    lo, hi = interval(m, "net", "n")
    return dict(pairs=len(m), failed_ref=int((~m.safe_a).sum()), failed=int((~m.safe_b).sum()), new=int(m.new.sum()), saved=int(m.saved.sum()), points=100 * m.net.mean(), lo=lo, hi=hi)


def speed_effect(d) -> pd.DataFrame:
    """H1, and the same split by place, friction, kind and size."""
    out, m = [], main_set(d)
    groups = [("all", m)] + [(p, d[(d.place == p) & d.level.isin(["moderate", "strong"])]) for p in (*FIXED, "braking")] + [(f"friction {mu:g}", m[m.mu_scale == mu]) for mu in sorted(m.mu_scale.unique())] \
        + [(f"{k}, {lv}", m[(m.kind == k) & (m.level == lv)]) for k in ("side", "yaw") for lv in ("moderate", "strong")]
    for name, g in groups:
        for c in CTL:
            q = g[g.controller == c]
            for p in PLANS[1:]:
                out.append(dict(group=name, controller=c, plan=p, **paired(q[q.plan == P1], q[q.plan == p])))
    t = pd.DataFrame(out)
    t["shown"] = (t.points >= CRIT["material_points"]) & (t.lo > 0)
    return t


def controller_gap(m) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H2: failed with SlipMPC minus failed with the residual, on the same pushes, and how that changes with speed."""
    rows, change = [], []
    for s in (*RL, "all seeds"):
        seeds = RL if s == "all seeds" else (s,)
        per = {}
        for p in PLANS:
            q = m[m.plan == p]
            a = q[q.controller == MPC][[*CASE, "safe", "twin_failure"]]
            z = pd.concat([a.merge(q[q.controller == c][[*CASE, "safe", "twin_failure"]], on=CASE, suffixes=("_m", "_r")).assign(seed=c) for c in seeds])
            z = z[(z.twin_failure_m == "") & (z.twin_failure_r == "")].assign(n=1)
            z["gap"] = (~z.safe_m).astype(int) - (~z.safe_r).astype(int)
            lo, hi = interval(z, "gap", "n")
            rows.append(dict(seed=s, plan=p, pairs=len(z), slipmpc=100 * (~z.safe_m).mean(), residual=100 * (~z.safe_r).mean(), gap=100 * z.gap.mean(), lo=lo, hi=hi))
            per[p] = z.set_index([*CASE, "seed"])
        for p in PLANS[1:]:
            j = per[P1][["gap"]].join(per[p][["gap", "n"]], rsuffix="_fast", how="inner").reset_index()
            j["more"] = j.gap_fast - j.gap
            lo, hi = interval(j, "more", "n")
            change.append(dict(seed=s, plan=p, pairs=len(j), points=100 * j.more.mean(), lo=lo, hi=hi, shown=bool(100 * j.more.mean() >= CRIT["material_points"] and lo > 0)))
    return pd.DataFrame(rows), pd.DataFrame(change)


def gap_by_kind(d, friction=False) -> pd.DataFrame:
    """The residual's advantage and its change from 8.4 to 14 m/s for each kind and size of push, and also for each ``friction``. Not one of
    the planned tests. Mild pushes were driven at friction 0.6 and 1.0 only. ``front_tires``: the largest yaw moment they can give."""
    rows, q, p = [], d[d.place.isin(FIXED)], NOMINAL_PARAMS
    front = p["mu"] * p["m"] * 9.81 * p["lr"] / (p["lf"] + p["lr"]) * p["lf"]  # [N m] at friction 1.0
    for key, m in q.groupby(["kind", "level", *(["mu_scale"] if friction else [])]):
        g, h = controller_gap(m)
        for s in (*RL, "all seeds"):
            x, y = g[g.seed == s].set_index("plan"), h[(h.seed == s) & (h.plan == FOURTEEN)].iloc[0]
            more = dict(mu_scale=key[2], front_tires=front * key[2]) if friction else {}
            rows.append(dict(kind=key[0], level=key[1], **more, seed=s, **{f"{c}_{SPEED[v]:g}": x[c][v] for c in ("slipmpc", "residual", "gap") for v in PLANS}, change=y.points, lo=y.lo, hi=y.hi))
    return pd.DataFrame(rows)


def faster_than_slipmpc(d) -> pd.DataFrame:
    """The residual on a faster plan against SlipMPC on the Phase I plan, push by push: negative = the residual fails less although it is faster."""
    m, rows = main_set(d), []
    a = m[(m.controller == MPC) & (m.plan == P1)][[*CASE, "safe", "twin_failure"]]
    for p in PLANS[1:]:
        for s in (*RL, "all seeds"):
            z = pd.concat([a.merge(m[(m.controller == c) & (m.plan == p)][[*CASE, "safe", "twin_failure"]], on=CASE, suffixes=("_m", "_r")) for c in (RL if s == "all seeds" else (s,))])
            z = z[(z.twin_failure_m == "") & (z.twin_failure_r == "")].assign(n=1)
            z["net"] = (~z.safe_r).astype(int) - (~z.safe_m).astype(int)
            lo, hi = interval(z, "net", "n")
            rows.append(dict(seed=s, plan=p, pairs=len(z), slipmpc_phase1=100 * (~z.safe_m).mean(), residual=100 * (~z.safe_r).mean(), points=100 * z.net.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def shares(d, by) -> pd.DataFrame:
    """Failed runs in percent, over runs with a safe reference."""
    q = d[d.twin_failure == ""]
    g = q.groupby([*by, "plan", "controller"]).safe.agg(runs="size", failed=lambda x: int((~x).sum())).reset_index()
    return g.assign(percent=100 * g.failed / g.runs)


def coverage(d, by=("level", "kind")) -> pd.DataFrame:
    """Every run is in exactly one column. Recovery times only describe the recovered ones."""
    rows = []
    for (*key, p, c), g in d.groupby([*by, "plan", "controller"]):
        u = g[g.twin_failure == ""]
        r = u[u.recovered == True]  # noqa: E712
        q = lambda x, z: float(x.quantile(z)) if len(x) else None  # noqa: E731
        rows.append(dict(**dict(zip(by, key)), plan=p, controller=c, runs=len(g), no_reference=len(g) - len(u), failed=int((~u.safe).sum()), not_recovered=int((u.safe & (u.recovered != True)).sum()),  # noqa: E712
                         recovered=len(r), recovery_s_median=q(r.recovery_s, .5), recovery_s_95=q(r.recovery_s, .95), recovery_m_median=q(r.recovery_m, .5), recovery_m_95=q(r.recovery_m, .95), time_lost_ms_mean=1e3 * float(r.time_lost.mean()),
                         time_lost_ms_95=1e3 * q(r.time_lost, .95), peak_dey_cm=100 * q(u.peak_dey, .5), peak_dbeta=q(u.peak_dbeta, .5), peak_dr=q(u.peak_dr, .5), wall_min_m=q(u.wall_min, .05), use_front=q(u.use_front, .5), use_rear=q(u.use_rear, .5),
                         steer_limited=100 * float(u.steer_limited.mean()), accel_limited=100 * float(u.accel_limited.mean())))
    return pd.DataFrame(rows)


def by_speed(d) -> pd.DataFrame:
    """The same pushes as in H1, sorted by how much faster than on the Phase I plan the car is planned to be where it is pushed."""
    v = {}
    for t in d.track.unique():
        s = d[d.track == t].s.unique()
        for p in PLANS:
            tk = bench.planned_track(t, p)
            v.update({(t, p, x): y for x, y in zip(s, np.interp(s, np.r_[tk.ref.s, tk.ref.length], np.r_[bench.speeds(tk)[0], bench.speeds(tk)[0][0]]))})
    rows, m = [], main_set(d)
    for fam, cs in (("SlipMPC", (MPC,)), ("residual", RL)):
        q = m[m.controller.isin(cs)]
        j = q[q.plan == P1].merge(q[q.plan != P1], on=[*CASE, "controller", "s"], suffixes=("_a", "_b"), validate="one_to_many")
        j = j[(j.twin_failure_a == "") & (j.twin_failure_b == "")]
        j = j.assign(faster=[v[t, b, s] - v[t, P1, s] for t, b, s in zip(j.track, j.plan_b, j.s)], net=(~j.safe_b).astype(int) - (~j.safe_a).astype(int), n=1)
        for name, lo, hi in (("same speed (within 0.1 m/s)", -9, 0.1), ("0.1 to 1", 0.1, 1.0), ("1 to 2", 1.0, 2.0), ("more than 2", 2.0, 99)):
            g = j[(j.faster > lo) & (j.faster <= hi)]
            if len(g):
                a, b = interval(g, "net", "n")
                rows.append(dict(family=fam, faster=name, pairs=len(g), places=g.groupby(["track", "corner", "place"]).ngroups, failed_ref=100 * (~g.safe_a).mean(), failed=100 * (~g.safe_b).mean(), points=100 * g.net.mean(), lo=a, hi=b))
    return pd.DataFrame(rows)


def severity(d) -> pd.DataFrame:
    """How hard the pushes hit, all residual seeds together: medians over all runs with a safe reference, failed ones included. The wall
    clearance is also given for the worst 5% of the runs that stayed safe."""
    q = d[d.twin_failure == ""].assign(family=lambda x: np.where(x.controller == MPC, "SlipMPC", "residual"))
    g = q.groupby(["family", "plan"])
    t = g[["peak_dey", "peak_dbeta", "peak_dr", "wall_min", "use_front", "use_rear"]].median()
    return t.assign(wall_min_safe_5=q[q.safe].groupby(["family", "plan"]).wall_min.quantile(0.05), steer_limited=100 * g.steer_limited.mean(), accel_limited=100 * g.accel_limited.mean(), runs=g.size()).reset_index()


def settling() -> pd.DataFrame:
    """Why a faster car needs longer: sideways motion and rotation of the car alone, small slip, steering held. ``decay``: sum of both decay
    rates; a push fades with half of it."""
    p = NOMINAL_PARAMS
    L, m, g = p["lf"] + p["lr"], p["m"], 9.81
    cf, cr = p["mu"] * p["C_Sf"] * m * g * p["lr"] / L, p["mu"] * p["C_Sr"] * m * g * p["lf"] / L  # [N/rad]
    rows = []
    for v in SPEED.values():
        a = np.array([[-(cf + cr) / (m * v), -1 - (p["lf"] * cf - p["lr"] * cr) / (m * v**2)], [-(p["lf"] * cf - p["lr"] * cr) / p["I"], -(p["lf"] ** 2 * cf + p["lr"] ** 2 * cr) / (p["I"] * v)]])
        w = np.sqrt(np.linalg.det(a))
        rows.append(dict(speed=v, frequency_hz=w / (2 * np.pi), damping_ratio=-np.trace(a) / (2 * w), decay_per_s=-np.trace(a)))
    return pd.DataFrame(rows)


def deviation(d) -> pd.DataFrame:
    """How far the same push moves the car, by place: median of the largest deviation from the undisturbed run. A failed run counts as larger
    than any other, so nothing is left out. All controllers together."""
    q = d[(d.twin_failure == "") & d.place.isin([*FIXED, "braking"])].copy()
    q["peak"] = q.peak_dey.where(q.safe, np.inf)
    return (100 * q.groupby(["kind", "level", "place", "plan"]).peak.median()).rename("peak_cm").reset_index()


def reference_failures(d) -> pd.DataFrame:
    q = d[d.twin_failure != ""]
    return q.groupby(["plan", "controller", "track", "corner", "mu_scale"]).agg(places=("place", lambda x: " ".join(sorted(set(x)))), runs=("safe", "size"), safe_with_the_push=("safe", "sum"), why=("twin_failure", "first")).reset_index()


def failure_kinds(d) -> pd.DataFrame:
    q = d[(d.twin_failure == "") & ~d.safe & d.level.isin(["moderate", "strong"])]
    return q.groupby(["kind", "place", "plan", q.controller.eq(MPC).map({True: "SlipMPC", False: "residual"}), "failure"]).size().rename("runs").reset_index()


def p2_compare(m: pd.DataFrame, old: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H3: the same draw from a reset and in motion."""
    k = ["track", "plan", "controller", "draw"]
    j = m.merge(old.rename(columns={"scenario": "draw"})[[*k, "safe", "failure", "beta0", "yaw_rate0", "delta0", "ey0"]], on=k, suffixes=("", "_reset"), validate="one_to_one")
    rows = []
    for (p, c), g in j.groupby(["plan", "controller"]):
        for s in ("raw", "screened"):
            q = g[g[s]]
            a, b = q.safe_reset, q.safe
            rows.append(dict(set=s, plan=p, controller=c, draws=len(q), failed_reset=int((~a).sum()), failed_motion=int((~b).sum()), only_reset=int((~a & b).sum()), only_motion=int((a & ~b).sum()), same=100 * float((a == b).mean()),
                             no_reference=int((q.twin_failure != "").sum())))
    t = pd.DataFrame(rows).sort_values(["set", "plan", "controller"], key=lambda x: x.map({p: i for i, p in enumerate(PLANS)}) if x.name == "plan" else x)
    ref = t[t.plan == P1].set_index(["set", "controller"])
    t["rise_reset"] = [x.failed_reset - ref.failed_reset[x.set, x.controller] for x in t.itertuples()]
    t["rise_motion"] = [x.failed_motion - ref.failed_motion[x.set, x.controller] for x in t.itertuples()]
    return t, j


def state_audit(j: pd.DataFrame) -> pd.DataFrame:
    """What a P2 start replaces: the driving car just before it is moved, against the steady state the P2 run begins with."""
    x = pd.DataFrame(dict(controller=np.where(j.controller == MPC, "SlipMPC", "residual"), beside_the_line_cm=100 * j.before_e_y.abs(), speed_off_plan=j.before_dv.abs(), course_mrad=1e3 * j.before_course.abs(),
                          sideslip_mrad=1e3 * (j.before_beta - j.beta0).abs(), yaw_rate=(j.before_yaw_rate - j.yaw_rate0).abs(), steering_mrad=1e3 * (j.before_delta - j.delta0).abs(),
                          steering_still_to_come_mrad=1e3 * (j.before_steer_cmd - j.before_delta).abs(), last_residual_mrad=1e3 * j.before_steer_residual.abs()))
    return x.groupby("controller").quantile([0.5, 0.95]).rename_axis(["controller", "quantile"]).reset_index()


# ------------------------------------------------------------------------------------------------ figures
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_places(d, path):
    """Failed runs by place, one line per plan, SlipMPC and residual side by side."""
    t = shares(d[d.level.isin(["moderate", "strong"])], ["place"])
    t["family"] = np.where(t.controller == MPC, "SlipMPC", "Residual, mean of three seeds")
    t = t.groupby(["family", "place", "plan"])[["runs", "failed"]].sum().reset_index().assign(percent=lambda x: 100 * x.failed / x.runs)
    order = ["straight", "approach", "braking", "entry", "apex", "exit"]
    names = ["straight", "approach", "braking\npoint*", "entry", "apex", "exit"]
    tint = {"SlipMPC": ("#f6b79c", ORANGE, "#8f3412"), "Residual, mean of three seeds": ("#9cc3ee", BLUE, "#12406f")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, fam in zip(axes, tint):
        for p, col, mk in zip(PLANS, tint[fam], "os^"):
            q = t[(t.family == fam) & (t.plan == p)].set_index("place").percent.reindex(order)
            ax.plot(range(6), q, color=col, lw=1.2, marker=mk, ms=8, mec="white", mew=1.2, label=f"{SPEED[p]:g} m/s")
        ax.set_xticks(range(6), names)
        ax.set_title(fam, loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
        style(ax)
    axes[0].set_ylabel("failed runs, %", color=INK)
    axes[0].set_ylim(bottom=0)
    fig.text(0.01, 0.01, "Moderate and strong pushes, both kinds, four friction levels. *A different place on each plan.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_sizes(d, path):
    """Failed runs against top speed, per kind and size."""
    t = shares(main_set(d), ["kind", "level"])
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.9), sharex=True, sharey=True)
    title = {"side": "Side push", "yaw": "Yaw push"}
    for ax, (k, lv) in zip(axes, [(k, lv) for k in ("side", "yaw") for lv in ("moderate", "strong")]):
        for c, mk in zip(CTL, "o^sD"):
            q = t[(t.kind == k) & (t.level == lv) & (t.controller == c)].set_index("plan").percent.reindex(PLANS)
            ax.plot([SPEED[p] for p in PLANS], q, color=ORANGE if c == MPC else BLUE, lw=1.2, marker=mk, ms=8, mec="white", mew=1.2, label="SlipMPC" if c == MPC else f"residual s{c[-1]}")
        ax.set_title(f"{title[k]}, {lv}", loc="left", fontsize=10.5, color=INK)
        ax.set_xticks([8.4, 10, 14], ["8.4", "10", "14"])
        ax.set_xlabel("top speed, m/s", color=INK, fontsize=9)
        style(ax)
    axes[0].set_ylabel("failed runs, %", color=INK)
    axes[0].set_ylim(bottom=0)
    h, n = axes[0].get_legend_handles_labels()
    fig.legend(h, n, loc="lower center", ncol=4, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "step15"))
    ap.add_argument("--out", default=str(HERE / "step15_tables"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    runs, out = pathlib.Path(a.runs), pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    read = lambda f: pd.read_csv(f).fillna({"failure": "", "twin_failure": "", "corner": "", "place": ""})  # noqa: E731
    d = read(runs / "pushes.csv.gz")
    t = dict(speed_effect=speed_effect(d), overview=coverage(main_set(d), ()), coverage=coverage(d), by_place=shares(d, ["place", "level"]), by_friction=shares(main_set(d), ["mu_scale"]), by_size=shares(main_set(d), ["kind", "level"]),
             by_track=shares(main_set(d), ["track"]), by_corner=shares(main_set(d), ["track", "corner"]), by_speed=by_speed(d), severity=severity(main_set(d)), settling=settling(), deviation=deviation(d), reference_failures=reference_failures(d), failure_kinds=failure_kinds(d))
    t["gap"], t["gap_change"] = controller_gap(main_set(d))
    t["gap_by_kind"], t["gap_by_kind_friction"], t["faster_than_slipmpc"] = gap_by_kind(d), gap_by_kind(d, friction=True), faster_than_slipmpc(d)
    if (runs / "p2.csv.gz").exists():
        old = bench.load(HERE / "step1_dev")["p2"]
        t["p2_in_motion"], j = p2_compare(read(runs / "p2.csv.gz"), old[old.plan.isin(PLANS)])
        t["p2_state_audit"] = state_audit(j)
    if (runs / "whole_laps.csv.gz").exists():
        w = read(runs / "whole_laps.csv.gz")
        t["whole_laps"] = w[["track", "corner", "place", "plan", "controller", "mu_scale", "kind", "level", "side", "twin_failure", "failure", "fail_t", "recovered", "recovery_s", "time_lost"]]
    for k, x in t.items():
        x.to_csv(out / f"{k}.csv", index=False, float_format="%.4g")
    if not a.no_figures:
        FIG.mkdir(parents=True, exist_ok=True)
        fig_places(d, FIG / "step15_places.png")
        fig_sizes(d, FIG / "step15_sizes.png")
    print("wrote", ", ".join(t))


if __name__ == "__main__":
    main()
