"""Why the selected configuration failed the final evaluation (docs/phase2_step5.md). Made after the results, changes none of them.

    PYTHONPATH=. uv run python results/phase2/step5_causes.py

1. ``step5_tables/causes.csv``: every disturbed start, what the 12 m/s plan asks for there, and which seeds fail. ``causes_by_plan.csv`` counts them.
2. ``causes_by_room.csv`` and ``docs/assets/phase2/step5_room.png``: failed starts of every track that Phase II has driven, beside the room that
   the Phase I line has there.
3. ``causes_pushes.csv``: failed pushes at each friction level.
4. Drives ten evaluated laps again with telemetry (friction 0.6, start 0, two corners in which seed 0 loses the car at 12 m/s), stops if one of
   them differs from its saved row, and writes ``causes_corners.csv`` and ``docs/assets/phase2/step5_corners.png``.
"""

import argparse
import functools
import pathlib
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import step2b1_analysis as before  # noqa: E402
import step5_analysis as an  # noqa: E402
from step5_figures import BLUE, FIG, GRAY, GRID, INK, MUTED, ORANGE  # noqa: E402

from pilot import bench, final, score  # noqa: E402

FASTER = 0.05  # [m/s] planned above Phase I by more than this counts as faster
BRAKING = -0.5  # [m/s²] planned acceleration below this counts as braking
CORNERS = dict(SaoPaulo=(20, 95), YasMarina=(150, 190))  # [m] along L2
LAPS = [("candidate", "slip-rl:0"), ("candidate", "slip-rl:1"), ("candidate", "slip-rl:2"), ("candidate", "slip-mpc"), ("slower", "slip-rl:0")]


def starts(runs: dict, m: dict, t: dict, folder=final.DIR) -> pd.DataFrame:
    """One row per disturbed start: the two plans at that place, and the seeds that fail in each arm."""
    gen, group, a = {x["track"]: x["generated"] for x in m["lines"]}, {(c["track"], c["direction"]): c["group"] for c in m["cases"]}, final.spec()["arms"]
    rows = []
    for (name, direction), q in t["p2_draws"].groupby(["track", "direction"], sort=False):
        tk = {x: final.track_on(folder, name, x, direction, gen[name]) for x in final.LINES}
        at = {}
        for arm in ("reference", "candidate"):
            ref = tk[a[arm]["line"]].ref
            v, acc = bench.speeds(bench.with_plan(tk[a[arm]["line"]], bench.plans()[a[arm]["plan"]]))[:2]
            xy = tk["L0"].ref
            i = [int(ref.project(xy.x[j], xy.y[j])[2]) for j in xy.idx(q.s.to_numpy())]
            at[arm] = v[i], acc[i]
        rows.append(pd.DataFrame(dict(group=group[name, direction], track=name, direction=direction, scenario=q.draw.to_numpy(), mu_scale=q.mu_scale.to_numpy(), raw=q.raw.to_numpy(bool), screened=q.screened.to_numpy(bool),
                                      v_phase1=at["reference"][0], v=at["candidate"][0], a=at["candidate"][1])))
    d = pd.concat(rows, ignore_index=True)
    d["plan"] = np.select([d.v <= d.v_phase1 + FASTER, d.a < BRAKING], ["not faster", "faster, braking"], "faster, not braking")
    p = runs["p2"][runs["p2"].controller.isin(an.RL) & ~runs["p2"].safe]
    key = ["track", "direction", "scenario"]
    f = p.groupby([*key, "arm"]).controller.agg(lambda c: "".join(sorted(x[-1] for x in c))).unstack().rename(columns=lambda c: f"fails_{c}")
    return d.merge(f.reset_index(), on=key, how="left").fillna({c: "" for c in f})


def by_plan(d: pd.DataFrame) -> pd.DataFrame:
    """Failed raw starts of the three seeds, by what the 12 m/s plan asks for where the start is."""
    d = d[d.raw]
    n = d.filter(like="fails_").apply(lambda c: c.str.len()).rename(columns=lambda c: c.replace("fails_", ""))
    g = pd.concat([d[["group", "plan"]], n], axis=1)
    return pd.concat([g.groupby(["group", "plan"])[list(n)].sum(), 3 * g.groupby(["group", "plan"]).size().rename("runs")], axis=1).reset_index()


def by_room(runs: dict) -> pd.DataFrame:
    """Failed disturbed starts of the three seeds on all tracks of Phase II, beside the share of the Phase I line with less than 35 cm of room."""
    arm = {an.NAME[x]: x for x in ("reference", "slower", "candidate")}
    p = pd.concat([*(before.load(w)["p2"].assign(group="used before") for w in ("dev", "val")), runs["p2"]], ignore_index=True)
    p = p[p.controller.isin(an.RL) & p.plan.isin(arm)].assign(arm=lambda d: d.plan.map(arm))
    lines = pd.concat([pd.read_csv(HERE / f"{x}_tables/geometry.csv") for x in ("step2b1", "step5")])
    share, rows = lines[lines.line == "L0"].set_index("track").short_share, []
    for (group, name, direction), q in p.groupby(["group", "track", "direction"]):
        r = dict(group=group, track=name, direction=direction, short_share=share[name])
        for kind, x in score.p2_sets(q).items():
            r[f"{kind}_runs"] = int((x.arm == "candidate").sum())
            r |= {f"{kind}_{a}": an.failed(x[x.arm == a].safe) for a in arm.values()}
        rows.append(r)
    return pd.DataFrame(rows).sort_values("short_share").reset_index(drop=True)


def pushes_by_friction(runs: dict) -> pd.DataFrame:
    """Failed pushes of the three seeds at each friction level, over the pushes that both arms can be judged on."""
    p = runs["pushes"][runs["pushes"].controller.isin(an.RL)]
    a, b = p[p.arm == "reference"], p[p.arm == "candidate"]
    key = ["group", "track", "direction", "corner", "place", "controller", "mu_scale", "kind", "level", "side"]
    j = a.merge(b, on=key, suffixes=("_ref", ""), validate="one_to_one")
    j = j[(j.twin_failure == "") & (j.twin_failure_ref == "")]
    return j.groupby(["group", "kind", "mu_scale"]).agg(runs=("safe", "size"), reference=("safe_ref", an.failed), candidate=("safe", an.failed)).reset_index()


def braking(name: str, arm: str, t: dict, m: dict, folder=final.DIR) -> float:
    """How far before the first corner of a reversed track the plan begins to brake [m]."""
    a, gen = final.spec()["arms"][arm], {x["track"]: x["generated"] for x in m["lines"]}[name]
    old, tk = final.track_on(folder, name, "L0", "reverse", gen).ref, final.track_on(folder, name, a["line"], "reverse", gen)
    g = t["gates"][(t["gates"].track == name) & (t["gates"].direction == "reverse")]
    j = int(old.idx(g[g.sector == "C1"].s.iloc[0]))
    i = int(tk.ref.project(old.x[j], old.y[j])[2])
    acc = np.roll(bench.speeds(bench.with_plan(tk, bench.plans()[a["plan"]]))[1], -i)[::-1]  # backwards from the corner
    near = np.flatnonzero(acc < BRAKING)[0]  # last point before the corner where it brakes
    if near * tk.ref.ds > 1.0:
        return 0.0
    whole = np.flatnonzero(acc[near:] >= 0.0)[0]  # and where that braking has begun
    return float((near + whole) * tk.ref.ds)


def drive_again(runs: dict, out: pathlib.Path) -> dict:
    """{(track, arm, controller): telemetry} of laps that are the saved ones to the last digit."""
    names = {(an.NAME[arm], c) for arm, c in LAPS}
    js = [j for j in final.jobs(final.DIR, "L2") if j["kind"] == "laps" and j["track"] in CORNERS and j["mu_scale"] == 0.6 and j["scenario"] == 0 and (j["plan"], j["controller"]) in names]
    r = bench.drive(js, 5, traces=out, setup=functools.partial(final.register, final.DIR, "L2"))["laps"]
    m = r.merge(runs["laps"], on=["track", "direction", "plan", "controller", "mu_scale", "scenario"], suffixes=("", "_saved"))
    same = (m.outcome == m.outcome_saved) & np.isclose(m.max_ey, m.max_ey_saved, atol=1e-6) & np.isclose(m.beta_max, m.beta_max_saved, atol=1e-6)
    if len(m) != len(LAPS) * len(CORNERS) or not same.all():
        sys.exit(f"error: {int((~same).sum())} of {len(m)} laps differ from the saved ones")
    print(f"{len(m)} laps driven again, all as saved")
    find = lambda t, arm, c: next(out.rglob(f"{an.NAME[arm]}_{t}_*{c.replace(':', '')}.csv.gz"))  # noqa: E731
    return {(t, arm, c): pd.read_csv(find(t, arm, c)) for t in CORNERS for arm, c in LAPS}


def fig_corners(data: dict, path):
    """How far the car slides in the two corners."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), layout="constrained", sharex="col", height_ratios=[1, 1.7])
    look = {("candidate", "slip-rl:0"): (ORANGE, 2.6, "-", "seed 0, 12 m/s"), ("candidate", "slip-rl:1"): (BLUE, 1.8, "-", "seed 1, 12 m/s"), ("candidate", "slip-rl:2"): ("#123f78", 1.8, "-", "seed 2, 12 m/s"),
            ("candidate", "slip-mpc"): (GRAY, 1.8, "-", "SlipMPC alone, 12 m/s"), ("slower", "slip-rl:0"): (ORANGE, 1.8, (0, (3, 2)), "seed 0, 10 m/s")}
    for (top, low), (name, (s0, s1)) in zip(axes.T, CORNERS.items()):
        for (arm, c), (color, width, dash, label) in look.items():
            d = data[name, arm, c]
            d = d[(d.s >= s0) & (d.s <= s1) & (d.progress < 150)]
            top.plot(d.s, d.v, color=color, lw=width, ls=dash)
            low.plot(d.s, np.degrees(d.slip.abs()), color=color, lw=width, ls=dash, label=label)
            if (arm, c) == ("candidate", "slip-rl:0"):
                low.plot(d.s.iloc[-1], np.degrees(abs(d.slip.iloc[-1])), "X", color=color, ms=10, mec="white", mew=0.8, zorder=5)
                low.annotate({"spin": "spin", "wall_collision": "wall"}.get(data["end", name], ""), (d.s.iloc[-1], np.degrees(abs(d.slip.iloc[-1]))), xytext=(9, -3), textcoords="offset points", fontsize=9.5, color=INK)
        top.set_title(f"{name}, reverse, friction 0.6", loc="left", fontsize=10.5, color=INK)
        top.set_ylim(0, 13)
        low.set_ylim(0, 62)
        low.set_xlim(s0, s1)
        low.set_xlabel("distance along the line, m", fontsize=9.5, color=INK)
    axes[0, 0].set_ylabel("speed, m/s", fontsize=9.5, color=INK)
    axes[1, 0].set_ylabel("slide angle, degrees", fontsize=9.5, color=INK)
    for ax in axes.ravel():
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_room(d: pd.DataFrame, path):
    """Failed disturbed starts of Phase I and of the candidate, against the room that the Phase I line has."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
    fresh = d.group == "new"
    x = 100 * d.short_share + fresh * np.where(d.direction == "reverse", 0.45, -0.45)  # both directions of a map share one line: side by side
    ref, new = 100 * d.raw_reference / d.raw_runs, 100 * d.raw_candidate / d.raw_runs
    ax.vlines(x, ref, new, color=GRID, lw=2.5, zorder=1)
    for y, color, size, label in ((ref, GRAY, np.where(ref == new, 150, 60), "today's Phase I"), (new, BLUE, 60, "12 m/s on L2")):  # a ring where both are the same
        ax.scatter(x, y, s=size, color=color, edgecolor="white", linewidth=0.9, zorder=3)
        ax.plot([], [], "o", color=color, ms=7.5, mec="white", label=label)
    top = max(ref.max(), new.max())
    for name in d[fresh].track.unique():
        q = x[fresh & (d.track == name)].mean()
        ax.annotate(f"{name}, new", (q, max(ref[fresh & (d.track == name)].max(), new[fresh & (d.track == name)].max())), xytext=(-10, 9) if q < 8 else (0, 9), textcoords="offset points", ha="left" if q < 8 else "center", fontsize=9.5, color=INK)
    ax.set_xlim(0, 65)
    ax.set_ylim(-0.25, top + 0.7)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.set_xlabel("share of the lap on which the Phase I line has less than 35 cm to a wall", fontsize=9.5, color=INK)
    ax.set_ylabel("failed disturbed starts (P2-raw)", fontsize=9.5, color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(an.OUT))
    ap.add_argument("--figures", default=str(FIG))
    a = ap.parse_args()
    (runs, m), t = an.load(), final.load(final.DIR)[1]
    d = starts(runs, m, t)
    n = by_plan(d)
    raw = score.p2_sets(runs["p2"])["raw"]
    if n.candidate.sum() != an.failed(raw[(raw.arm == "candidate") & raw.controller.isin(an.RL)].safe) or n.runs.sum() != 3 * int(d.raw.sum()):
        sys.exit("error: the counts do not add up to those of the analysis")
    d.to_csv(pathlib.Path(a.out) / "causes.csv", index=False, float_format="%.6g")
    n.to_csv(pathlib.Path(a.out) / "causes_by_plan.csv", index=False)
    print(n.to_string(index=False))
    z = by_room(runs)
    for g, q in z[z.group != "used before"].groupby("group"):
        if q.raw_candidate.sum() != n[n.group == g].candidate.sum():
            sys.exit("error: the counts by room do not add up")
    z.to_csv(pathlib.Path(a.out) / "causes_by_room.csv", index=False, float_format="%.6g")
    fig_room(z, pathlib.Path(a.figures) / "step5_room.png")
    print(z.to_string(index=False))
    print("rank correlation of failed raw starts with the share:", {c: round(float(z.short_share.corr(z[f"raw_{c}"], method="spearman")), 2) for c in ("reference", "slower", "candidate")})
    y = pushes_by_friction(runs)
    y.to_csv(pathlib.Path(a.out) / "causes_pushes.csv", index=False)
    print(y.to_string(index=False))
    with tempfile.TemporaryDirectory() as f:
        data = drive_again(runs, pathlib.Path(f))
    laps = runs["laps"][(runs["laps"].arm == "candidate") & (runs["laps"].controller == "slip-rl:0") & (runs["laps"].mu_scale == 0.6) & (runs["laps"].scenario == 0)].set_index("track").failure
    data |= {("end", x): laps[x] for x in CORNERS}
    fig_corners(data, pathlib.Path(a.figures) / "step5_corners.png")
    rows = [dict(track=x, arm="reference", brakes_m=braking(x, "reference", t, m)) for x in CORNERS]
    for (name, *who), x in data.items():
        if name in CORNERS:
            s0, s1 = CORNERS[name]
            q = x[(x.s >= s0) & (x.s <= s1) & (x.progress < 150)]
            rows.append(dict(track=name, arm=who[0], controller=who[1], brakes_m=braking(name, who[0], t, m), slide_deg=np.degrees(q.slip.abs().max()), rear_above_95_s=0.05 * (q.tire_use_rear > 0.95).sum(), residual_max=q.delta_res.abs().max(), end=data["end", name] if who == ["candidate", "slip-rl:0"] else ""))
    c = pd.DataFrame(rows).sort_values("track", kind="stable")
    c.to_csv(pathlib.Path(a.out) / "causes_corners.csv", index=False, float_format="%.4g")
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
