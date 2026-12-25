"""Why the selected configuration failed the final evaluation (docs/phase2_step5.md). Made after the results, changes none of them.

    PYTHONPATH=. uv run python results/phase2/step5_causes.py

1. ``step5_tables/causes.csv``: every disturbed start, what the 12 m/s plan asks for there, and which seeds fail. ``causes_by_plan.csv`` counts them.
2. Drives ten evaluated laps again with telemetry (friction 0.6, start 0, two corners in which seed 0 spins at 12 m/s), stops if one of them
   differs from its saved row, and draws ``docs/assets/phase2/step5_corners.png``.
"""

import argparse
import functools
import pathlib
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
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
    with tempfile.TemporaryDirectory() as f:
        data = drive_again(runs, pathlib.Path(f))
    laps = runs["laps"][(runs["laps"].arm == "candidate") & (runs["laps"].controller == "slip-rl:0") & (runs["laps"].mu_scale == 0.6) & (runs["laps"].scenario == 0)].set_index("track").failure
    data |= {("end", x): laps[x] for x in CORNERS}
    fig_corners(data, pathlib.Path(a.figures) / "step5_corners.png")
    for (name, *who), x in data.items():
        if name in CORNERS:
            s0, s1 = CORNERS[name]
            q = x[(x.s >= s0) & (x.s <= s1) & (x.progress < 150)]
            print(name, *who, f"slides up to {np.degrees(q.slip.abs().max()):.0f}°, rear tires above 95% of their grip for {0.05 * (q.tire_use_rear > 0.95).sum():.2f} s")


if __name__ == "__main__":
    main()
