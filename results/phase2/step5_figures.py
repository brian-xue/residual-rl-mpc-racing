"""Figures of docs/phase2_step5.md and docs/phase2_summary.md, from the tables of step5_analysis.py and step2b1_analysis.py. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step5_figures.py

Not part of the freeze: it draws what the frozen analysis has written.
"""

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import step5_analysis as an  # noqa: E402

from pilot import bench, final, score  # noqa: E402

FIG = HERE.parents[1] / "docs/assets/phase2"
BLUE, PALE, GRAY, ORANGE, INK, MUTED, GRID = "#2a78d6", "#9cc3ef", "#8b8b86", "#eb6834", "#222222", "#6b6b6b", "#e4e4e1"
GROUPS = dict(new="New geometry", reverse="New direction")
SEEN = (9.7, 10.7)  # gain of the slowest controller at 12 m/s on L2, development and validation tracks (step 2B-1)


def clean(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0)


def fig_result(t: pd.DataFrame, path):
    """Every track and direction: lap time won by each seed, and failed disturbed starts of the three seeds together."""
    t = t[t.group.isin(GROUPS) & t.controller.isin(an.RL)]
    rows = [(g, *k) for g in GROUPS for k in t[t.group == g][["track", "direction"]].drop_duplicates().itertuples(index=False)]
    y, at = {}, 0.0
    for i, r in enumerate(rows):
        at += 1.9 if i and rows[i - 1][0] != r[0] else 1.0
        y[r] = at
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.36 * at + 1.9), sharey=True, layout="constrained", width_ratios=[1.25, 1])
    a, b = axes
    a.axvspan(*SEEN, color=GRID, lw=0, zorder=0)
    a.axvline(an.R["min_gain_percent"], color=MUTED, lw=1, ls=":")
    for r, h in y.items():
        z = t[(t.group == r[0]) & (t.track == r[1]) & (t.direction == r[2])]
        for arm, color, size in (("slower", PALE, 6), ("candidate", BLUE, 7.5)):
            a.plot(z[z.arm == arm].gain, [h] * len(an.RL), "o", color=color, ms=size, mec="white", mew=0.8, clip_on=False)
        c = z[z.arm == "candidate"]
        ref, new = int(c.raw_ref.sum()), int(c.raw.sum())
        b.plot([ref, new], [h, h], color=GRID, lw=3, zorder=1)
        b.plot(ref, h, "o", color=GRAY, ms=12 if ref == new else 7.5, mec="white", mew=0.8, zorder=3)  # a ring where both are the same
        if c.unsafe.sum():
            who = ", ".join(f"seed {q.controller[-1]}: {q.unsafe} of {q.laps} unsafe" for q in c[c.unsafe > 0].itertuples())
            a.annotate(who, (0.01, h), xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=9, color=INK)
            a.plot(c[c.unsafe > 0].gain, [h] * int((c.unsafe > 0).sum()), "X", color=ORANGE, ms=9, mec="white", mew=0.8, zorder=5)
        b.plot(new, h, "o", color=BLUE, ms=7.5, mec="white", mew=0.8, zorder=3)
    a.set_yticks(list(y.values()), [f"{r[1]}{', reverse' if r[2] == 'reverse' and r[0] == 'new' else ''}" for r in y], color=INK)
    for g, name in GROUPS.items():
        if any(r[0] == g for r in y):
            a.annotate(name, (0, min(h for r, h in y.items() if r[0] == g) - 0.75), xycoords=("axes fraction", "data"), xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=9.5, color=INK, weight="bold")
    a.set_ylim(at + 0.7, -0.1)
    a.set_xlim(0, None)
    b.set_xlim(-0.5, None)
    a.set_xlabel("flying laps faster than today's Phase I, %", fontsize=9.5, color=INK)
    b.set_xlabel(f"failed disturbed starts (P2-raw), of {100 * len(an.RL)}", fontsize=9.5, color=INK)
    dot = lambda c: plt.Line2D([], [], color=c, marker="o", ls="", ms=7.5, mec="white")  # noqa: E731
    cross = plt.Line2D([], [], color=ORANGE, marker="X", ls="", ms=8.5, mec="white")
    a.legend([dot(BLUE), dot(PALE), cross, plt.Rectangle((0, 0), 1, 1, color=GRID), plt.Line2D([], [], color=MUTED, lw=1, ls=":")], ["12 m/s, one dot per seed", "10 m/s", "12 m/s, seed with unsafe laps", "12 m/s on the ten tracks used before", "required: 5%"], loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=9)
    b.legend([dot(GRAY), dot(BLUE)], ["today's Phase I", "12 m/s on L2"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    for ax in axes:
        clean(ax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(7, integer=True))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_maps(runs: dict, m: dict, folder, path, names=None):
    """The new tracks: how much faster the selected plan is, and where disturbed starts fail."""
    names = names or [x["track"] for x in m["lines"] if x["generated"]]
    size = [np.ptp(np.c_[t.x, t.y], axis=0) for t in (final.track_on(folder, n, "L2", "forward", next(x["generated"] for x in m["lines"] if x["track"] == n)).ref for n in names)]
    wide = [max(0.45, w / h) for w, h in size]  # every map as high as the figure
    fig, axes = plt.subplots(1, len(names), figsize=(5.3 * sum(wide) + 2.2, 6.0), layout="constrained", squeeze=False, width_ratios=wide)
    d = score.p2_sets(runs["p2"])["raw"]
    for ax, name in zip(axes[0], names):
        gen = next(x["generated"] for x in m["lines"] if x["track"] == name)
        tk = {x: final.track_on(folder, name, x, "forward", gen) for x in final.LINES}
        v = {k: bench.speeds(bench.with_plan(tk[a["line"]], bench.plans()[a["plan"]]))[0] for k, a in final.spec()["arms"].items() if k in ("reference", "candidate")}
        ref = tk["L2"].ref
        more = v["candidate"] - v["reference"][[tk["L0"].ref.project(x, y)[2] for x, y in zip(ref.x, ref.y)]]
        xy = np.c_[ref.x, ref.y]
        lc = LineCollection(np.stack([xy, np.roll(xy, -1, 0)], 1), array=more, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#d9d9d5", "#9cc3ef", BLUE, "#123f78"]), norm=plt.Normalize(0, 3.6), lw=4, capstyle="round")
        ax.add_collection(lc)
        for arm, color, mark, size in (("reference", GRAY, "o", 5), ("candidate", ORANGE, "X", 8)):
            f = d[(d.arm == arm) & (d.track == name) & ~d.safe & d.controller.isin(an.RL)]
            for direction, g in f.groupby("direction"):
                line = final.track_on(folder, name, final.spec()["arms"][arm]["line"], direction, gen).ref
                i = line.idx(g.fail_s.to_numpy())
                ax.plot(line.x[i], line.y[i], mark, color=color, ms=size, mec="white", mew=0.7, ls="", zorder=5)
        ax.set_aspect("equal")
        ax.margins(0.06)
        ax.autoscale_view()
        ax.set_axis_off()
        ax.set_title(name, loc="left", fontsize=11, color=INK)
    bar = fig.colorbar(lc, ax=axes[0].tolist(), shrink=0.55, pad=0.03, aspect=18)
    bar.set_label("planned speed above today's Phase I, m/s", fontsize=9, color=INK)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    fig.legend([plt.Line2D([], [], color=c, marker=k, ls="", ms=s, mec="white") for c, k, s in ((GRAY, "o", 6), (ORANGE, "X", 9))], ["failed disturbed start: today's Phase I", "failed disturbed start: 12 m/s on L2"], loc="outside lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_story(path):
    """Phase II in one picture, from the ten tracks used before the final test (step 2B-1): lap time won against failures, on the old and the new line."""
    d = pd.read_csv(HERE / "step2b1_tables/controllers.csv")
    d = d[(d.family == "residual") & d.line.isin(["L0", "L2"])].assign(n=lambda x: x.set.map(dict(dev=400, val=600)), w=lambda x: x.set.map(dict(dev=4, val=6)))
    d = d.assign(gain=d.gain * d.w)
    d = d.groupby(["line", "speed"])[["raw", "n", "gain", "w"]].sum().assign(raw=lambda x: 100 * x.raw / x.n, gain=lambda x: x.gain / x.w)
    f = pd.read_csv(HERE / "step2b1_tables/frontier.csv")
    d = d.join(f[f.controller != "slip-mpc"].groupby(["line", "speed"]).yaw.mean())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for ax, k, title in zip(axes, ("raw", "yaw"), ("Disturbed starts that fail, %", "Pushes that turn the car and end in a failure, %")):
        for line, color, mark in (("L0", GRAY, "o"), ("L2", BLUE, "s")):
            z = d.loc[line].sort_index()
            ax.plot(z.gain, z[k], color=color, lw=2, marker=mark, ms=8, mec="white", mew=1.2, zorder=3)
            for v, q in z.iterrows():
                ax.annotate(f"{v:g} m/s" if v == 8.4 else f"{v:g}", (q.gain, q[k]), xytext=(0, 9 if line == "L0" or k == "raw" else -17), textcoords="offset points", ha="center", fontsize=9, color=INK)
        today = d.loc[("L0", 8.4), k]
        if k == "raw":
            ax.axhline(today + 1, color=MUTED, lw=1, ls=":")
            ax.annotate("allowed: today's Phase I + 1 point", (1, today + 1), xycoords=("axes fraction", "data"), xytext=(-4, -12), textcoords="offset points", fontsize=8.5, color=MUTED, ha="right")
        ax.margins(x=0.08)
        ax.set_ylim(0, 1.14 * d[k].max())
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("lap time won against today's Phase I, %", fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.legend([plt.Line2D([], [], color=c, marker=m, lw=2, ms=8, mec="white") for c, m in ((GRAY, "o"), (BLUE, "s"))], ["Phase I line", "line with 35 cm of room at every wall"], loc="outside lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(an.RUNS))
    ap.add_argument("--scenarios", default=str(final.DIR))
    ap.add_argument("--tables", default=str(an.OUT))
    ap.add_argument("--out", default=str(FIG))
    a = ap.parse_args()
    out, folder = pathlib.Path(a.out), pathlib.Path(a.scenarios)
    out.mkdir(parents=True, exist_ok=True)
    print(fig_story(out / "phase2_story.png").round(2).to_string())
    if not (pathlib.Path(a.tables) / "by_track.csv").exists():
        return print("no tables of step 5 yet")
    fig_result(pd.read_csv(pathlib.Path(a.tables) / "by_track.csv"), out / "step5_result.png")
    runs, m = an.load(a.runs, folder)
    fig_maps(runs, m, folder, out / "step5_maps.png")


if __name__ == "__main__":
    main()
