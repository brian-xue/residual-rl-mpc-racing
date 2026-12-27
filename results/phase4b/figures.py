"""Figures of docs/phase4b.md, from the tables of analysis.py. Only the example drives a car, and needs the policy files for it.

    PYTHONPATH=. uv run python results/phase4b/figures.py
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
FIG = HERE.parents[1] / "docs/assets/phase4b"
BLUE, ORANGE, GREEN, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8b8b86", "#222222", "#6b6b6b", "#e4e4e1"  # as in the figures of Phases II and IV-A
SETS, DELAYS = dict(dev="Development", val="Validation"), [0, 50, 100, 150, 200]
read = lambda folder, name: pd.read_csv(folder / f"{name}.csv", keep_default_na=False, na_values=[""])  # noqa: E731


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def by_delay(ax, title, percent=True):
    """An axis with the delay to the right. What no controller can reach is grey."""
    ax.axvspan(-12, 25, color="#f1f1ee", lw=0, zorder=0)
    ax.set_xlim(-12, 212)
    ax.set_xticks(DELAYS)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    if percent:
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}%")
    clean(ax)


def line(ax, d, y, lo=None, hi=None, color=BLUE, label="", shift=0.0, **style):
    x = d.delay_ms.to_numpy(float) + shift
    if lo:
        ax.vlines(x, d[lo], d[hi], color=color, lw=1.6, alpha=0.45, zorder=2)
    ax.plot(x, d[y], color=color, lw=2, marker="o", ms=7, mec="white", mew=1, label=label, zorder=3, **style)


def legend(fig, ax, n):
    h, names = ax.get_legend_handles_labels()
    fig.legend(h, names, loc="outside upper left", ncols=n, frameon=False, fontsize=9.5, handlelength=3.2)


def fig_window(w, lim, path):
    """How many of the failed pushes can still be saved, by the time of the change."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, where in zip(axes, SETS):
        s = lim[(lim.set == where) & (lim.pushes == "all pushes") & (lim.what == "search")]
        line(ax, s, "saved_share", "saved_lo", "saved_hi", GREEN, "Best steering of any kind, found with the true model (lower bound of what is possible)")
        for o, c, n, dx in (("hindsight: four changes", BLUE, "Best of the four changes of the residual, in hindsight", -2), ("hindsight: four nudges", ORANGE, "Best of the four nudges, in hindsight (control)", 2)):
            line(ax, w[(w.set == where) & (w.pushes == "all pushes") & (w.option == o)], "saved_share", "saved_lo", "saved_hi", c, n, dx)
        by_delay(ax, f"{SETS[where]}, all pushes")
        ax.set_ylim(0, 100)
        ax.text(6, 3, "no sign\nof it yet", fontsize=8.5, color=MUTED, ha="center", va="bottom")
        ax.set_xlabel("Change this long after the push begins (ms)", fontsize=9.5, color=MUTED)
    axes[0].set_ylabel("Saved, of the failed pushes", fontsize=9.5, color=MUTED)
    legend(fig, axes[0], 1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_groups(w, path):
    """The same for each kind of push and friction level."""
    cols = [("yaw, moderate", "Yaw, moderate"), ("yaw, strong", "Yaw, strong"), ("side", "Side"), ("yaw, friction 0.6", "Yaw, friction 0.6"), ("yaw, friction 0.65", "0.65"), ("yaw, friction 0.8", "0.8"), ("yaw, friction 1", "1.0")]
    fig, axes = plt.subplots(2, len(cols), figsize=(15, 5.6), sharex=True, sharey=True, layout="constrained")
    for row, where in zip(axes, SETS):
        for ax, (g, n) in zip(row, cols):
            for o, c, name in (("hindsight: four changes", BLUE, "Best of the four changes, in hindsight"), ("hindsight: four nudges", ORANGE, "Best of the four nudges, in hindsight (control)")):
                d = w[(w.set == where) & (w.pushes == g) & (w.option == o)]
                line(ax, d, "saved_share", color=c, label=name)
            by_delay(ax, n)
            ax.set_ylim(0, 105)
            ax.set_xticks([0, 100, 200])
            ax.set_title(f"{n} ({int(d.failed.iloc[0])} failed)", fontsize=10, color=INK, loc="left")
        row[0].set_ylabel(f"{SETS[where]}\nsaved, of the failed", fontsize=9.5, color=MUTED)
    fig.supxlabel("Change this long after the push begins (ms)", fontsize=9.5, color=MUTED)
    legend(fig, axes[0, 0], 2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_single(w, path):
    """Every change on its own, for all pushes: a rule that needs no future. What it saves of the failed ones and what it loses of the safe ones."""
    names = {"off": "Residual off", "half": "Half of it", "seed0": "Seed 0", "seed1": "Seed 1"}
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.6), sharex=True, sharey=True, layout="constrained")
    for row, where in zip(axes, SETS):
        for ax, (v, n) in zip(row, names.items()):
            d = w[(w.set == where) & (w.pushes == "all pushes") & (w.option == v)]
            line(ax, d, "saved_share", "saved_lo", "saved_hi", BLUE, "Saved, of the failed pushes", -2)
            line(ax, d, "lost_share", "lost_lo", "lost_hi", ORANGE, "Lost, of the safe pushes (about three times as many)", 2)
            by_delay(ax, n)
            ax.set_ylim(0, 42)
        row[0].set_ylabel(SETS[where], fontsize=9.5, color=MUTED)
    fig.supxlabel("Change this long after the push begins, always (ms)", fontsize=9.5, color=MUTED)
    legend(fig, axes[0, 0], 2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_limits(w, lim, path):
    """What the unchanged seed 2 would save if one physical limit were gone from this moment on."""
    show = (("instant", GREEN, "-", "Steering without delay and rate limit"), ("friction", ORANGE, "-", "Full grip"), ("rate", GREEN, ":", "Only no rate limit"), ("delay", GREEN, "--", "Only no delay"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, where in zip(axes, SETS):
        for what, c, ls, n in show:
            line(ax, lim[(lim.set == where) & (lim.pushes == "all pushes") & (lim.what == what)], "saved_share", color=c, label=n, ls=ls)
        line(ax, w[(w.set == where) & (w.pushes == "all pushes") & (w.option == "hindsight: four changes")], "saved_share", color=BLUE, label="Real car, best of the four changes in hindsight")
        by_delay(ax, f"{SETS[where]}, all pushes")
        ax.set_ylim(0, 100)
        ax.set_xlabel("Limit gone, or change, this long after the push begins (ms)", fontsize=9.5, color=MUTED)
    axes[0].set_ylabel("Saved, of the failed pushes", fontsize=9.5, color=MUTED)
    legend(fig, axes[0], 3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_known(n, s, path):
    """When the push is noticed, and when its outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for g, c, name in (("yaw", BLUE, "Yaw pushes"), ("side", ORANGE, "Side pushes")):
        for where, ls in (("dev", "--"), ("val", "-")):
            line(axes[0], n[(n.set == where) & (n.pushes == g)], "noticed", color=c, label=f"{name}, {SETS[where].lower()}", ls=ls)
    by_delay(axes[0], "The push has raised an alarm")
    axes[0].set_ylim(0, 104)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.02))
    for where, ls in (("dev", "--"), ("val", "-")):
        line(axes[1], s[(s.set == where) & (s.question == "will it fail as it is?")], "auc", "lo", "hi", GREEN, f"Will it fail as it is? {SETS[where]}", -2 if where == "dev" else 2, ls=ls)
    q = s[s.question != "will it fail as it is?"]
    q = q[~q.arm.str.contains("0.0")]
    for where, ls in (("dev", "--"), ("val", "-")):
        d = q[q.set == where].groupby("delay_ms").auc.mean().reset_index()
        line(axes[1], d, "auc", color=GRAY, label=f"Does this change save it or lose it? Mean of four, {SETS[where].lower()}", ls=ls)
    axes[1].axhline(0.5, color=MUTED, lw=1)
    by_delay(axes[1], "How often the model puts the right one of two pushes first", False)
    axes[1].set_ylim(0, 1.04)
    axes[1].text(-8, 0.51, "chance", fontsize=8.5, color=MUTED, va="bottom")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.supxlabel("Time after the push begins (ms)", fontsize=9.5, color=MUTED)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_example(index: pd.DataFrame, path, name="window-closes"):
    """One push and the same change at each delay: the steering wheels and the car."""
    from pilot.session import experiment

    i = index[index.file.str.startswith(f"{name}.")].iloc[0]
    e = experiment.load(HERE / "console" / i.file)
    e.drive()
    runs = [r.session for r in e.runs]
    t0, shades = i.push_begins_s, ["#0b3d78", "#2a78d6", "#6aa5e8", "#96bfee", "#bcd6f5"]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.2), sharex=True, layout="constrained")
    mine = [r for r in runs if r.changes and r.changes[-1].as_dict()[i.change_key] is not None and not r.changes[-1].steps][:5]
    for r, c, lw in [*zip(mine, shades, [2] * 5), (runs[0], INK, 2)]:
        t, y = (np.concatenate([f["fine"][n] for f in r.frames]) for n in ("t", "delta"))
        rot = np.concatenate([f["fine"]["yaw_rate"] - f["fine"]["v"] * float(r.track.ref.kappa_at(f["s"])) for f in r.frames])
        ey, x = np.concatenate([f["fine"]["e_y"] for f in r.frames]), t - t0
        m = (x > -0.1) & (x < 1.5)
        late = round((r.changes[-1].at * 0.05 - t0) * 1000) if r.changes else None
        for ax, v in zip(axes, (y, rot, ey)):
            ax.plot(x[m], v[m], color=c, lw=lw, label="As it was" if late is None else f"Change at {late} ms: {'safe' if r.verdict['safe'] else 'fails'}")
            if not r.verdict["safe"] and x[-1] < 1.5:
                ax.plot(x[-1], v[-1], color=c, marker="x", ms=8, mew=2)
                if ax is axes[2] and not r.changes:
                    ax.annotate("hits a wall" if "wall" in r.verdict["text"] else "ends", (x[-1], v[-1]), (8, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    for ax, n in zip(axes, ("Steering angle\nof the wheels (rad)", "Rotation that is not\nthe corner's (rad/s)", "Distance from\nthe line (m)")):
        ax.axvspan(0, 0.1, color=GRID, lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylabel(n, fontsize=9.5, color=MUTED)
        clean(ax)
    for y in (-0.5, 0.5):
        axes[2].axhline(y, color=MUTED, lw=1, ls=":")
    axes[0].set_title(f"{i.track}, friction {i.friction:g}, {i.what}. Change: {i.change}", fontsize=10.5, color=INK, loc="left")
    axes[2].set_xlabel("Seconds after the push begins", fontsize=9.5, color=MUTED)
    legend(fig, axes[0], 3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=pathlib.Path, default=HERE / "tables")
    ap.add_argument("--out", type=pathlib.Path, default=FIG)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    w, lim = read(a.tables, "window"), read(a.tables, "limits")
    fig_window(w, lim, a.out / "window.png")
    fig_groups(w, a.out / "groups.png")
    fig_single(w, a.out / "single.png")
    fig_limits(w, lim, a.out / "limits.png")
    fig_known(read(a.tables, "noticed"), read(a.tables, "signals"), a.out / "known.png")
    if (HERE / "console/index.csv").exists():
        fig_example(read(HERE / "console", "index"), a.out / "example.png")


if __name__ == "__main__":
    main()
