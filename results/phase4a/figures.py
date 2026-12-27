"""Figures of docs/phase4a.md, from the tables of analysis.py and the recorded runs. Drives nothing.

    PYTHONPATH=. uv run python results/phase4a/figures.py
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
FIG = HERE.parents[1] / "docs/assets/phase4a"
BLUE, ORANGE, GREEN, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8b8b86", "#222222", "#6b6b6b", "#e4e4e1"  # as in the figures of Phase II
SETS = dict(dev="Development", val="Validation", final="Historical final test")
SEEDS, BEST = (0, 1, 2), 2
read = lambda folder, name: pd.read_csv(folder / f"{name}.csv", keep_default_na=False, na_values=[""])  # noqa: E731


def clean(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left" if axis == "x" else "bottom"]].set_visible(False)
    ax.spines[["bottom" if axis == "x" else "left"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def fig_pairs(t: pd.DataFrame, path):
    """Rescued to the right, caused to the left, in percent of the scenarios of each kind."""
    kinds = ["P2-raw", "side pushes, moderate", "side pushes, strong", "yaw pushes, moderate", "yaw pushes, strong"]
    sets = [s for s in SETS if (t.set == s).any()]
    fig, axes = plt.subplots(1, len(sets), figsize=(11.5, 5.6), sharey=True, layout="constrained")
    for ax, where in zip(np.atleast_1d(axes), sets):
        for i, k in enumerate(kinds):
            for j, s in enumerate(SEEDS):
                y, r = i * 4 + j, t[(t.set == where) & (t.kind == k) & (t.seed == s)]
                if r.empty:
                    if j == 1:
                        ax.text(0, y, "not driven with SlipMPC alone", va="center", ha="center", fontsize=8.5, color=MUTED, backgroundcolor="white")
                    continue
                r = r.iloc[0]
                a, b = 100 * r["RL causes failure"] / r.runs, 100 * r["RL rescues"] / r.runs
                ax.barh(y, b, height=0.82, color=BLUE)
                ax.barh(y, -a, height=0.82, color=ORANGE)
                ax.text(b + 0.6, y, f"{int(r['RL rescues'])}", va="center", fontsize=8.5, color=INK)
                ax.text(-a - 0.6, y, f"{int(r['RL causes failure'])}", va="center", ha="right", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(SETS[where], fontsize=10.5, color=INK, loc="left")
        ax.set_xlim(-24, 34)
        ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):g}%")
        clean(ax)
    ax = np.atleast_1d(axes)[0]
    ax.set_yticks([i * 4 + j for i in range(len(kinds)) for j in range(3)], [f"{k}   s{s}" if s == 1 else f"s{s}" for k in kinds for s in SEEDS])
    ax.invert_yaxis()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)], labels=["RL causes failure: SlipMPC alone is safe", "RL rescues: SlipMPC alone fails"], loc="outside upper left", ncols=2, frameon=False, fontsize=9.5)
    fig.supxlabel("Share of the scenarios of that kind; numbers are runs", fontsize=9.5, color=MUTED)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_branches(t: pd.DataFrame, path, who=f"seed {BEST}"):
    """What a change 0.1 s after the push saves of the failed ones, and what it loses of the safe ones."""
    seeds = [f"residual of seed {s}" for s in SEEDS if s != BEST]
    order = ["residual off", "residual halved", *seeds, "residual x 1.5", "off or half, hindsight", "nudge left or right, hindsight", "off, half or another seed, hindsight"]
    d = t[(t.what == "all pushes") & (t.who == who) & (t.instant == "after")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, (v, title) in zip(axes, (("saved", "Failed pushes that it saves"), ("lost", "Safe pushes that it loses"))):
        for i, o in enumerate(order):
            for where, dy, color in (("dev", -0.17, GRAY), ("val", 0.17, BLUE)):
                r = d[(d.set == where) & (d.option == o)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r[f"{v}_lo"], r[f"{v}_hi"]], [i + dy] * 2, color=color, lw=2, solid_capstyle="round")
                ax.plot(r[f"{v}_share"], i + dy, "o", color=color, ms=8, mec="white", mew=1)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlim(left=0)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
        ax.axhline(len(order) - 3.5, color=GRID, lw=0.8)
        clean(ax)
    axes[0].set_yticks(range(len(order)), [o[0].upper() + o[1:] for o in order])
    axes[0].invert_yaxis()
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=c, lw=2, ms=8, mec="white") for c in (GRAY, BLUE)], labels=["Development", "Validation"], loc="outside upper left", ncols=2, frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


NAMES = dict(speed="Speed", over_plan="Speed above the plan", curvature="Curvature", friction="Friction *", accel="Acceleration asked for", line_error="Distance from the line", rotation="Rotation outside the corner's", sideslip="Sideslip", slide_front="Front tires slide *",
             slide_rear="Rear tires slide *", residual_size="Size of the residual", residual_counters="Residual steers against the rotation", mpc_counters="MPC steers against the rotation", residual_against_mpc="Residual works against the MPC", servo_limited="Servo at full speed",
             mpc_step_limited="MPC step at its limit", planned_slack="MPC plans too much slip", planned_line_error="MPC predicts distance from the line", planned_rear_slip="MPC predicts rear slip", prediction_error="MPC's prediction error", disagreement="Policies disagree",
             signs_differ="Policies differ in direction", outside_training="Inputs outside training")


def fig_contrasts(t: pd.DataFrame, path):
    """Harmful against helpful pushes, one row per feature."""
    t = t.assign(far=(t.dev_pivotal + t.val_pivotal) / 2).sort_values("far", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 8.2), layout="constrained")
    ax.axvline(0.5, color=MUTED, lw=1)
    for i, r in t.iterrows():
        for where, dy, color in (("dev", -0.17, GRAY), ("val", 0.17, BLUE)):
            ax.plot([r[f"{where}_lo"], r[f"{where}_hi"]], [i + dy] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(r[f"{where}_pivotal"], i + dy, "o", color=color, ms=7, mec="white", mew=1)
            ax.plot(r[f"{where}_danger"], i + dy, "|", color=ORANGE, ms=8, mew=2)
    ax.set_yticks(range(len(t)), [NAMES[f] for f in t.feature])
    for lab, c in zip(ax.get_yticklabels(), t.confirmed):
        lab.set(color=INK if c else MUTED, fontweight="bold" if c else "normal")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("0: always larger in helpful pushes            0.5: no difference            1: always larger in harmful pushes", fontsize=9.5, color=MUTED)
    clean(ax)
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=GRAY, lw=2, ms=7, mec="white"), plt.Line2D([], [], marker="o", color=BLUE, lw=2, ms=7, mec="white"), plt.Line2D([], [], marker="|", color=ORANGE, lw=0, ms=8, mew=2)],
               labels=["Development", "Validation", "The same for all failed against all safe pushes"], loc="outside upper left", ncols=3, frameon=False, fontsize=9.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_levels(b: pd.DataFrame, s: pd.DataFrame, path):
    """Failure rate of the pushes on the validation tracks: the seeds as they are, and what each kind of choice would make of the best one."""
    val = b[(b.set == "val") & (b.what == "all pushes") & (b.instant == "after")]
    best, sel = val[val.who == f"seed {BEST}"].set_index("option"), s[(s.set == "val") & (s.who == f"seed {BEST}")].set_index("how")
    now = {f"Seed {q} as it is": val[val.who == f"seed {q}"].failure_rate.iloc[0] for q in SEEDS}
    rows = [*((k, v, GRAY if k != f"Seed {BEST} as it is" else INK) for k, v in now.items()), ("Always off after a push", sel.new_failure_rate["always off"], BLUE), ("Always half after a push", sel.new_failure_rate["always half"], BLUE),
            ("Selector: going on, off or half (projected)", sel.new_failure_rate["selector"], BLUE), ("Hindsight: nudge left or right", best.new_failure_rate["nudge left or right, hindsight"], ORANGE), ("Hindsight: going on, off or half", best.new_failure_rate["off or half, hindsight"], ORANGE),
            ("Hindsight: off, half or another seed", best.new_failure_rate["off, half or another seed, hindsight"], ORANGE)]
    fig, ax = plt.subplots(figsize=(9.5, 4.2), layout="constrained")
    for i, (n, v, c) in enumerate(rows):
        ax.barh(i, v, height=0.62, color=c)
        ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(now[f"Seed {BEST} as it is"], color=INK, lw=1, ls=":", zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Failed pushes, validation tracks", fontsize=9.5, color=MUTED)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
    clean(ax)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, INK, BLUE, ORANGE)], labels=["As it is", "Best fixed seed", "Seed 2 with a rule that knows no future", "Seed 2 with hindsight: not achievable"], loc="outside upper left", ncols=4, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_example(index: pd.DataFrame, runs: pd.DataFrame, log: pd.DataFrame, path):
    """One harmful and one helpful push, both drawn at random: the steering corrections as they were, and the course with the residual and without it."""
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True, sharey="row", layout="constrained")
    for col, name in enumerate(("push-harmful", "push-helpful")):
        i = index[index.file.str.startswith(f"{name}.")].iloc[0]
        x, r = log[log.id == i.id], runs[(runs.id == i.id) & runs.instant.fillna("onset").eq("onset")].set_index("variant")
        k0 = int(r["at"]["off"])
        a, b = (x[x.variant == v].assign(at=lambda d: (d.k - k0) * 0.05) for v in ("original", "off"))
        a, b = a[a["at"] <= 1.6], b[b["at"] <= 1.6]
        axes[0, col].plot(a["at"], a.delta_mpc - a.steer_line, color=GRAY, lw=2, label="MPC")
        axes[0, col].plot(a["at"], a.delta_res, color=BLUE, lw=2, label="Residual")
        for ax, y in ((axes[1, col], "excess"), (axes[2, col], "e_y")):
            ax.plot(a["at"], a[y], color=BLUE, lw=2, label="With the residual, as it was")
            ax.plot(b["at"], b[y], color=ORANGE, lw=2, label="Residual off from the push on")
        for v, color in (("original", BLUE), ("off", ORANGE)):
            if not r.safe[v] and r.t_violation[v] <= 1.6:
                for ax in axes[1:, col]:
                    ax.axvline(r.t_violation[v], color=color, lw=1.2, ls="--")
        for ax in axes[:, col]:
            ax.axvspan(0, 0.1, color=GRID, lw=0)
            ax.axhline(0, color=MUTED, lw=0.6)
            clean(ax, "y")
        for y in (-0.5, 0.5):
            axes[2, col].axhline(y, color=MUTED, lw=1, ls=":")
        axes[0, col].set_title(f"{name[5:].capitalize()}: {i.track}, friction {i.friction:g}, {i.what.split(', ')[0]}, {i.what.split(', ')[1]}", fontsize=10.5, color=INK, loc="left")
        axes[2, col].set_xlabel("Seconds after the push begins", fontsize=9.5, color=MUTED)
    for ax, y in zip(axes[:, 0], ("Correction of the\nsteering angle (rad)", "Rotation that is not\nthe corner's (rad/s)", "Distance from\nthe line (m)")):
        ax.set_ylabel(y, fontsize=9.5, color=MUTED)
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[1, 1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=pathlib.Path, default=HERE / "tables")
    ap.add_argument("--out", type=pathlib.Path, default=FIG)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_pairs(read(a.tables, "pairs"), a.out / "pairs.png")
    b = read(a.tables, "branches")
    fig_branches(b, a.out / "branches.png")
    fig_contrasts(read(a.tables, "contrasts"), a.out / "contrasts.png")
    fig_levels(b, read(a.tables, "selector"), a.out / "levels.png")
    if (HERE / "console/index.csv").exists():
        fig_example(read(HERE / "console", "index"), pd.read_csv(HERE / "val_runs.csv.gz"), pd.read_csv(HERE / "val_series.csv.gz", low_memory=False), a.out / "example.png")


if __name__ == "__main__":
    main()
