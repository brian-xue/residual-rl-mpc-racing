"""Figures of docs/performance_baseline.md, from raw/ and the tables of analysis.py.

    PYTHONPATH=. uv run python results/performance/figures.py
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator

import analysis

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parents[1] / "docs/assets/performance"
BLUE, ORANGE, GREEN, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#6a4ce2"  # the first three as in the figures of the other phases
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e1"
NAMES = {"slip": "SlipMPC", "slip_rl": "SlipMPC + residual", "fast": "FastSlipMPC", "fast_rl": "FastSlipMPC + residual"}
PARTS = [  # name, colour, lines of tables/breakdown.csv, groups of tables/tail.csv
    ("Linearise and discretise", BLUE, ["Linearise and discretise 20 stages", "Delay compensation"], ["Linearise, discretise", "Delay compensation"]),
    ("Build the QP, rest of the MPC", ORANGE, ["QP: bounds, cost, constraint matrix", "Reference preview, warm start, state", "Read the solution", "Command"], ["QP matrix and vectors", "Preview, warm start, rest of the MPC"]),
    ("OSQP", GREEN, ["OSQP update", "OSQP solve"], ["OSQP update", "OSQP solve"]),
    ("Residual: observation, network", YELLOW, ["Residual"], ["Residual"]),
    ("Plant (Rust), simulation loop", VIOLET, ["Plant, 5 physics steps", "Simulation loop, log"], []),
]
thousands = FuncFormatter(lambda x, _: f"{x:,.0f}")


def clean(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def stacked(ax, rows, values, wide, totals=None):
    """Horizontal bars of several parts with a gap between them. A number stands in a part only if there is room for it. totals: what to write behind the bars, if not the sum."""
    for y, name in enumerate(rows):
        x = 0.0
        for (part, color, *_), v in zip(PARTS, values[y]):
            if v <= 0:
                continue
            ax.barh(y, v, left=x, height=0.5, color=color, edgecolor="white", lw=1.6, label=part if y == 0 or part not in ax.get_legend_handles_labels()[1] else None)
            if v > wide:
                ax.text(x + v / 2, y, f"{v:,.0f}", ha="center", va="center", fontsize=8.5, color="#0b0b0b" if color == YELLOW else "white")
            x += v
        ax.text(x + wide * 0.15, y, f"{totals[y] if totals else x:,.0f}", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(thousands)
    clean(ax)
    ax.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
    ax.spines["left"].set_visible(False)


def legend(fig, ax):
    h, n = ax.get_legend_handles_labels()
    keep = dict(zip(n, h))
    fig.legend([keep[p[0]] for p in PARTS if p[0] in keep], [p[0] for p in PARTS if p[0] in keep], loc="outside upper left", ncols=5, frameon=False, fontsize=9, handlelength=1.1, columnspacing=1.4)


def fig_interval(b, path):
    """Mean time of a control interval by part, four controllers."""
    fig, ax = plt.subplots(figsize=(10, 3.3), layout="constrained")
    b = b.set_index(["controller", "name"])["mean"]
    values = [[sum(b[c, n] for n in lines) for _, _, lines, _ in PARTS] for c in NAMES]
    stacked(ax, list(NAMES.values()), values, 45)
    ax.set_xlabel("Computing time per control interval of 50 ms, mean over 12 laps (µs)", fontsize=9.5, color=MUTED)
    ax.set_xlim(0, max(map(sum, values)) * 1.07)
    legend(fig, ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_latency(D, path):
    """How many of the steps take longer than a given time."""
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    s = D["steps"]
    s = s[(s.part == "laps") & (s.tier == "off") & (s.step > 0)]
    for c, color, style in (("slip", BLUE, "-"), ("slip_rl", BLUE, (0, (4, 2))), ("fast", ORANGE, "-"), ("fast_rl", ORANGE, (0, (4, 2)))):
        x = np.sort(s[s.controller == c].act.to_numpy()) / 1e3
        ax.plot(x, 100 * (1 - np.arange(len(x)) / len(x)), color=color, lw=2, ls=style, label=NAMES[c])
    ax.axvline(50, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(48.5, 60, "control period, 50 ms", rotation=90, ha="right", va="top", fontsize=9, color=MUTED)
    ax.set(xscale="log", yscale="log", xlim=(0.4, 85), ylim=(0.001, 130))
    ax.plot([s.act.max() / 1e3], [100 / (s.controller == "slip_rl").sum()], "o", ms=5, color=BLUE, clip_on=False)
    ax.text(s.act.max() / 1e3, 0.0023, f"{s.act.max() / 1e3:.0f} ms, once:\nfrom the\ncomputer", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_yticks([100, 50, 10, 1, 0.1, 0.01, 0.001], ["100%", "50%", "10%", "1%", "0.1%", "0.01%", "0.001%"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    clean(ax, "both")
    ax.set_xlabel("Time of a control step, no marks (ms, logarithmic)", fontsize=9.5, color=MUTED)
    ax.set_ylabel("Steps that take longer", fontsize=9.5, color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=4, frameon=False, fontsize=9.5, handlelength=3.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_tail(iterations, tails, path):
    """Left: how many iterations a step needs, with and without a limit that matters. Right: the typical step and the slowest 1%."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=[1, 1.25], layout="constrained")
    g = iterations[iterations.controller == "fast_rl"]
    for k, (share, color, name) in enumerate(((g.share * g.no_limit_matters, "#b9b9b3", "no limit matters"), (g.share * (1 - g.no_limit_matters), "#3b3b38", "a limit matters"))):
        y = 100 * share / share.sum()
        x = np.arange(len(g)) + (k - 0.5) * 0.4
        left.bar(x, y, width=0.37, color=color, label=f"{name}: {100 * share.sum():.1f}% of the steps")
        for a, v in zip(x, y):
            if v > 0.05:
                left.text(a, v + 0.8, f"{v:.0f}" if v >= 1 else f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
    left.set_xticks(range(len(g)), [str(n).replace(" to ", "–").replace("more than ", ">") for n in g.iterations])
    left.set_ylim(0, 62)
    left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    clean(left, "y")
    left.set_xlabel("Iterations of OSQP", fontsize=9.5, color=MUTED)
    left.set_ylabel("Share of these steps", fontsize=9.5, color=MUTED)
    left.set_title("OSQP needs many iterations when a limit matters", fontsize=10, color=INK, loc="left")
    left.legend(frameon=False, fontsize=9, loc="upper right", handlelength=1.1)
    t = tails[tails.of == "own"].set_index(["controller", "group"])
    rows, values, totals = [], [], []
    for c in ("slip_rl", "fast_rl"):
        for col, name in (("typical", "typical step"), ("slowest", "slowest 1%")):
            rows.append(f"{NAMES[c].replace(' + residual', '')}\n{name}")
            values.append([sum(t.loc[(c, k), col] for k in groups) for *_, groups in PARTS])
            totals.append(t.loc[(c, "Control step"), col])
    stacked(right, rows, values, 170, totals)
    right.set_xlim(0, max(map(sum, values)) * 1.12)
    right.set_xlabel("Mean time of these control steps (µs)", fontsize=9.5, color=MUTED)
    right.set_title("What the slowest steps are made of, both with the residual", fontsize=10, color=INK, loc="left")
    legend(fig, right)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=pathlib.Path, default=HERE / "raw")
    ap.add_argument("--tables", type=pathlib.Path, default=HERE / "tables")
    ap.add_argument("--out", type=pathlib.Path, default=FIG)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    D = analysis.read(a.raw)
    table = lambda n: pd.read_csv(a.tables / f"{n}.csv")  # noqa: E731
    fig_interval(table("breakdown"), a.out / "interval.png")
    fig_latency(D, a.out / "latency.png")
    fig_tail(table("iterations"), table("tail"), a.out / "tail.png")
    print("wrote", *(p.name for p in sorted(a.out.glob("*.png"))))


if __name__ == "__main__":
    main()
