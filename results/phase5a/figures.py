"""Figures of docs/phase5a.md, from the tables of analysis.py. Colours and style are those of the performance baseline.

    PYTHONPATH=. uv run python results/phase5a/figures.py
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parents[1] / "docs/assets/phase5a"
BLUE, ORANGE, GREEN, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#6a4ce2"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e1"
INTERVAL = [  # name, colour, lines of tables/breakdown.csv
    ("Linearise, discretise, delay", BLUE, ["Linearise and discretise 20 stages", "Delay compensation"]),
    ("Build the QP, rest of the MPC", ORANGE, ["Build the QP", "Rest of the MPC", "Rest of the control step"]),
    ("OSQP", GREEN, ["OSQP: solve", "OSQP: update"]),
    ("Residual: observation, network", YELLOW, ["Residual: observation", "Residual: network", "Residual: clip, scale, add"]),
    ("Plant (Rust), simulation loop", VIOLET, ["Plant, in Rust", "Simulation loop, log"]),
]
START = [  # name, colour, steps of tables/cold_again.csv
    ("Python, libraries", BLUE, ["interpreter", "import numpy", "import scipy", "import pilot", "config"]),
    ("Track, simulation", ORANGE, ["track", "simulation"]),
    ("PyTorch, SB3, controller with its policy", GREEN, ["import torch", "import SB3", "controller"]),
    ("Wall distances", YELLOW, ["wall distances"]),
    ("First control interval", VIOLET, ["first interval"]),
]


def bars(ax, rows, parts, values):
    """Horizontal bars of several parts with a gap between them. A number stands in a part only if there is room for it, and the sum behind the bar."""
    top = max(map(sum, values))
    for y in range(len(rows)):
        x = 0.0
        for (part, color, _), v in zip(parts, values[y]):
            ax.barh(y, v, left=x, height=0.5, color=color, edgecolor="white", lw=1.6, label=part if y == 0 else None)
            if v > 0.035 * top:
                ax.text(x + v / 2, y, f"{v:,.0f}", ha="center", va="center", fontsize=8.5, color="#0b0b0b" if color == YELLOW else "white")
            x += v
        ax.text(x + 0.004 * top, y, f"{x:,.0f}", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.07)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", labelsize=9.5, labelcolor=INK)


def figure(rows, parts, values, label, path):
    fig, ax = plt.subplots(figsize=(10, 1.4 + 0.5 * len(rows)), layout="constrained")
    bars(ax, rows, parts, values)
    ax.set_xlabel(label, fontsize=9.5, color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=5, frameon=False, fontsize=9, handlelength=1.1, columnspacing=1.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", type=pathlib.Path, default=HERE / "tables")
    ap.add_argument("--out", type=pathlib.Path, default=FIG)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    b = pd.read_csv(a.tables / "breakdown.csv").set_index(["variant", "part"]).mean_us
    who = {"before": "Before", "fast": "FastSlipMPC", "all": "FastSlipMPC and NumPy policy"}
    figure(list(who.values()), INTERVAL, [[sum(b[v, n] for n in names) for *_, names in INTERVAL] for v in who], "Computing time per control interval of 50 ms, mean over 12 laps with marks (µs)", a.out / "interval.png")
    f = a.tables / "cold_again.csv"  # with compiled files (README.md)
    c = pd.read_csv(f if f.exists() else a.tables / "cold.csv").set_index(["part", "variant", "step"]).ms
    who = {("cold", "before"): "Before", ("cold", "default"): "FastSlipMPC, wall distances early", ("cold", "all"): "... and NumPy policy", ("light", "all"): "... in the light installation"}
    figure(list(who.values()), START, [[sum(c.get((*v, n), 0.0) for n in names) for *_, names in START] for v in who], "From the start of the program to the end of the first control interval, medians (ms)", a.out / "start.png")
    print("wrote", *(p.name for p in sorted(a.out.glob("*.png"))))


if __name__ == "__main__":
    main()
