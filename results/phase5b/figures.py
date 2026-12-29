"""Figures of docs/phase5b.md, from the tables of analysis.py and the raw times. Colours, style and bars are those of Phase V-A.

    PYTHONPATH=. uv run python results/phase5b/figures.py
"""

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis  # noqa: E402
import backends as V  # noqa: E402

F5 = V.load("phase5a_figures", "results/phase5a/figures.py")
plt, FuncFormatter = F5.plt, F5.FuncFormatter
FIG = V.ROOT / "docs/assets/phase5b"
PARTS = [(n if n != "OSQP" else "Solver", c, ["Attempt without limits", *p] if n == "OSQP" else p) for n, c, p in F5.INTERVAL]
COLORS = dict(zip(V.BACKENDS, (F5.BLUE, F5.ORANGE, F5.GREEN, F5.YELLOW)))


def tail(D, path):
    """How many control steps take longer than a given time, on the twelve laps and in the hard cases. Every step counts once, with its median over the processes."""
    s = D["steps"]
    s = s[(s.part == "laps") & (s.residual == "numpy") & (s.step > 0)]
    h = D["hard_steps"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", sharey=True)
    for ax, (d, run, title) in zip(axes, ((s, "scenario", "Twelve laps with the residual"), (h[h.step > 0], "case", "One in 20 recorded hard cases"))):
        for b, c in COLORS.items():
            x = np.sort(d[d.backend == b].groupby([run, "step"]).act.median().to_numpy()) / 1e3
            ax.step(x, 100 * (1 - np.arange(len(x)) / len(x)), color=c, lw=2, where="post", label=analysis.NAMES[b], ls="--" if b == "D" else "-")
        ax.set(xscale="log", yscale="log", xlim=(0.15, 40), ylim=(0.01, 130))
        ax.set_title(title, fontsize=10, color=F5.INK, loc="left")
        ax.set_xlabel("Control step (ms)", fontsize=9.5, color=F5.MUTED)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.grid(color=F5.GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(F5.GRID)
        ax.tick_params(colors=F5.MUTED, labelsize=9, length=0, which="both")
    axes[0].set_ylabel("Share of steps that take longer", fontsize=9.5, color=F5.MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=4, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=pathlib.Path, default=HERE / "raw")
    ap.add_argument("--out", type=pathlib.Path, default=FIG)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    D = analysis.read(a.raw)
    b = analysis.breakdown(D)
    b = b[b.residual == "numpy"].set_index(["backend", "part"]).mean_us
    F5.figure([analysis.NAMES[k] for k in V.BACKENDS], PARTS, [[sum(b[k, n] for n in names) for *_, names in PARTS] for k in V.BACKENDS], "Computing time per control interval of 50 ms, mean over 12 laps with marks, policy in NumPy (µs)", a.out / "interval.png")
    tail(D, a.out / "tail.png")
    print("wrote", *(p.name for p in sorted(a.out.glob("*.png"))))


if __name__ == "__main__":
    main()
