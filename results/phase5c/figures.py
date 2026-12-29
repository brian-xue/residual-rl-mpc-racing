"""Figures of docs/phase5c.md, from the tables of analysis.py and the raw data. Colours, style and bars are those of Phases V-A and V-B.

    PYTHONPATH=. uv run python results/phase5c/figures.py
"""

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis  # noqa: E402
import backends as V  # noqa: E402

F5 = V.load("phase5a_figures", "results/phase5a/figures.py")
plt, FuncFormatter = F5.plt, F5.FuncFormatter
FIG = V.ROOT / "docs/assets/phase5c"
SPLIT = {"OSQP": ("Solver", ["Attempt without limits"]), "Linearise, discretise, delay": ("Dynamics (F: and the attempt)", [analysis.FUSED])}
PARTS = [(SPLIT[n][0], c, [*SPLIT[n][1], *p]) if n in SPLIT else (n, c, p) for n, c, p in F5.INTERVAL]
COLORS = dict(zip("CSF", (F5.BLUE, F5.ORANGE, F5.GREEN)))
WAYS = [("today", "today", F5.BLUE, "-"), ("T_4", "Taylor, degree 4 (RK4)", F5.VIOLET, "-"), ("T_12", "Taylor, degree 12", F5.GREEN, "-"), ("E inverse", "with the inverse of S", F5.YELLOW, "-"), ("S", "S: closed form", F5.ORANGE, "-")]


def clean(ax, title):
    ax.set_title(title, fontsize=10, color=F5.INK, loc="left")
    ax.grid(color=F5.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(F5.GRID)
    ax.tick_params(colors=F5.MUTED, labelsize=9, length=0, which="both")


def errors(D, path):
    """The largest error of the matrices of a stage in every range of speed."""
    d = D["accuracy_points"]
    d = d[d["T"] == 0.05]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained", sharey=True)
    for ax, (where, title, edges) in zip(axes, (("recorded", "2,000 points from driving", np.geomspace(2.4, 13.6, 11)), ("wide", "2,000 random points", np.geomspace(0.05, 20, 15)))):
        x = d[d["where"] == where]
        for w, name, color, ls in WAYS:
            y = x[x.way == w]
            worst = y.groupby(np.digitize(y.v, edges)).entry.max().reindex(range(1, len(edges)))
            ax.plot(np.sqrt(edges[:-1] * edges[1:]), worst.clip(lower=1e-17), color=color, lw=2, ls=ls, label=name, marker="o", ms=4)
        ax.set(xscale="log", yscale="log", ylim=(1e-17, 1e6))
        ax.set_xticks([3, 5, 8, 12] if where == "recorded" else [0.1, 0.5, 2, 5, 20])
        ax.set_xticks([], minor=True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Speed (m/s)", fontsize=9.5, color=F5.MUTED)
        clean(ax, title)
    axes[1].axvline(0.5, color=F5.MUTED, lw=1, ls=":")
    axes[1].text(0.52, 2e-17, "clamp", fontsize=8.5, color=F5.MUTED, va="bottom")
    axes[0].set_ylabel("Largest error of an entry of Φ, Γ, w", fontsize=9.5, color=F5.MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=5, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tail(D, path):
    """How many control steps take longer than a given time. Every step counts once, with its median over the processes."""
    s, h = D["steps"], D["hard_steps"]
    s = s[(s.part == "laps") & (s.residual == "numpy") & (s.step > 0)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", sharey=True)
    for ax, (d, run, title) in zip(axes, ((s, "scenario", "Twelve laps with the residual"), (h[h.step > 0], "case", "One in 20 recorded hard cases"))):
        for b, c in COLORS.items():
            x = np.sort(d[d.backend == b].groupby([run, "step"]).act.median().to_numpy()) / 1e3
            ax.step(x, 100 * (1 - np.arange(len(x)) / len(x)), color=c, lw=2, where="post", label=analysis.NAMES[b])
        ax.set(xscale="log", yscale="log", xlim=(0.02, 40), ylim=(0.01, 130))
        ax.set_xlabel("Control step (ms)", fontsize=9.5, color=F5.MUTED)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        clean(ax, title)
    axes[0].set_ylabel("Share of steps that take longer", fontsize=9.5, color=F5.MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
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
    F5.figure([f"{analysis.NAMES[k]}\ndynamics: {sum(b[k, n] for n in PARTS[0][2]):.0f} µs" for k in V.BACKENDS], PARTS, [[sum(b[k, n] for n in names) for *_, names in PARTS] for k in V.BACKENDS], "Computing time per control interval of 50 ms, mean over 12 laps with marks, policy in NumPy (µs)", a.out / "interval.png")
    errors(D, a.out / "errors.png")
    tail(D, a.out / "tail.png")
    print("wrote", *(p.name for p in sorted(a.out.glob("*.png"))))


if __name__ == "__main__":
    main()
