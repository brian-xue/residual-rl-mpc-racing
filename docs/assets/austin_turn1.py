"""Draws docs/assets/austin_turn1.png: SlipMPC alone and with the steering residual through the corner where SlipMPC crashes.

Two laps of the seen-track grid of docs/generalization_plan.md (Austin, a_lat 8, mu/mu0 0.6, start 0), re-driven with
traces and checked against laps_seen.csv. Needs the arm R seed 2 checkpoint, which is not in git (docs/reproducing.md).
Run from the repository root:  uv run python docs/assets/austin_turn1.py
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "results/analysis/generalization")]
from common import CAP, drive, job, starts, track  # noqa: E402
from pilot.drawing import draw_track  # noqa: E402

ARMS = {"SE": ("SlipMPC", "#d1495b"), "R/s2": ("SlipMPC + steering residual (seed 2)", "#00798c")}
S0, S1 = 30.0, 75.0  # [m] stretch shown

tk = track("Austin")[1]
saved = pd.read_csv(ROOT / "results/analysis/generalization/laps_seen.csv")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
draw_track(ax[0], tk)
for arm, (name, col) in ARMS.items():
    row, tr = drive(job(arm, "Austin", 8, 0.6, starts("Austin")[0]), trace=True)
    old = saved[(saved.arm == arm) & (saved.track == "Austin") & (saved.a_lat == 8) & (saved.mu_scale == 0.6)
                & np.isclose(saved.start_s, row["start_s"])].iloc[0]
    assert row["outcome"] == old.outcome and np.isclose(row["max_ey"], old.max_ey, atol=1e-6), (row, old)
    print(arm, row["outcome"], row["fail_s"], round(row["max_ey"], 3))
    d = tr[(tr.s >= S0) & (tr.s <= S1) & (tr.progress < 2 * S1)]  # first pass only
    ax[0].plot(d.x, d.y, color=col, lw=2, zorder=6, label=name)
    ax[1].plot(d.s, 100 * d.e_y, color=col, lw=2)
    ax[2].plot(d.s, np.rad2deg(d.delta_cmd), color=col, lw=2)
    if row["outcome"] == "wall_collision":
        ax[0].plot(d.x.iloc[-1], d.y.iloc[-1], "X", color=col, ms=12, mec="k", zorder=8)
        ax[1].plot(d.s.iloc[-1], 100 * d.e_y.iloc[-1], "X", color=col, ms=10, mec="k", zorder=8)
        ax[2].plot(d.s.iloc[-1], np.rad2deg(d.delta_cmd.iloc[-1]), "X", color=col, ms=10, mec="k", zorder=8)
xy = np.array([tk.ref.pose_at(s)[:2] for s in np.arange(S0, S1, 1.0)])
lo, hi = xy.min(0) - 2, xy.max(0) + 2
ax[0].set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal", xticks=[], yticks=[], title="Path (X = wall contact)")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="distance along the line [m]", ylabel="cm", title="Distance from the racing line")
ax[2].set(xlabel="distance along the line [m]", ylabel="deg", title="Steering command")
for a in ax[1:]:
    a.grid(alpha=0.3)
    a.spines[["top", "right"]].set_visible(False)
h, lab = ax[0].get_legend_handles_labels()
k = [i for i, n in enumerate(lab) if n.startswith("SlipMPC")]
fig.legend([h[i] for i in k], [lab[i] for i in k], loc="lower center", ncol=2, frameon=False)
fig.suptitle(f"Austin, turn 1, friction 0.6 of nominal: same speed plan ({CAP:.2f} m/s² lateral cap, 8.4 m/s top speed)", fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(pathlib.Path(__file__).with_suffix(".png"), dpi=110)
