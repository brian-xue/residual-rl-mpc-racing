"""Two figures of docs/phase2_step1.md that need full traces. Re-drives five saved laps and stops if any of them differs from the saved row.

    PYTHONPATH=. uv run python results/phase2/step1_traces.py [--out docs/assets/phase2]
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from step1_analysis import BLUE, INK, MUTED, _style

from pilot import bench, telemetry
from pilot.checkpoints import find
from pilot.control import make_controller
from pilot.runner import run

LIGHT, DARK = "#8bb8ee", "#0d366b"  # plans: one hue, darker = more aggressive
LAPS = bench.load(pathlib.Path(__file__).parent / "step1_dev")["laps"]


def lap(track, plan, controller, mu, start):
    base = bench.bench_track(track)
    name, _, seed = controller.partition(":")
    tk = bench.with_plan(base, bench.plans()[plan])
    r = run(tk, make_controller(name, base.cfg, find(int(seed)) if seed else None), bench.spec()["a_lat"], mu, float(bench.scenarios_of(track)["starts"].s.iloc[start]))
    old = LAPS[(LAPS.track == track) & (LAPS.plan == plan) & (LAPS.controller == controller) & (LAPS.mu_scale == mu) & (LAPS.scenario == start)].iloc[0]
    if (r.metrics["outcome"], r.metrics["max_ey"]) != (old.outcome, old.max_ey):
        raise SystemExit(f"{track} {plan} {controller}: differs from the saved lap")
    return telemetry.from_result(r, tk).data, old


def corners(ax, track, s0, s1, names=True):
    g = bench.scenarios_of(track)["gates"]
    s, n = g.s.to_numpy(), g.sector.to_numpy()
    for a, b, k in zip(s[:-1], s[1:], n[:-1]):
        if k[0] == "C" and b > s0 and a < s1:
            ax.axvspan(max(a, s0), min(b, s1), color="#f3f3f0", zorder=0, lw=0)
            if names:
                ax.text((max(a, s0) + min(b, s1)) / 2, 1.0, k, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=MUTED)


def straight(path, track="Spielberg", s0=0.0, s1=120.0):
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for plan, col, name in (("v8.4_a4_b4", LIGHT, "Phase I"), ("v10_a4_b4", BLUE, "10 m/s"), ("v14_a4.94_b4.94", DARK, "14 m/s, 4.94 m/s²")):
        d, _ = lap(track, plan, "slip-rl:2", 0.8, 0)
        d = d[(d.s >= s0) & (d.s <= s1) & (d.progress < s1 + 5)]
        ax.plot(d.s, d.v, color=col, lw=2, zorder=3, label=f"{name}: driven")
        ax.plot(d.s, d.v_plan, color=INK, lw=1, ls=(0, (4, 3)), zorder=4, label="plan" if plan.startswith("v14") else None)
    corners(ax, track, s0, s1)
    ax.set(xlim=(s0, s1), ylim=(0, None))
    ax.set_xlabel("distance along the line [m]", fontsize=9, color=MUTED), ax.set_ylabel("speed [m/s]", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower center", ncol=4)
    ax.set_title(f"{track}: residual seed 2 at friction 0.8", fontsize=11, color=INK, loc="left", pad=16)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def braking(path, track="Catalunya", s0=225.0, s1=275.0):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True)
    for plan, col, name in (("v10_a4_b4", LIGHT, "braking up to 4 m/s²"), ("v10_a4_b4.94", DARK, "braking up to 4.94 m/s²")):
        d, row = lap(track, plan, "slip-rl:0", 0.6, 0)
        d = d[(d.s >= s0) & (d.s <= s1) & (d.progress < s1 + 5)]
        for ax, y in zip(axes, (d.v, 100 * d.tire_use_rear, 100 * d.e_y)):
            ax.plot(d.s, y, color=col, lw=2, zorder=3, label=name)
            if not row.safe:
                ax.plot(d.s.iloc[-1], y.iloc[-1], "X", ms=10, color=col, mec="white", zorder=5, label="hits the wall" if ax is axes[0] else None)
    for i, (ax, t) in enumerate(zip(axes, ("speed [m/s]", "rear tire use [% of grip]", "distance from the line [cm]"))):
        corners(ax, track, s0, s1, names=i == 0)
        ax.set_title(t, fontsize=9.5, color=INK, loc="left", pad=14 if i == 0 else 5)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right", ncol=3)
    axes[1].set_ylim(0, 108)
    axes[2].set_xlabel("distance along the line [m]", fontsize=9, color=MUTED), axes[2].set_xlim(s0, s1)
    fig.suptitle(f"{track}, friction 0.6, residual seed 0, 10 m/s: the same start with two braking limits", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("docs/assets/phase2"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    straight(a.out / "step1_straight.png")
    braking(a.out / "step1_braking.png")
