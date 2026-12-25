"""The three line families of step 2B-1 in numbers, before anything drives them (docs/phase2_step2b1.md). Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2b1_geometry.py

Writes geometry.csv (one row per track and line), geometry_corners.csv (per corner and plan) and geometry_summary.csv to step2b1_tables/.
"""

import pathlib
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot import families as f

HERE = pathlib.Path(__file__).parent
OUT, FIG = HERE / "step2b1_tables", HERE.parents[1] / "docs/assets/phase2"
COLOR = {"L0": "#8a8a84", "L1": "#4a3aa7", "L2": "#0f7f78"}  # grey: the Phase I line, violet: step 2B-0, teal: new
KEYS = ["track", "corner", "plan"]


def one(name: str):
    tk = {x: f.track_on(x, name) for x in f.LINES}
    return pd.DataFrame([dict(track=name, set=f.set_of(name), line=x, **f.geometry(tk[x], tk["L0"])) for x in f.LINES]), pd.concat([f.corner_plan(tk[x], name).assign(track=name, set=f.set_of(name), line=x) for x in f.LINES])


def changes(c: pd.DataFrame) -> pd.DataFrame:
    """Every corner on L1 and L2 against the Phase I line."""
    m = c[c.line != "L0"].merge(c[c.line == "L0"].drop(columns=["line", "set"]), on=KEYS, suffixes=("", "_0"), validate="many_to_one")
    return m.assign(d_entry=m.v_entry - m.v_entry_0, d_min=m.v_min - m.v_min_0, d_brake=m.brake_m - m.brake_m_0, d_kappa=100 * (m.kappa_max / m.kappa_max_0 - 1))


def summary(m: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (line, plan), g in m.groupby(["line", "plan"]):
        big = lambda k: float(g[k].iloc[g[k].abs().argmax()])  # noqa: E731, B023
        out.append(dict(line=line, plan=plan, corners=len(g), **{f"{k}_{n}": v for k in ("d_entry", "d_min", "d_brake", "d_kappa") for n, v in (("mean", g[k].mean()), ("largest", big(k)))},
                        braking_starts_or_ends=int((g.brake_m.isna() != g.brake_m_0.isna()).sum())))
    return pd.DataFrame(out).sort_values(["line", "plan"], key=lambda x: x.map(lambda v: float(v[1:].split("_")[0])) if x.name == "plan" else x)


def figure(track: str, s_at: float, path, half=9.0):
    """One stretch of the Phase I line with the walls and the three lines, and the room to the closer wall along the lap."""
    tk = {x: f.track_on(x, track) for x in f.LINES}
    ref, geo = tk["L0"].ref, tk["L0"].geo
    x0, y0, _ = ref.pose_at(s_at)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), width_ratios=(1, 1.45), layout="constrained")
    w = geo.wall_xy_kept
    w = w[(np.abs(w[:, 0] - x0) < half) & (np.abs(w[:, 1] - y0) < half)]
    a.scatter(w[:, 0], w[:, 1], s=5, marker="s", color="#3d3d3a", linewidths=0)
    for x, t in tk.items():
        a.plot(np.r_[t.ref.x, t.ref.x[0]], np.r_[t.ref.y, t.ref.y[0]], color=COLOR[x], lw=2 if x != "L0" else 4.5, label=x)
        near = np.minimum(*f.room.room(t))
        b.plot([ref.project(p, q)[0] for p, q in zip(t.ref.x[::3], t.ref.y[::3])], 100 * near[::3], ".", ms=2.4, color=COLOR[x])
    a.set(xlim=(x0 - half, x0 + half), ylim=(y0 - half, y0 + half), aspect="equal", xticks=[], yticks=[])
    a.set_title(f"{track}, around {s_at:.0f} m", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=9, loc="best")
    b.axhline(35, color="#b9b9b2", lw=1)
    b.set(xlim=(0, ref.length), ylim=(0, 155), xlabel="Distance along the Phase I line (m)", ylabel="Room to the closer wall (cm)")
    b.set_title("The lap: 150 cm stands for no wall within reach", loc="left", fontsize=10)
    b.grid(axis="y", color="#e6e6e1", lw=0.8)
    a.set_axis_off()
    b.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    names = [t for ts in f.spec()["tracks"].values() for t in ts]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, names))
    g, c = (pd.concat([r[i] for r in res], ignore_index=True) for i in (0, 1))
    m = changes(c)
    s = summary(m)
    OUT.mkdir(exist_ok=True)
    for k, d in dict(geometry=g, geometry_corners=m, geometry_summary=s).items():
        d.to_csv(OUT / f"{k}.csv", index=False, float_format="%.5g")
    print(g.round(3).to_string(index=False), "\n\n", s.round(2).to_string(index=False))
    figure("Austin", 57.6, FIG / "step2b1_lines.png")


if __name__ == "__main__":
    main()
