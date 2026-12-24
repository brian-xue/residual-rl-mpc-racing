"""Pushes towards a near wall and away from it: an extra look at the runs of step 1.5 (docs/phase2_step15.md). Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step15_room.py

Exploratory: thought of after the results of step 1.5 were known. ``room``: how far the car, standing on the line at the place of the push and
aligned with it, could be moved to the side of the push before it touches a wall. A yaw push counts as a push to the side it turns the car to.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
from step15_analysis import CTL, main_set  # noqa: E402

from pilot import bench, disturb  # noqa: E402

NEAR, FAR = 0.35, 1.0  # [m]


def rooms(tracks) -> dict:
    """(track, corner, place, side) -> room [m], at most 3 m."""
    out = {}
    for t in tracks:
        tk, pl = bench.bench_track(t), disturb.places(t)
        for p in pl[pl.plan == ""].itertuples():
            i = int(tk.ref.idx(p.s))
            x, y, yaw = float(tk.ref.x[i]), float(tk.ref.y[i]), float(tk.ref.psi[i])
            for side in (1, -1):
                out[t, p.corner, p.place, side] = next((k for k in np.arange(0.0, 3.0, 0.01) if tk.geo.wall_clearance(x - k * side * np.sin(yaw), y + k * side * np.cos(yaw), yaw) <= 0.0), 3.0)
    return out


def main():
    d = pd.read_csv(HERE / "step15/pushes.csv.gz", low_memory=False).fillna({"failure": "", "twin_failure": "", "corner": "", "place": ""})
    d = main_set(d)
    d = d[d.twin_failure == ""]
    w = rooms(d.track.unique())
    d = d.assign(room=[w[k] for k in zip(d.track, d.corner, d.place, d.side)], opposite=[w[k] for k in zip(d.track, d.corner, d.place, -d.side)], bad=~d.safe.astype(bool), family=np.where(d.controller == CTL[0], "SlipMPC", "residual"))
    d["where"] = np.where(d.place.isin(["straight", "approach"]), "straights and approaches", "in corners")
    d["wall"] = np.select([(d.room < NEAR) & (d.opposite > FAR), (d.opposite < NEAR) & (d.room > FAR), (d.room >= NEAR) & (d.opposite >= NEAR)], ["towards the near wall", "away from it", "no near wall"], "both sides narrow")
    rows = []
    for (loc, wall, fam, plan), q in d.groupby(["where", "wall", "family", "plan"]):
        k = q.drop_duplicates(["track", "corner", "place"])
        rows.append(dict(where=loc, wall=wall, family=fam, plan=plan, places=len(k), pushes=len(q), failed_percent=100 * q.bad.mean(), side_percent=100 * q[q.kind == "side"].bad.mean(), yaw_percent=100 * q[q.kind == "yaw"].bad.mean(), room_min=k.room.min(), room_max=k.room.max()))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "step15_tables/room.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string(index=False))
    # what if a push towards a near wall ended like one at a place without a near wall? Only the average over places, friction and size: a rough guide
    rows = []
    for (fam, plan), q in d.groupby(["family", "plan"]):
        straight = q["where"] == "straights and approaches"
        near, free = straight & (q.wall == "towards the near wall"), straight & (q.wall == "no near wall")
        same = q[near].groupby(["kind", "level", "mu_scale"]).size() @ q[free].groupby(["kind", "level", "mu_scale"]).bad.mean()
        rows.append(dict(family=fam, plan=plan, failed_percent=100 * q.bad.mean(), near_wall_share=100 * (q.bad & near).sum() / q.bad.sum(), near_wall_share_of_straights=100 * (q.bad & near).sum() / (q.bad & straight).sum(), with_room_percent=100 * (q[~near].bad.sum() + same) / len(q)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "step15_tables/room_effect.csv", index=False, float_format="%.4g")
    print(t.round(1).to_string(index=False))
    # how much better could recovery be at least? A push that one of the four controllers survives can be survived
    push = ["plan", "track", "corner", "place", "kind", "level", "side", "mu_scale"]
    n = d.groupby([*push, "where"]).agg(runs=("bad", "size"), all_fail=("bad", "all")).reset_index()
    n = n[n.runs == len(CTL)]  # a usable reference for all four
    r = d[d.controller != CTL[0]].merge(n[push], on=push)
    rows = [dict(plan=p, where=loc, pushes=len(q), all_four_fail_percent=100 * q.all_fail.mean(), residual_percent=100 * r[(r.plan == p) & r["where"].isin(q["where"].unique())].bad.mean()) for p, z in n.groupby("plan") for loc, q in [("everywhere", z), *z.groupby("where")]]
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "step15_tables/any_controller.csv", index=False, float_format="%.4g")
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
