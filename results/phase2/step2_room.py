"""Do the extra failures of a higher top speed happen where the line passes close to a wall? For docs/phase2_decision_summary.md. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2_room.py

Exploratory. Uses the runs of step2a0_draws.py: all 400 raw starts of the development tracks at all four friction levels. ``room``: how far
the car, standing on the line and aligned with it, could be moved sideways before it touches a wall, on the closer side.
A failure is counted where it ended. "New": failed with this plan but not with the Phase I plan, same controller, start and friction.
The second table counts by start instead: does the line come close to a wall within the next 10 m? Only starts at which the plan is clearly
faster than the Phase I plan (1 m/s for 10 m/s, 2 m/s for 14 m/s); in corners all plans drive the same speed.
"""

import itertools
import pathlib

import numpy as np
import pandas as pd

from pilot import bench

HERE = pathlib.Path(__file__).parent
REF, NEAR, STEP, AHEAD = bench.reference_plan(), 0.35, 1.0, 10.0  # [m]
FASTER = {"v10_a4_b4": 1.0, "v14_a4_b4": 2.0}  # [m/s]
KEY = ["track", "scenario", "controller", "mu_scale"]


def line_room(track: str) -> pd.DataFrame:
    """Room on the closer side for every metre of the line, and whether that metre is on a straight."""
    tk = bench.bench_track(track)
    gates = bench.load_scenarios()["gates"]
    g = gates[gates.track == track]
    rows = []
    for s in np.arange(0.0, tk.ref.length, STEP):
        i = int(tk.ref.idx(s))
        x, y, yaw = float(tk.ref.x[i]), float(tk.ref.y[i]), float(tk.ref.psi[i])
        free = lambda k, side: tk.geo.wall_clearance(x - k * side * np.sin(yaw), y + k * side * np.cos(yaw), yaw) > 0.0  # noqa: B023, E731
        near = next((k for k in np.arange(0.0, 1.5, 0.05) if not (free(k, 1) and free(k, -1))), 1.5)
        rows.append(dict(track=track, s=s, room=near, straight=bench.sector_at(g, s, 0.0, tk.ref.length).startswith("S")))
    return pd.DataFrame(rows)


def by_start(d, at) -> pd.DataFrame:
    """Failed starts in points more than with the Phase I plan, mean of the four friction levels, 95% interval by bootstrap over starts."""
    n, rng, rows = int(AHEAD / STEP), np.random.default_rng(0), []
    st = d[d.controller == "slip-mpc"].drop_duplicates(["track", "scenario", "plan"]).pivot(index=["track", "scenario"], columns="plan", values="v_plan0")
    s0 = d.drop_duplicates(["track", "scenario"]).set_index(["track", "scenario"]).start_s
    room = pd.Series({k: at[k[0]].room.to_numpy()[np.arange(int(round(s)), int(round(s)) + n + 1) % len(at[k[0]])].min() for k, s in s0.items()})
    bad = (~d.safe).groupby([d.track, d.scenario, d.family, d.plan]).mean().unstack("plan")  # over friction levels and seeds
    for p, dv in FASTER.items():
        fast = st.index[st[p] - st[REF] >= dv]
        for near, fam in itertools.product((True, False), ("SlipMPC", "residual")):
            k = [i for i in fast if (room[i] < NEAR) == near]
            x = 100 * (bad[p] - bad[REF]).loc[[(*i, fam) for i in k]].to_numpy()
            b = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
            rows.append(dict(plan=p, wall_within_10_m=near, family=fam, starts=len(x), failed_phase1_percent=100 * bad[REF].loc[[(*i, fam) for i in k]].mean(), points=x.mean(), lo=np.quantile(b, 0.025), hi=np.quantile(b, 0.975)))
    return pd.DataFrame(rows)


def main():
    line = pd.concat([line_room(t) for t in bench.spec()["tracks"]["dev"]], ignore_index=True)
    at = {t: q for t, q in line.groupby("track")}
    d = pd.read_csv(HERE / "step2a0_draws/p2.csv.gz", low_memory=False)
    d = d.assign(safe=d.safe.astype(bool), family=np.where(d.controller == "slip-mpc", "SlipMPC", "residual"))
    ref = d[d.plan == REF].set_index(KEY).safe
    rows = []
    for p in FASTER:
        q = d[(d.plan == p) & ~d.safe]
        q = q[ref.loc[pd.MultiIndex.from_frame(q[KEY])].to_numpy()]  # the new ones
        place = [at[t].iloc[int(round(s / STEP)) % len(at[t])] for t, s in zip(q.track, q.fail_s)]
        q = q.assign(room=[x.room for x in place], straight=[x.straight for x in place])
        for (fam, mu), z in [*q.groupby(["family", "mu_scale"]), *(((f, "all"), z) for f, z in q.groupby("family"))]:
            rows.append(dict(plan=p, family=fam, mu_scale=mu, new_failures=len(z), on_straights_percent=100 * z.straight.mean(), near_wall_percent=100 * (z.room < NEAR).mean(), near_wall_on_straights_percent=100 * ((z.room < NEAR) & z.straight).mean(), room_median=z.room.median()))
    t = pd.DataFrame(rows)
    s = line[line.straight]
    print(f"line within {NEAR} m of room: {100 * (line.room < NEAR).mean():.0f}% of all metres, {100 * (s.room < NEAR).mean():.0f}% of the straights ({len(s)} m of {len(line)} m)")
    t = t.assign(line_near_wall_percent=100 * (line.room < NEAR).mean(), straights_near_wall_percent=100 * (s.room < NEAR).mean(), straights_percent=100 * line.straight.mean())
    t.to_csv(HERE / "step2a0_tables/room.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string(index=False))
    t = by_start(d, at)
    t.to_csv(HERE / "step2a0_tables/room_starts.csv", index=False, float_format="%.4g")
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
