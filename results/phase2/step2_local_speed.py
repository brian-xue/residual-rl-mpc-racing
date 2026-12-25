"""Could a faster plan keep its gain if it stayed slow only where its extra failures start? Used in docs/phase2_decision_summary.md. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2_local_speed.py

Arithmetic on the disturbed starts and flying laps of step 1. A start in a sector that stays slow is taken to end as it did on the Phase I plan,
and the sector to take as long. The sectors are chosen on a random half of the starts and counted on the other half, both ways, 50 times:
choosing and counting on the same starts would only show that known failures can be avoided.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(pathlib.Path(__file__).parent)]
from step2a0_added import load  # noqa: E402

from pilot import bench  # noqa: E402

HERE, REF = pathlib.Path(__file__).parent, bench.reference_plan()
FAMILIES = {"SlipMPC": ["slip-mpc"], "residual": ["slip-rl:0", "slip-rl:1", "slip-rl:2"]}
SEC, KEY = ["track", "sector"], ["track", "scenario", "mu_scale", "controller"]


def main():
    r, gates = load(), bench.load_scenarios()["gates"].sort_values("s")
    p, rows = r["p2"][r["p2"].plan.isin([REF, "v10_a4_b4", "v14_a4_b4"])].copy(), []
    p["sector"] = [(g := gates[gates.track == t]).sector.iloc[np.searchsorted(g.s, s, side="right") - 1] for t, s in zip(p.track, p.start_s)]
    p["bad"] = (~p.safe.astype(bool)).astype(int)
    n_sectors = len(gates[gates.track.isin(p.track.unique())])
    for plan in ("v10_a4_b4", "v14_a4_b4"):
        for fam, cs in FAMILIES.items():
            q = p[p.controller.isin(cs)]
            a, d = q[q.plan == REF].set_index(KEY).bad, q[q.plan == plan].set_index(KEY)
            d = d.assign(more=d.bad - a.reindex(d.index), raw=d.raw.astype(bool), screened=d.screened.astype(bool)).reset_index()
            t = r["sectors"]
            t = t[t.plan.isin([REF, plan]) & t.controller.isin(cs)].groupby(["plan", *SEC]).sector_time.mean()
            saved, lap = t[REF] - t[plan], t[REF].groupby("track").sum()
            starts = d[["track", "scenario"]].drop_duplicates().reset_index(drop=True)
            for n in (0, 3, 6, 12):
                got = []
                for rep in range(50):
                    half = starts[np.random.default_rng(rep).random(len(starts)) < 0.5]
                    first = pd.MultiIndex.from_frame(d[["track", "scenario"]]).isin(pd.MultiIndex.from_frame(half))
                    for choose, count in ((first, ~first), (~first, first)):
                        slow = d[choose].groupby(SEC).more.sum().sort_values(ascending=False, kind="stable").index[:n]
                        z = d[count & ~pd.MultiIndex.from_frame(d[SEC]).isin(slow)]
                        gain = 100 * (saved[~saved.index.isin(slow)].groupby("track").sum().reindex(lap.index, fill_value=0) / lap).mean()
                        got.append((2 * z[z.raw].more.sum() / len(cs), 2 * z[z.screened].more.sum() / len(cs), gain))  # twice: only half of the starts are counted
                o = np.mean(got, axis=0)
                rows.append(dict(plan=plan, family=fam, slow_sectors=n, of=n_sectors, more_raw=o[0], more_screened=o[1], gain=o[2]))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "step2a0_tables/local_speed.csv", index=False, float_format="%.4g")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
