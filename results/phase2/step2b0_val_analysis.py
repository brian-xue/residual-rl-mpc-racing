"""Tables and figure of docs/phase2_step2b0_val.md, from the saved runs of the validation, step 1 and the development test. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2b0_val_analysis.py

Rule and expectations: configs/phase2_step2b0_val.yaml. Most functions are those of step2b0_analysis.py, the analysis of the development test.
"""

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import step2b0_validation  # noqa: E402, F401, I001  (first: it points pilot.room to the validation tracks)
import step2b0_analysis as a  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pilot import score  # noqa: E402

FAST = a.ORDER[-1]  # 14 m/s on the new line. Same limits, for information only
a.COMPARE["14 m/s on the new line, against Phase I"] = (a.REF, FAST)
failed = lambda x: int((~x.astype(bool)).sum())  # noqa: E731


def by_track(runs) -> pd.DataFrame:
    """Failed disturbed starts per track, all controllers of a family together."""
    d = pd.concat([x.assign(set=k) for k, x in score.p2_sets(runs["p2"]).items()]).assign(family=lambda x: x.controller.map(a.family))
    t = d.groupby(["set", "family", "track", "plan"]).safe.agg(runs="size", failed=failed).reset_index()
    return t.pivot(index=["set", "family", "track", "runs"], columns="plan", values="failed")[a.there(d)].reset_index()


def starts_together(sets: dict, n=10000) -> pd.DataFrame:
    """Change of the share of failed starts in points, start by start, for each set of tracks and for all ten. 95% interval: bootstrap over the
    starts within every track and friction level; the three seeds of one start stay together."""
    rng, rows = np.random.default_rng(0), []
    sets = {**sets, "all ten tracks": pd.concat(sets.values(), ignore_index=True)}
    for where, p2 in sets.items():
        for kind, d in score.p2_sets(p2).items():
            for fam, cs in a.FAMS.items():
                q = d[d.controller.isin(cs)]
                m = 1 - q.assign(safe=q.safe.astype(int)).groupby(["track", "mu_scale", "scenario", "plan"]).safe.mean().unstack("plan")
                for name, (x, y) in a.COMPARE.items():
                    if not {x, y} <= set(m) or m[[x, y]].isna().any().any():
                        continue
                    z = [g.to_numpy() for _, g in (m[y] - m[x]).groupby(level=["track", "mu_scale"])]
                    total = sum(g[rng.integers(0, len(g), (n, len(g)))].sum(1) for g in z) / len(m)
                    lo, hi = np.percentile(100 * total, [2.5, 97.5])
                    rows.append(dict(tracks=where, set=kind, family=fam, comparison=name, starts=len(m), failed_ref=100 * m[x].mean(), failed=100 * m[y].mean(), points=100 * (m[y] - m[x]).mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def counts(sets: dict) -> pd.DataFrame:
    """Failed starts per controller on both sets of tracks."""
    rows = []
    for where, p2 in sets.items():
        for kind, d in score.p2_sets(p2).items():
            t = d.groupby(["controller", "plan"]).safe.agg(failed).unstack("plan")
            rows.append(t[a.there(d)].assign(tracks=where, set=kind, starts=d.groupby(["controller", "plan"]).size().max()).reset_index())
    return pd.concat(rows, ignore_index=True)


def unsafe_runs(runs, extra=None) -> pd.DataFrame:
    """Every place where an undisturbed car fails, on normal laps, flying laps and the extra laps."""
    parts = [(k, runs[k]) for k in ("laps", "stints")] + ([("extra laps", extra)] if extra is not None else [])
    d = pd.concat([x.assign(runs=k) for k, x in parts], ignore_index=True)
    d = d[~d.safe.astype(bool)]
    return d.groupby(["runs", "plan", "controller", "track", "mu_scale", "fail_sector", "failure"], dropna=False).size().reset_index(name="failed")


# Added after the verdict was known: V2 had asked for the gain at fast places near a wall only. Decides nothing.
def by_room(p2: dict, starts: dict) -> pd.DataFrame:
    """Failed raw starts by the room of both lines in the next 10 m, wherever the start is and however fast the car is there."""
    out, need = [], a.room.spec()["line"]["room_m"] - 1e-9
    for tracks, d in p2.items():
        s = starts[tracks]
        s = s.assign(near=np.select([s.room_old >= need, s.room_new >= need], ["no wall near", "wall near, new line has 35 cm"], "wall near on both lines"), speed=np.where(s.kind == "not faster", "not faster", "fast"))
        m = score.p2_sets(d)["raw"].merge(s[["track", "scenario", "near", "speed", "room_old", "room_new"]], on=["track", "scenario"], validate="many_to_one").assign(family=lambda x: x.controller.map(a.family))
        t = m[m.plan.isin([a.REF, a.TEN, a.NEW_TEN])].groupby(["family", "speed", "near", "plan"]).safe.agg(failed).unstack("plan")
        n = s.groupby(["speed", "near"]).agg(starts=("scenario", "size"), room_old_cm=("room_old", lambda x: 100 * x.median()), room_new_cm=("room_new", lambda x: 100 * x.median()))
        out.append(t.reset_index().merge(n.reset_index(), on=["speed", "near"]).assign(tracks=tracks))
    d = pd.concat(out, ignore_index=True)
    drop = d[a.TEN] - d[a.NEW_TEN]
    return d.assign(drop=drop, share_of_drop=100 * drop / drop.groupby([d.tracks, d.family]).transform("sum"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "step2b0_val"))
    ap.add_argument("--out", default=str(HERE / "step2b0_val_tables"))
    ap.add_argument("--figures", default=str(a.FIG))
    o = ap.parse_args()
    new, out, fig = pathlib.Path(o.runs), pathlib.Path(o.out), pathlib.Path(o.figures)
    runs, starts, dev = a.load(new, [HERE / "step1_val"]), a.kinds_of_starts(), a.load()["p2"]
    extra, d = pd.read_csv(new / "laps_more_starts.csv.gz"), a.push_runs(new / "pushes.csv.gz", new / "pushes_old.csv.gz")
    v, each = a.verdict(runs)
    sets = {"development": dev, "validation": runs["p2"]}
    r = dict(verdict=v, controllers=each, changes=a.changes(runs), by_friction=a.by_friction(runs), by_track=by_track(runs), by_place=a.by_place(runs, starts), starts=starts, still_failing=a.still_failing(runs, starts),
             together=starts_together(sets), counts=counts(sets), pace=a.pace(runs), inputs=a.inputs(runs), tracking=a.car_and_line(runs), more_starts=a.more_starts(new / "laps_more_starts.csv.gz", ()),
             unsafe=unsafe_runs(runs, extra), screen=a.screened(new / "screen.csv.gz"), pushes=a.push_table(d), push_by_kind=pd.concat([a.push_table(d[d.kind == k]).assign(kind=k) for k in ("side", "yaw")]),
             push_kinds=a.push_kinds(d), push_endings=a.push_endings(d), push_room=a.push_room(d))
    r["by_room"] = by_room(sets, {"development": pd.read_csv(HERE / "step2b0_tables/starts.csv"), "validation": starts})
    r["expectations"] = a.confirmed(v, each, r["by_place"], r["pushes"])
    out.mkdir(exist_ok=True)
    for k, x in r.items():
        x.to_csv(out / f"{k}.csv", index=False, float_format="%.4g")
        print(f"\n== {k}\n{x.round(2).to_string(index=False)}" if len(x) <= 80 else f"\n== {k}: {len(x)} rows")
    fig.mkdir(parents=True, exist_ok=True)
    a.fig_failures(each, fig / "step2b0_val_failures.png", limit=6, of=600)


if __name__ == "__main__":
    main()
