"""The step 1.5 pushes for selected friction-aware plans of step 2A-0 (docs/phase2_step2a0.md).

    PYTHONPATH=. uv run python results/phase2/step2a0_pushes.py f0.70_v14@0.6 c0.50_v10@1:SlipMPC    # drive (adds to earlier cells), then compare
    PYTHONPATH=. uv run python results/phase2/step2a0_pushes.py --only-compare

A cell is one plan at one friction level, for all controllers or one family. Same places and tracks as in step 1.5
(benchmarks/phase2_step15): fixed places, moderate and strong pushes, which is what step 1.5 compares.
Compared push by push with the same controller on the Phase I plan, from the step 1.5 runs. The plans of step 1.5 (10 and 14 m/s, Phase I
corners) need no new runs; those that a best strategy uses are added to the table.
"""

import argparse
import json
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
from step15_analysis import CASE, CTL, P1, main_set, paired  # noqa: E402

from step2a0_added import MUS, family, parse, register  # noqa: E402
from step2a0_validation import to_judge  # noqa: E402

from pilot import disturb, telemetry  # noqa: E402

OUT = HERE / "step2a0_motion"
read = lambda f: pd.read_csv(f).fillna({"failure": "", "twin_failure": "", "corner": "", "place": ""})  # noqa: E731


def drive(cells, workers=8):
    sizes, cases = {k: {n: v for n, v in lv.items() if n in ("moderate", "strong")} for k, lv in disturb.frozen()["sizes"].items()}, []
    for c in cells:
        p, mu, fam = parse(c)
        cases += [x for x in disturb.push_cases(disturb.spec()["tracks"]["main"], [f"{p}@{mu:g}"], sizes, mus=[mu], keep=disturb.spec()["places"]["fixed"]) if fam in ("", family(x["controller"]))]
    cases = [c for t in disturb.spec()["tracks"]["main"] for c in cases if c["track"] == t]
    d, info = disturb.drive(cases, workers, setup=register), []
    new = dict(git=telemetry._git(), changed_since_freeze=disturb.changed_code(), cells=cells, sizes=sizes, runs=len(d))
    if (OUT / "pushes.csv.gz").exists():
        info, d = json.loads((OUT / "pushes.json").read_text()), pd.concat([pd.read_csv(OUT / "pushes.csv.gz", low_memory=False), d], ignore_index=True)
        assert not d.duplicated([*CASE, "plan"]).any(), "a cell has been driven before"
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "pushes.csv.gz", index=False, float_format="%.7g", compression=dict(method="gzip", mtime=0))
    (OUT / "pushes.json").write_text(json.dumps([*info, new], indent=1) + "\n")


def compare() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every cell that a best strategy uses or that was driven, and every best strategy whose cells are all there, against Phase I.
    The same for 10 m/s on good roads alone, which is not a best strategy but holds on the validation tracks."""
    ref, best = main_set(read(HERE / "step15/pushes.csv.gz")), to_judge()
    picked = {f"{x[f'plan_{mu:g}']}@{mu:g}" for _, x in best.iterrows() for mu in MUS}
    had = ref.assign(plan=ref.plan + "@" + ref.mu_scale.map("{:g}".format))
    d = pd.concat([had[had.plan.isin(picked)], *([main_set(read(OUT / "pushes.csv.gz"))] if (OUT / "pushes.csv.gz").exists() else [])], ignore_index=True)
    cells, strategies = [], []
    for (p, c), b in d[~d.plan.str.startswith(P1)].groupby(["plan", "controller"]):
        a = ref[(ref.plan == P1) & (ref.controller == c) & (ref.mu_scale == float(p.split("@")[1]))]
        r = b[(b.twin_failure == "") & (b.recovered == True)]  # noqa: E712
        cells.append(dict(cell=p, controller=c, **paired(a, b), no_reference=int((b.twin_failure != "").sum()), recovery_s_median=r.recovery_s.median(), time_lost_ms_mean=1e3 * r.time_lost.mean()))
    for x in best.drop_duplicates(["family", *(f"plan_{mu:g}" for mu in MUS)]).to_dict("records"):
        names = [f"{x[f'plan_{mu:g}']}@{mu:g}" for mu in MUS]
        cs = [c for c in CTL if family(c) == x["family"]]
        if missing := [n for n in names if set(cs) - set(d[d.plan == n].controller)]:
            print("no pushes for", x["family"], x["rules"], x["set"], "|", " ".join(missing))
            continue
        for c in cs:
            strategies.append(dict(rules=x["rules"], strategy=" / ".join(n.split("@")[0] for n in names), family=x["family"], controller=c, **paired(ref[(ref.plan == P1) & (ref.controller == c)], d[d.plan.isin(names) & (d.controller == c)])))
    t = pd.DataFrame(cells)
    return t.assign(mu=t.cell.str.split("@").str[1].astype(float)).sort_values(["mu", "cell", "controller"]).drop(columns="mu"), pd.DataFrame(strategies)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="*", help="name@friction, for example c0.80_v10@0.8")
    ap.add_argument("--only-compare", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if not a.only_compare:
        drive(a.cells, a.workers)
    for name, t in zip(("in_motion", "in_motion_strategies"), compare()):
        t.to_csv(HERE / f"step2a0_tables/{name}.csv", index=False, float_format="%.4g")
        print(t.round(2).to_string(index=False), "\n")
