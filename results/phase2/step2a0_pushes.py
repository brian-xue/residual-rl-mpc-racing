"""The step 1.5 pushes for selected friction-aware plans of step 2A-0 (docs/phase2_step2a0.md).

    PYTHONPATH=. uv run python results/phase2/step2a0_pushes.py c0.80_v10@0.8 c0.80_v10@1            # drive, then compare
    PYTHONPATH=. uv run python results/phase2/step2a0_pushes.py --only-compare

A cell is one plan at one friction level. Same places, sizes and tracks as in step 1.5 (benchmarks/phase2_step15), fixed places only.
Compared push by push with the same controller on the Phase I plan, from the step 1.5 runs.
"""

import argparse
import json
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
from step15_analysis import CTL, P1, main_set, paired  # noqa: E402

from step2a0_added import register  # noqa: E402

from pilot import disturb, telemetry  # noqa: E402

OUT = HERE / "step2a0_motion"
read = lambda f: pd.read_csv(f).fillna({"failure": "", "twin_failure": "", "corner": "", "place": ""})  # noqa: E731


def drive(cells, workers=8):
    sizes, cases = disturb.frozen()["sizes"], []
    for c in cells:
        cases += disturb.push_cases(disturb.spec()["tracks"]["main"], [c], sizes, mus=[float(c.split("@")[1])], keep=disturb.spec()["places"]["fixed"])
    cases = [c for t in disturb.spec()["tracks"]["main"] for c in cases if c["track"] == t]
    d = disturb.drive(cases, workers, setup=register)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "pushes.csv.gz", index=False, float_format="%.7g", compression=dict(method="gzip", mtime=0))
    (OUT / "pushes.json").write_text(json.dumps(dict(git=telemetry._git(), changed_since_freeze=disturb.changed_code(), cells=cells, sizes=sizes, runs=len(d)), indent=1) + "\n")


def compare() -> pd.DataFrame:
    d, ref, rows = main_set(read(OUT / "pushes.csv.gz")), main_set(read(HERE / "step15/pushes.csv.gz")), []
    for p in d.plan.unique():
        mu = float(p.split("@")[1])
        for c in CTL:
            a, b = ref[(ref.plan == P1) & (ref.controller == c) & (ref.mu_scale == mu)], d[(d.plan == p) & (d.controller == c)]
            r = b[(b.twin_failure == "") & (b.recovered == True)]  # noqa: E712
            rows.append(dict(cell=p, controller=c, **paired(a, b), no_reference=int((b.twin_failure != "").sum()), recovery_s_median=r.recovery_s.median(), time_lost_ms_mean=1e3 * r.time_lost.mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="*", help="name@friction, for example c0.80_v10@0.8")
    ap.add_argument("--only-compare", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if not a.only_compare:
        drive(a.cells, a.workers)
    t = compare()
    (HERE / "step2a0_tables").mkdir(exist_ok=True)
    t.to_csv(HERE / "step2a0_tables/in_motion.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string(index=False))
