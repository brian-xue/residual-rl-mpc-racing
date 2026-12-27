"""Representative cases of Phase IV-A as experiments for the console of Phase III (docs/phase4a.md, "Cases to open in the console").

    PYTHONPATH=. uv run python results/phase4a/console_cases.py            # writes results/phase4a/console/*.experiment.json and index.csv (once)
    mkdir -p runs/console && cp results/phase4a/console/*.experiment.json runs/console/ && uv run python -m pilot.console

Which cases: drawn at random from every class with a fixed number, not picked for a good story, and the two laps that Phase III had looked at. They are driven
with the solver of the console, not with the faster one of the study, and every run has to end as the study recorded it.
"""

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import analysis as an  # noqa: E402

from pilot import counterfactual as cf  # noqa: E402
from pilot.session import Change, Session, branch, experiment  # noqa: E402

OUT = HERE / "console"


def choose() -> list[tuple[str, str]]:
    """(name of the file, id of the case)"""
    cases, runs, _ = an.load(HERE, ["val", "final"])
    w, rng = an.wide(cases, runs), np.random.default_rng(cf.spec()["sample"]["seed"])
    k = an.classes(w[w.weight > 0])
    k = k[(k.set == "val") & (k.seed == an.BEST)]
    pick = lambda d: d.id.iloc[int(rng.integers(len(d)))]  # noqa: E731
    out = [(f"push-{c.replace(' ', '-')}", pick(k[k["class"] == c])) for c in ("harmful", "helpful", "not needed", "no difference")]
    of = cases[cases.id == out[0][1]].case.iloc[0]
    out += [("push-harmful-safe-neighbour", m) for m in cases[[of in x.split(" ") for x in cases.match_of]].id]
    first = w[w.instant.isin(["onset", "lead"])]
    other_only = first[(first.set == "val") & (first.kind == "pushes") & (first.weight > 0) & ~first.original & ~first.off.astype(bool) & ~first.half.astype(bool) & (first[[f"seed{s}" for s in an.SEEDS if s != an.BEST]].eq(True).any(axis=1)) & (first.seed == an.BEST)]
    out.append(("push-only-another-seed-saves", pick(other_only)))
    out.append(("start-RL-causes-failure", pick(first[(first.set == "final") & (first.kind == "p2") & (first.category == "RL causes failure")])))
    laps = first[first.kind.isin(["laps"]) & first.mu_scale.eq(0.6)]
    out.append(("lap-RL-rescues", pick(laps[(laps.set == "val") & (laps.category == "RL rescues")])))
    return out + [(f"lap-{t}-reverse", laps[(laps.set == "final") & (laps.track == t) & laps.original.eq(False) & laps.scenario.eq(0)].id.iloc[0]) for t in ("SaoPaulo", "YasMarina")]


def build(job) -> dict:
    name, i = job
    c = cf.cases_table().set_index("id", drop=False).loc[i].to_dict()
    runs = pd.read_csv(HERE / f"{c['set']}_runs.csv.gz", keep_default_na=False, na_values=[""])
    runs = runs[(runs.id == i) & ~runs.variant.isin(cf.spec()["controls"])]
    setup, _ = cf.setup_of(cf.row_of(c["case"]))
    base, done = Session(setup), []
    base.advance()
    for r in runs.to_dict("records"):
        if r["variant"] == "original":
            run = base
        else:
            if r["instant"] == "after" and r["variant"] != "off":
                continue
            run, same = branch(base, Change(at=int(r["at"]), **cf.variants(int(c["seed"]))[r["variant"]]))
            if not same["identical"]:
                raise RuntimeError(f"{i}: not the same run before the branch")
            run.advance()
        if r["whole"] and (run.outcome, run.verdict["failure"]) != (r["outcome"], r["failure"] if isinstance(r["failure"], str) else ""):
            raise RuntimeError(f"{i}, {r['variant']}: {run.outcome}, {run.verdict['failure']} is not what the study recorded: {r['outcome']}, {r['failure']}")
        done.append(run)
    d = cf.row_of(c["case"])
    what = f"{d['push']} push, {d['level']}, {d['corner']} {d['place']}" if c["kind"] == "pushes" else "disturbed start" if c["kind"] == "p2" else "lap"
    where = f", {d['corner']} {d['place']}" if c["kind"] == "pushes" else ""
    experiment.save(OUT / name, done, f"{name}{where}")  # the console adds track, friction and seed
    return dict(file=f"{name}{experiment.SUFFIX}", id=i, set=c["set"], track=c["track"], direction=c["direction"], friction=c["mu_scale"], what=what, seed=c["seed"], category=c["category"],
                runs=" | ".join(f"{experiment.label_of(r)}: {r.verdict['text']}" for r in done))


def main():
    if OUT.exists() and any(OUT.glob("*.json")):
        sys.exit(f"error: {OUT} has cases already")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        d = pd.DataFrame(list(ex.map(build, choose())))
    d.to_csv(OUT / "index.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
