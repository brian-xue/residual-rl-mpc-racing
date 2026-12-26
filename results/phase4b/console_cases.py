"""Representative pushes of Phase IV-B as experiments for the console of Phase III (docs/phase4b.md, "Cases to open in the console").

    PYTHONPATH=. uv run python results/phase4b/console_cases.py            # writes results/phase4b/console/*.experiment.json and index.csv (once)
    mkdir -p runs/console && cp results/phase4b/console/*.experiment.json runs/console/ && uv run python -m pilot.console

Drawn at random from what the study recorded, with a fixed number, not picked for a good story. Each file holds the push as it was and one change at all five
delays. They are driven with the solver of the console, not with the faster one of the study, and every run has to end as the study recorded it.
"""

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
import analysis as an  # noqa: E402
import run as study  # noqa: E402

from pilot import counterfactual as cf  # noqa: E402
from pilot.session import Change, Session, branch, experiment  # noqa: E402

OUT = HERE / "console"
WORDS = {"off": "residual off", "half": "50% of the residual", "seed0": "residual of seed 0", "seed1": "residual of seed 1", "left3": "0.03 rad to the left for 0.1 s", "right3": "0.03 rad to the right for 0.1 s", "left6": "0.06 rad to the left for 0.1 s", "right6": "0.06 rad to the right for 0.1 s"}


def choose() -> list[tuple[str, str, str]]:
    """(name of the file, case, the change that it shows). One push and one change for each question, all but the last from the validation tracks."""
    d, runs, *_ = an.load(HERE, ["val", "final"])
    d, ok = an.grid(d, runs)
    lim = pd.read_csv(HERE / "limits.csv.gz", keep_default_na=False)
    found = lim[(lim.what == "search") & (lim.delay_ms == 50) & lim.safe.astype(bool)].case
    rng, names = np.random.default_rng(study.C["sample"]["seed"]), an.CHANGES + an.NUDGES
    val, final, bad, n = (d.set == "val").to_numpy(), (d.set == "final").to_numpy(), ~d.was.to_numpy(), len(an.CHANGES)
    strong, late = ((d.push == "yaw") & (d.level == "strong")).to_numpy(), ok[:, 1:, :n].any((1, 2))

    def one(name, cases, variants):
        """A case at random, then one of the variants that show it, at random too. ``variants``: [case, variant]."""
        i = rng.choice(np.flatnonzero(cases & variants.any(1)))
        return name, d.case[i], names[rng.choice(np.flatnonzero(variants[i]))]

    pad = lambda x: np.c_[x, np.zeros((len(d), len(names) - x.shape[1]), bool)]  # noqa: E731
    changes, nudges = ok[:, :, :n], np.concatenate([np.zeros((len(d), 5, n), bool), ok[:, :, n:]], axis=2)
    return [
        one("window-closes", val & bad & strong & ~late, pad(changes[:, 0])),  # saved with the push, by nothing 50 ms later
        one("window-open-at-50-ms", val & bad & strong & ~changes[:, 2:].any((1, 2)), pad(changes[:, 1])),
        one("late-change-saves", val & bad, pad(changes[:, 4])),
        one("only-a-nudge-saves", val & bad & strong & ~changes[:, 1].any(1), nudges[:, 1]),
        one("too-late-for-the-residual", val & bad & strong & ~ok.any((1, 2)) & d.case.isin(found).to_numpy(), pad(np.ones((len(d), n), bool))),  # but the search saves it from 50 ms on
        one("change-loses-a-safe-one", val & ~bad, pad(~changes[:, 1])),
        one("historical-final", final & bad & strong, pad(changes[:, 0] & ~changes[:, 1])),
    ]


def build(job) -> dict:
    name, i, v = job
    c = study.cases_table().set_index("case", drop=False).loc[i].to_dict()
    r = cf.row_of(i)
    setup, k0 = study.setup_of(r)
    runs = pd.read_csv(HERE / f"{c['set']}_runs.csv.gz", keep_default_na=False, na_values=[""])
    runs = runs[(runs.case == i) & runs.variant.isin(["original", v])]
    base, done = Session(setup), []
    base.advance()
    for q in runs.to_dict("records"):
        if q["too_late"]:
            continue
        new = base
        if q["variant"] != "original":
            new, same = branch(base, Change(at=int(q["at"]), **study.VARIANTS[v]))
            if not same["identical"]:
                raise RuntimeError(f"{i}: not the same run before the branch")
            new.advance()
        if (new.outcome, new.verdict["failure"]) != (q["outcome"], q["failure"] if isinstance(q["failure"], str) else ""):
            raise RuntimeError(f"{i}, {v}, {q['delay_ms']} ms: {new.outcome}, {new.verdict['failure']} is not what the study recorded: {q['outcome']}, {q['failure']}")
        done.append((q["delay_ms"], new))
    experiment.save(OUT / name, [x for _, x in done], f"{name}, {r['corner']} {r['place']}")  # the console adds track, friction and seed
    return dict(file=f"{name}{experiment.SUFFIX}", case=i, set=c["set"], track=c["track"], direction=c["direction"], friction=c["mu_scale"], what=f"{c['push']} push, {c['level']}, {'to the left' if c['side'] > 0 else 'to the right'}, {c['corner']} {c['place']}", variant=v, change=WORDS[v],
                change_key=next(iter(study.VARIANTS[v])), push_begins_s=k0 * study.TS, safe_at_ms=" ".join(str(ms) for ms, x in done if ms >= 0 and x.verdict["safe"]), as_it_was=done[0][1].verdict["text"])


def main():
    if OUT.exists() and any(OUT.glob("*.json")):
        sys.exit(f"error: {OUT} has cases already")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(7) as ex:
        d = pd.DataFrame(list(ex.map(build, choose())))
    d.to_csv(OUT / "index.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
