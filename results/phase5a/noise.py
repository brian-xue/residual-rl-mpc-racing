"""The control with noise once more, every run with noise of its own. Plan and expectations: configs/phase5a_review.yaml, "noise".

    PYTHONPATH=. uv run python results/phase5a/noise.py --out runs/phase5a          # after same.py, about ten minutes with 8 processes

The variant "noise" of same.py is Stable-Baselines3 with a rounding error more: does any rounding do to the hard cases what NumPy does? same.py is frozen. It
gave all runs of a group the noise of the first one. Here the seed of a run comes from its name alone (``seed_of``), so it does not matter which runs are driven
together, in which order, or by how many processes, and a single run can be driven again with the noise it had. New comparisons should take their seeds here too.

Everything else is as in same.py, and driven by its functions. Two things are checked on the way: the runs without noise must come out as in the first comparison,
and a sample is driven a second time, alone instead of in groups. Not timed. Never run it while measure.py runs.
"""

import argparse
import hashlib
import io
import json
import pathlib
import sys
import warnings
import zlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "performance")]
import same  # noqa: E402, first: it limits the threads before NumPy is loaded

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

PLAN = same.V.ROOT / "configs/phase5a_review.yaml"
N = yaml.safe_load(PLAN.read_text())["noise"]


def seed_of(case: str) -> int:
    """The seed of the noise in this run. From its name and nothing else."""
    return zlib.crc32(case.encode())


def first_seeds() -> dict:
    """{run: the seed it had in same.py}, which is that of the first run of its group. Needed to drive a run of the first comparison again."""
    return {row["case"]: zlib.crc32(task[0]["case"].encode()) for task in same.recorded_tasks(same.recorded_rows()) for row in task}


def saved(d: pd.DataFrame) -> pd.DataFrame:
    """As it is read back from a file: numbers with six digits."""
    return pd.read_csv(io.StringIO(d.to_csv(index=False, float_format="%.6g")), low_memory=False)


def unlike(a: pd.DataFrame, b: pd.DataFrame, by=("case",)) -> list:
    """The runs of ``a`` that are not the same in ``b``: any value, as it is saved. All of them have to be there."""
    a, b = (saved(x).set_index(list(by)) for x in (a, b))
    b = b.loc[a.index, list(a)]
    return sorted(a.index[~((a == b) | (a.isna() & b.isna())).all(axis=1)])


def drive(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(with noise, without): for each run what same.py saves about it. All with one policy. Runs at one place next to each other only save time."""
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    seed, noisy, plain = int(rows[0]["controller"].partition(":")[2]), [], []
    quiet = same.Driver(N["reference"], seed, None)
    for row in rows:
        s = setup_of(row)
        track = same.on_rust(track_of(s))
        first, pushes = quiet.drive(s, track)
        about = dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"])
        plain.append(dict(**about, variant=N["reference"], saved_failure=row["failure"] or "", **same.judged(row, s, track, first, pushes), **same.against(first, first)))
        mine = seed_of(row["case"])
        res, pushes = same.Driver("noise", seed, mine).drive(s, track)  # a new one: it also drives the undisturbed run that a pushed one is compared with, with the same noise
        noisy.append(dict(**about, variant="noise_again", saved_failure=row["failure"] or "", **same.judged(row, s, track, res, pushes), **same.against(first, res), noise_seed=mine))
    return noisy, plain


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(same.V.ROOT / "runs/phase5a"), help="folder with the results of same.py (default: %(default)s)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--few", action="store_true", help="a small sample, to try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    first = pd.concat([pd.read_csv(f, low_memory=False) for f in out.glob("same_recorded.csv*")])
    rows = same.recorded_rows()
    rows = rows[rows.controller.str.contains(":")]
    assert len(rows) == N["runs"] and same.S["noise"] == N["size"]
    tasks = same.recorded_tasks(rows)
    tasks = tasks[:: len(tasks) // 12] if a.few else tasks

    res = same.spread(drive, tasks, a.workers, "noise")
    noisy, plain = (pd.DataFrame([r for x in res for r in x[i]]).sort_values("case") for i in (0, 1))
    some = [r for t in tasks for r in t][:: N["sample"]]
    alone = same.spread(drive, [[some[i]] for i in np.random.default_rng(same.V.C["seed"]).permutation(len(some))], max(a.workers // 2 - 1, 1), "alone")
    bad = dict(reference=unlike(plain, first[first.variant == N["reference"]]), groups=unlike(pd.DataFrame([r for x in alone for r in x[0]]), noisy))

    noisy.to_csv(out / "noise_again.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
    info = same.base.machine()
    for f in (PLAN, *(HERE / f"{n}.py" for n in ("noise", "same", "variants"))):
        info["source_sha256"][str(f.relative_to(same.V.ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    checks = dict(runs=len(noisy), sample=len(some), **{f"{k}_that_differ": v for k, v in bad.items()})
    (out / "machine_noise.json").write_text(json.dumps([dict(parts=["noise_again"], few=a.few, checks=checks, **info)], indent=1) + "\n")
    print(json.dumps(checks))
    if any(bad.values()):
        sys.exit("error: these runs did not come out as they should")


if __name__ == "__main__":
    main()
