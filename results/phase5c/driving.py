"""Is it the same driving with the closed forms? (docs/phase5c.md). Plan and criteria: configs/phase5c.yaml, "same_driving". Not timed:

    PYTHONPATH=. uv run python results/phase5c/driving.py laps --out runs/phase5c          # the twelve laps
    PYTHONPATH=. uv run python results/phase5c/driving.py phase1 --out runs/phase5c        # the 352 laps of Phase I
    PYTHONPATH=. uv run python results/phase5c/driving.py recorded --out runs/phase5c      # the 6,814 hard cases. --shard 0/4: a quarter of them
    PYTHONPATH=. uv run python results/phase5c/driving.py join --out runs/phase5c          # puts the shards together

Every run is driven by C and by S, F and the control H, with the policy in NumPy or without one, and compared with C: at every control step, and how it ended. S and F are also
compared with each other. The comparisons, and how the hard cases are driven and judged, are those of Phases V-A and V-B (results/phase5a/same.py), unchanged. Never run it
while timing.py runs.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends as V  # noqa: E402
import points  # noqa: E402

same5a, base = points.same5a, points.base
LETTERS = (*V.BACKENDS, V.CONTROL)


class Counting:
    """While it is open, the solvers note what they did in every control step, as in results/phase5b/driving.py: (code of the attempt without limits, iterations of OSQP or 0, polished).
    With the class of this phase that has a ``solve`` of its own."""

    def __enter__(self):
        import osqp

        from pilot import optin, structured

        self.seen, asked = [], []
        self.saved = [(c, c.solve) for c in (osqp.OSQP, optin.OptInSlipMPC, structured.FusedSlipMPC)]

        def native(solver, *a, _real=osqp.OSQP.solve, **k):
            r = _real(solver, *a, **k)
            asked.append((r.info.iter, r.info.status_polish))
            return r

        def step(cls):
            def solve(mpc, *a, _real=cls.solve, **k):
                if type(mpc).solve is not solve:  # a class that hands a step over to the class before it
                    return _real(mpc, *a, **k)
                asked.clear()
                r = _real(mpc, *a, **k)
                self.seen.append((mpc.code, *(asked[-1] if asked else (0, 0))))
                return r
            return solve

        osqp.OSQP.solve = native
        for c in (optin.OptInSlipMPC, structured.FusedSlipMPC):
            c.solve = step(c)
        return self

    def __exit__(self, *_):
        for c, f in self.saved:
            c.solve = f

    def steps(self, n: int) -> np.ndarray:
        """The last ``n`` control steps: before them a run may have driven another one, to be compared with."""
        x = np.array(self.seen[len(self.seen) - n:], int).reshape(-1, 3)
        assert len(x) == n, (len(x), n)
        return x

    def sums(self, n: int) -> dict:
        x = self.steps(n)
        osqp_ = x[x[:, 1] > 0]
        return dict(accepted=int((x[:, 0] == 0).sum()), solves=len(osqp_), iterations=int(osqp_[:, 1].sum()), iterations_max=int(osqp_[:, 1].max(initial=0)), unpolished=int((osqp_[:, 2] != 1).sum()))


def rows_of(runs: dict, **who) -> list[dict]:
    """``runs``: letter -> (result, what the solvers did). Everybody against C, and F against S to the last bit."""
    c, s = runs["C"][0], runs["S"][0]
    return [{**who, "backend": k, **{x: r.metrics[x] for x in same5a.KEEP}, **same5a.against(c, r), "bits_of_s": same5a.against(s, r)["same_bits"], "digest": base.digest(r.log), **count.sums(len(r.log))} for k, (r, count) in runs.items()]


# --------------------------------------------------------------------------------------------------------------------------- whole laps
def laps_task(task) -> list[dict]:
    from pilot import runner

    seed, name = task
    names, out = [n for n, sc in base.scenarios().items() if sc["track"] == name], []
    track = base.tracks_of(names[:1], "rust")[name]
    made = {k: V.make(k, track.cfg, seed, None if seed is None else "numpy") for k in LETTERS}
    for n in names:
        runs = {}
        for k, c in made.items():
            with Counting() as count:
                runs[k] = base.one(runner.run, track, c, base.scenarios()[n])[0], count
            V.check(k, c, None if seed is None else "numpy")
        out += rows_of(runs, policy="none" if seed is None else seed, by="none" if seed is None else "numpy", scenario=n)
    return out


def part_laps(a):
    tasks = [(s, t) for s in (None, *same5a.SEEDS) for t in base.C["tracks"]]
    return "driving_laps", [r for x in same5a.spread(laps_task, tasks[:: 7 if a.few else 1], a.workers, "laps") for r in x], ["policy", "scenario", "backend"]


def phase1_task(jobs) -> list[dict]:
    """Some of the 352 laps of ``pilot.baseline``, with its start states and disturbances."""
    from pilot import baseline, runner

    out = []
    for tname, arm, (a_lat, mu, i), perturbed in jobs:
        seed, tk, runs = arm.partition(":")[2], baseline.tracks(tname), {}
        for k in LETTERS:
            with Counting() as count:
                runs[k] = runner.run(tk, V.make(k, tk.cfg, int(seed) if seed else None, "numpy" if seed else None), a_lat, mu, runner.standard_starts(tk)[i], **(baseline.PERTURBED if perturbed else {})), count
        out += rows_of(runs, by="numpy" if seed else "none", controller=arm, track=tname, a_lat=a_lat, mu_scale=mu, start=i, perturbed=perturbed)
    return out


def part_phase1(a):
    from pilot import baseline

    jobs = baseline.jobs(not a.few)
    assert a.few or len(jobs) == 352
    tasks = [x[i: i + 6] for t in dict.fromkeys(j[0] for j in jobs) for x in [[j for j in jobs if j[0] == t]] for i in range(0, len(x), 6)]
    return "driving_phase1", [r for x in same5a.spread(phase1_task, tasks, a.workers, "phase1") for r in x], ["by", "controller", "track", "a_lat", "mu_scale", "start", "perturbed", "backend"]


# --------------------------------------------------------------------------------------------------------------------------- hard cases
def recorded_task(rows) -> list[dict]:
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    seed = rows[0]["controller"].partition(":")[2]
    drivers, out = {k: points.Driver(k, int(seed) if seed else None, "numpy") for k in LETTERS}, []
    for row in rows:
        s = setup_of(row)
        track, runs, verdicts = same5a.on_rust(track_of(s)), {}, {}
        for k, d in drivers.items():
            with Counting() as count:
                res, pushes = d.drive(s, track)
            runs[k], verdicts[k] = (res, count), same5a.judged(row, s, track, res, pushes)
            V.check(k, d.made, "numpy")
        for r in rows_of(runs, case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], by="numpy" if seed else "none", mu_scale=row["mu_scale"], saved_failure=row["failure"] or ""):
            out.append({**r, **verdicts[r["backend"]]})
    return out


def part_recorded(a):
    d = same5a.recorded_rows()
    want = same5a.S["recorded"]
    assert d.set.value_counts().to_dict() == {k: want[k] for k in ("failed", "close")} and len(d) == V.C["same_driving"]["recorded"]
    tasks, (i, n) = same5a.recorded_tasks(d), map(int, a.shard.split("/"))
    tasks = tasks[:: len(tasks) // 12] if a.few else tasks[len(tasks) * i // n: len(tasks) * (i + 1) // n]  # neighbours share tracks
    return f"driving_recorded{f'_{i}of{n}' if n > 1 else ''}", [r for x in same5a.spread(recorded_task, tasks, a.workers, f"recorded {a.shard}") for r in x], ["case", "backend"]


def part_join(a):
    files = sorted(pathlib.Path(a.out).glob("driving_recorded_*of*.csv.xz"))
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in files])
    assert len(d) == len(LETTERS) * V.C["same_driving"]["recorded"] and not d.duplicated(["case", "backend"]).any(), (len(d), [f.name for f in files])
    return "driving_recorded", d.to_dict("records"), ["case", "backend"]


PARTS = {"laps": part_laps, "phase1": part_phase1, "recorded": part_recorded, "join": part_join}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parts", nargs="+", choices=PARTS)
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5c"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", default="0/1", help="for the part recorded: which part of how many")
    ap.add_argument("--few", action="store_true", help="a small sample of each part, to try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in a.parts:
        name, rows, by = PARTS[p](a)
        d = pd.DataFrame(rows).sort_values(by, key=lambda c: c.astype(str))
        d.to_csv(out / f"{name}.csv{'.xz' * (p in ('recorded', 'join'))}", index=False, float_format="%.6g")
        g = d.groupby("backend")
        print(f"{name}: {len(d)} rows\n", g.agg(runs=("steps", "size"), steps=("steps", "sum"), accepted=("accepted", "sum"), iterations=("iterations", "sum"), solver_failures=("solver_failures", "sum"), safe=("safe", "sum"), steer_off=("steer_off", "max"), position_off=("position_off", "max"),
                                                 end_t_off=("end_t_off", "max"), bits_of_c=("same_bits", "sum"), bits_of_s=("bits_of_s", "sum")).to_string(), flush=True)


if __name__ == "__main__":
    main()
