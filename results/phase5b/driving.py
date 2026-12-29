"""Levels 2 and 3 of Phase V-B: is it the same driving? (docs/phase5b.md). Plan and criteria: configs/phase5b.yaml, "same_driving".

    PYTHONPATH=. uv run python results/phase5b/driving.py laps --out runs/phase5b          # the twelve laps, about a minute
    PYTHONPATH=. uv run python results/phase5b/driving.py phase1 --out runs/phase5b        # the 352 laps of Phase I, about three minutes
    PYTHONPATH=. uv run python results/phase5b/driving.py recorded --out runs/phase5b      # the 6,814 hard cases with both policy backends, about half an hour. --policy sb3 or numpy: one of them

Every run is driven by A and by B, C and D with the same policy backend, and compared with A: at every control step, and how it ended. Nothing is timed here,
so several processes work at once. Never run it while timing.py runs.

What is compared, and how the hard cases are driven and judged, are the functions of Phase V-A's comparison (results/phase5a/same.py), unchanged.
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
import replay  # noqa: E402

same5a, base = replay.same5a, replay.base
LETTERS, POLICIES = tuple(V.BACKENDS), tuple(V.C["same_driving"]["policies"])


class Counting:
    """While it is open, the solvers note what they did in every control step: (what the attempt without limits said or -1, OSQP's iterations or 0, polished)."""

    def __enter__(self):
        import osqp

        from pilot import fastmpc, optin

        self.seen, asked = [], []
        self.saved = [(c, "solve", c.solve) for c in (osqp.OSQP, fastmpc.FastSlipMPC, optin.OptInSlipMPC)]

        def native(solver, *a, _real=osqp.OSQP.solve, **k):
            r = _real(solver, *a, **k)
            asked.append((r.info.iter, r.info.status_polish))
            return r

        def step(cls):
            def solve(mpc, *a, _real=cls.solve, **k):
                asked.clear()
                r = _real(mpc, *a, **k)
                if type(mpc).solve is solve:  # not when the opt-in class hands a step over to the class before it
                    self.seen.append((getattr(mpc, "code", -1), *(asked[-1] if asked else (0, 0))))
                return r
            return solve

        osqp.OSQP.solve = native
        for c in (fastmpc.FastSlipMPC, optin.OptInSlipMPC):
            c.solve = step(c)
        return self

    def __exit__(self, *_):
        for c, name, f in self.saved:
            setattr(c, name, f)

    def steps(self, n: int) -> np.ndarray:
        """The last ``n`` control steps: before them a run may have driven another one, to be compared with."""
        x = np.array(self.seen[len(self.seen) - n:], int).reshape(-1, 3)
        assert len(x) == n, (len(x), n)
        return x

    def sums(self, n: int) -> dict:
        x = self.steps(n)
        osqp_ = x[x[:, 1] > 0]
        return dict(accepted=int((x[:, 0] == 0).sum()), solves=len(osqp_), iterations=int(osqp_[:, 1].sum()), iterations_max=int(osqp_[:, 1].max(initial=0)), unpolished=int((osqp_[:, 2] != 1).sum()))


def laps_task(task) -> list[dict]:
    """One track with one policy, or without: its three laps, driven by all four with the same controller objects one after the other."""
    seed, policy, name = task
    from pilot import runner

    names, out, first = [n for n, sc in base.scenarios().items() if sc["track"] == name], [], {}
    track = base.tracks_of(names[:1], "rust")[name]
    for v in LETTERS:
        c = V.make(v, track.cfg, seed, policy)
        for n in names:
            with Counting() as count:
                r = base.one(runner.run, track, c, base.scenarios()[n])[0]
            first.setdefault(n, r)
            out.append(dict(policy="none" if seed is None else seed, by=policy or "none", scenario=n, backend=v, digest=base.digest(r.log), **{k: r.metrics[k] for k in same5a.KEEP}, **same5a.against(first[n], r), **count.sums(len(r.log))))
        V.check(v, c, policy)
    return out


def part_laps(a):
    tasks = [(None, None, t) for t in base.C["tracks"]] + [(s, p, t) for s in same5a.SEEDS for p in POLICIES for t in base.C["tracks"]]
    d = pd.DataFrame([r for x in same5a.spread(laps_task, tasks[:: 7 if a.few else 1], a.workers, "laps") for r in x])
    yield "driving_laps", d.sort_values(["policy", "by", "scenario", "backend"], key=lambda c: c.astype(str))


def phase1_task(task) -> list[dict]:
    """Some of the 352 laps of Phase I. A with Stable-Baselines3 is compared with the original experiment's own program, as in ``pilot.baseline check``, and
    everybody with A. ``original_off`` is 0 if A is that program to the last bit: then every difference from A is one from the original."""
    from pilot import baseline
    from pilot.runner import standard_starts

    out, laps, real = [], [], baseline.run
    baseline.run = lambda *a, **k: laps.append(real(*a, **k)) or laps[-1]  # ``pair`` drives the lap itself and gives only its summary
    try:
        for policy, job in task:
            tname, arm, (a_lat, mu, i), perturbed = job
            seed, tk, first = arm.partition(":")[2], baseline.tracks(tname), None
            for v in LETTERS:
                with Counting() as count:
                    if policy == "sb3" and v == "A":
                        off = dict(original_off=max(baseline.pair(job, mpc_backend=V.BACKENDS[v])[1].values()))
                    else:
                        baseline.run(tk, V.make(v, tk.cfg, int(seed) if seed else None, policy if seed else None), a_lat, mu, standard_starts(tk)[i], **(baseline.PERTURBED if perturbed else {}))
                        off = {}
                r = laps.pop()
                first = first or r
                out.append(dict(by=policy if seed else "none", backend=v, controller=arm, track=tname, a_lat=a_lat, mu_scale=mu, start=i, perturbed=perturbed, **{k: r.metrics[k] for k in same5a.KEEP}, **same5a.against(first, r), **off, **count.sums(len(r.log))))
    finally:
        baseline.run = real
    return out


def part_phase1(a):
    from pilot import baseline

    jobs = baseline.jobs(not a.few)
    assert a.few or len(jobs) == 352
    todo = [(p, j) for p in POLICIES for j in jobs if p == "sb3" or ":" in j[1]]  # without the residual there is nothing for the policy backend to change
    tasks = [x[i: i + 6] for t in dict.fromkeys(j[0] for j in jobs) for x in [[y for y in todo if y[1][0] == t]] for i in range(0, len(x), 6)]
    d = pd.DataFrame([r for x in same5a.spread(phase1_task, tasks, a.workers, "phase1") for r in x])
    yield "driving_phase1", d.sort_values(["by", "controller", "track", "a_lat", "mu_scale", "start", "perturbed", "backend"])


def recorded_task(task) -> list[dict]:
    """Hard cases at one place, all four backends with one policy backend."""
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    policy, rows = task
    seed = rows[0]["controller"].partition(":")[2]
    drivers, out = {v: replay.Driver(v, int(seed) if seed else None, policy) for v in LETTERS}, []
    for row in rows:
        s = setup_of(row)
        track, first = same5a.on_rust(track_of(s)), None
        for v, d in drivers.items():
            with Counting() as count:
                res, pushes = d.drive(s, track)
            first = first or res
            out.append(dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], by=policy if seed else "none", mu_scale=row["mu_scale"], backend=v, saved_failure=row["failure"] or "",
                            **same5a.judged(row, s, track, res, pushes), **same5a.against(first, res), **count.sums(len(res.log))))
        V.check(v, d.made, policy if seed else None)
    return out


def part_recorded(a):
    d = same5a.recorded_rows()
    want = same5a.S["recorded"]
    assert d.set.value_counts().to_dict() == {k: want[k] for k in ("failed", "close")} and len(d) == V.C["same_driving"]["recorded"]
    for p in [a.policy] if a.policy else POLICIES:
        tasks = [(p, t) for t in same5a.recorded_tasks(d if p == POLICIES[0] else d[d.controller.str.contains(":")])]  # without the residual there is nothing for the policy backend to change
        res = same5a.spread(recorded_task, tasks[:: len(tasks) // 12] if a.few else tasks, a.workers, f"recorded, {p}")
        yield f"driving_recorded_{p}", pd.DataFrame([r for x in res for r in x]).sort_values(["case", "backend"])


PARTS = {"laps": part_laps, "phase1": part_phase1, "recorded": part_recorded}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parts", nargs="*", help=f"some of: {' '.join(PARTS)} (default: all)")
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5b"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--policy", choices=POLICIES, help="only this policy backend, for the part recorded")
    ap.add_argument("--few", action="store_true", help="a small sample of each part, to try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in a.parts or PARTS:
        for name, d in PARTS[p](a):
            d.to_csv(out / f"{name}.csv{'.xz' * (len(d) > 5000)}", index=False, float_format="%.6g")
            print(f"{name}: {len(d)} rows", flush=True)


if __name__ == "__main__":
    main()
