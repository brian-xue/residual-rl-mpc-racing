"""Is it the same driving? The comparisons of docs/phase5a.md. Plan and criteria: configs/phase5a.yaml.

    PYTHONPATH=. uv run python results/phase5a/same.py --out runs/phase5a                     # everything, about 25 minutes with 8 processes
    PYTHONPATH=. uv run python results/phase5a/same.py laps walls --out runs/phase5a          # parts: laps walls phase1 recorded

Nothing is timed here, so several processes work at once. Never run it while measure.py runs.

laps: the twelve laps of the performance baseline, without the residual and with each policy. Every variant gets new tracks, so that wall distances are really
computed when the variant says so. walls: these distances on every track of the comparison, asked for before and in the first control step. phase1: the 352 laps
of pilot.baseline against the original experiment's own program. recorded: the hard cases of Phase II's final evaluation, driven again.

Everything is compared with the variant "original": the frozen SlipMPC and Stable-Baselines3.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "performance")]
import bench as base  # noqa: E402, the laps and the digest of the performance baseline
import variants as V  # noqa: E402

S = V.C["same_driving"]
SEEDS = (0, 1, 2)
KEEP = ("outcome", "safe", "lap_time", "solver_failures", "max_ey", "beta_max")


# -------------------------------------------------------------------------------------------------------------------- comparing
class Both:
    """In the place of the policy's model: Stable-Baselines3 drives, and the exported policy is asked about the same observation."""

    def __init__(self, model, other):
        self.model, self.other, self.n, self.off = model, other, 0, np.zeros(2)

    def predict(self, obs, **k):
        out = self.model.predict(obs, **k)
        self.n += 1
        self.off = np.maximum(self.off, np.abs(out[0] - self.other.predict(obs)[0]))
        return out


class Noisy:
    """Stable-Baselines3 with a rounding error more: every output changed at random by up to ``noise``."""

    def __init__(self, model, seed):
        self.model, self.rng = model, np.random.default_rng(seed)

    def predict(self, obs, **k):
        a, state = self.model.predict(obs, **k)
        return (a + self.rng.uniform(-S["noise"], S["noise"], a.shape).astype(np.float32)).astype(np.float32), state


@functools.lru_cache(maxsize=None)
def exported(seed: int):
    from pilot import checkpoints, policy

    return policy.load(checkpoints.find(seed, backend="numpy"))


def against(a, b) -> dict:
    """How far run ``b`` is from run ``a``: to the last bit, and the largest differences at the same control step."""
    n = min(len(a.log), len(b.log))
    off = lambda c: float(np.abs(a.log[c].to_numpy(float)[:n] - b.log[c].to_numpy(float)[:n]).max()) if c in a.log and n else 0.0  # noqa: E731
    d = np.hypot(a.log.x.to_numpy()[:n] - b.log.x.to_numpy()[:n], a.log.y.to_numpy()[:n] - b.log.y.to_numpy()[:n])
    return dict(same_bits=base.digest(a.log) == base.digest(b.log) and a.end == b.end, steps=len(b.log), steps_original=len(a.log), steer_off=off("delta_cmd"), accel_off=off("accel_cmd"), residual_off=off("delta_res"),
                v_off=off("v"), e_y_off=off("e_y"), position_off=float(d.max()) if n else 0.0, end_t_off=abs(a.end["t"] - b.end["t"]))


# ------------------------------------------------------------------------------------------------------------------------- laps
def laps_task(task) -> list[dict]:
    """One policy (or none) on one track: every variant on a track of its own, its three laps one after the other."""
    seed, name = task
    from pilot import runner

    names, out, first = [n for n, sc in base.scenarios().items() if sc["track"] == name], [], {}
    for v in ["original", "fast", *(["wall", "default", "numpy", "all"] if seed is not None else [])]:
        track = base.tracks_of(names[:1], "rust")[name]
        c = V.make(v, track.cfg, None if seed is None else V.file_of(v, seed))
        both = None
        if v == "default":  # the variant that drives if nobody chooses. Its own model still drives
            both = c.policy.model = Both(c.policy.model, exported(seed))
        for n in names:
            r = base.one(runner.run, track, c, base.scenarios()[n])[0]
            first.setdefault(n, r)
            out.append(dict(policy="none" if seed is None else seed, scenario=n, variant=v, digest=base.digest(r.log), **{k: r.metrics[k] for k in KEEP}, **against(first[n], r)))
        if both:
            out[-1].update(observations=both.n, action_off=both.off[0], action_off_accel=both.off[1])
            c.policy.model = both.model
        V.check(v, c)
    return out


# ------------------------------------------------------------------------------------------------------------------------ walls
def walls_task(track_setup) -> dict:
    """The wall distances on a new track, asked for by ``prepare`` and by the first control step."""
    from pilot import runner
    from pilot.closedloop import Track
    from pilot.session.setup import Setup, config_of

    cfg = {**config_of(Setup(**track_setup, plan="v12_a4_b4" if track_setup["line"] != "L0" else "v8.4_a4_b4", controller="slip-mpc")), "kernel": "rust"}
    tables = []
    for v in ("original", "wall"):
        track = Track(cfg)
        c, steps = V.make(v, cfg, V.file_of(v)), []
        act = c.act
        c.act = lambda obs: steps.append(getattr(track, "_wall_side", None) is not None) or act(obs)  # noqa: B023
        runner.run(track, c, 8.0, 1.0, 0.0, duration=0.1)
        assert steps[0] == (v == "wall")  # there before the first step, or not
        tables.append(np.concatenate(track._wall_side))
    return dict(**track_setup, points=len(tables[0]) // 3, same_bits=bool(np.array_equal(*tables)))


# --------------------------------------------------------------------------------------------------------------------- recorded
def recorded_rows() -> pd.DataFrame:
    """Every failed run of Phase II's final evaluation, and the safe ones that came close to failing. In the form of ``pilot.session.cases.table``."""
    from pilot import families, final
    from pilot.session import cases

    lim, out = S["recorded"]["close_if"], []
    for line in final.LINES:
        for kind in cases.KINDS:
            d = pd.read_csv(cases.RESULTS / line / f"{kind}.csv.gz", low_memory=False)
            near = d.failure.isna() & d.safe.astype(bool) & ((d.max_ey > lim["max_ey_above_m"]) | (d.beta_max > lim["or_beta_above_rad"]) | ((d.wall_min < lim["or_wall_below_m"]) if "wall_min" in d else False))
            d["set"] = np.where(d.failure.notna(), "failed", np.where(near, "close", ""))
            if kind == "pushes":
                d = d.rename(columns={"kind": "push"}).assign(progress_m=d.fail_m)
            d = d.assign(case=[f"{line}-{kind}-{i}" for i in d.index], line=line, kind=kind, plan=d.plan.map(lambda p: families.split(p)[1]))
            out.append(d[d.set != ""])
    return pd.concat(out, ignore_index=True)


@functools.lru_cache(maxsize=32)
def _rust(track_id: int):
    return {}


def on_rust(track):
    """The same track, driven by the Rust plant: the same laps to the last bit (pilot.kernel_check), and faster."""
    keep = _rust(id(track))
    if "track" not in keep:
        t = copy.copy(track)
        t.cfg = {**track.cfg, "kernel": "rust"}
        keep.update(track=t, of=track)  # ``of``: as long as it is kept, its id belongs to it
    return keep["track"]


class Driver:
    """One variant with one policy: makes its controllers, and keeps the undisturbed runs that pushed ones are compared with."""

    def __init__(self, variant, seed, salt):
        self.variant, self.seed, self.salt, self.twins, self.n, self.off = variant, seed, salt, {}, 0, np.zeros(2)

    def controller(self, cfg):
        v = "fast" if self.variant == "noise" else self.variant
        c = V.make(v, cfg, None if self.seed is None else V.file_of(v, self.seed))
        if self.seed is not None and self.variant == "noise":
            c.policy.model = Noisy(c.policy.model, self.salt)
        if self.seed is not None and self.variant == "fast":
            c.policy.model = self.both = Both(c.policy.model, exported(self.seed))
        return c

    def run(self, s, track, duration, disturb=None, stop=None):
        from pilot import bench, runner
        from pilot.session.setup import start_of

        c = self.controller(track.cfg)
        r = runner.run(track, c, s.a_lat if s.a_lat is not None else bench.requested(track), s.mu_scale, start_of(s, track), s.ey0, s.epsi0, s.dv0, s.goal_m, duration, disturb, stop)
        if self.seed is not None and self.variant == "fast":
            self.n, self.off = self.n + self.both.n, np.maximum(self.off, self.both.off)
        return r

    def drive(self, s, track):
        """As ``pilot.session.Session`` drives a setup, without looking at it on the way. Returns (result, its pushes)."""
        from pilot.disturb import _BackToNormal
        from pilot.session.push import Pushes

        pushes, stop = Pushes(s.pushes, ()), None
        if s.until_normal:
            t = dataclasses.replace(s, pushes=(), until_normal=False, duration=s.duration + 1.0)
            if t not in self.twins:
                self.twins = {t: self.run(t, track, t.duration)}  # the next pushes are at the same place, or never come back to this one
            stop = _BackToNormal(self.twins[t].log, pushes.own[0][1])
        return self.run(s, track, s.duration, (lambda sim: pushes(sim, sim.n_ctrl)) if pushes else None, stop), pushes


def judged(row: dict, s, track, res, pushes) -> dict:
    """Outcome and verdict as the study's own programs give them."""
    from pilot import bench
    from pilot.session import cases

    if row["kind"] == "pushes":
        x = cases._pushed_row(row, SimpleNamespace(setup=s, track=track, pushes=pushes, result=lambda: res))
    else:
        x = bench._row({}, res, track, cases._on(row, "gates"))
    return dict(failure=x["failure"] or "", safe=bool(x["safe"]), outcome=res.end["outcome"] or "running", solver_failures=res.metrics["solver_failures"], lap_time=res.metrics["lap_time"], max_ey=res.metrics["max_ey"], time_s=res.end["t"])


def recorded_task(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Runs with the same track, line, plan, friction and controller, those at one place next to each other."""
    from pilot.session.cases import setup_of
    from pilot.session.setup import track_of

    warnings.simplefilter("ignore")
    seed = rows[0]["controller"].partition(":")[2]
    seed = int(seed) if seed else None
    drivers = {v: Driver(v, seed, zlib.crc32(rows[0]["case"].encode())) for v in (S["recorded"]["variants"] if seed is not None else ("original", "fast"))}
    out = []
    for row in rows:
        s = setup_of(row)
        track = on_rust(track_of(s))
        first = None
        for v, d in drivers.items():
            res, pushes = d.drive(s, track)
            first = first or res
            out.append(dict(case=row["case"], set=row["set"], kind=row["kind"], controller=row["controller"], variant=v, saved_failure=row["failure"] or "", **judged(row, s, track, res, pushes), **against(first, res)))
    return out, [dict(policy=seed, observations=drivers["fast"].n, action_off=drivers["fast"].off[0], action_off_accel=drivers["fast"].off[1])] if seed is not None else []


def recorded_tasks(d: pd.DataFrame, size=24) -> list[list[dict]]:
    by = ["line", "track", "direction", "plan", "controller", "mu_scale"]
    d = d.astype(object).where(d.notna(), None).sort_values([*by, "corner", "place"], na_position="first")
    tasks = []
    for _, g in d.groupby(by, sort=False):
        rows = g.to_dict("records")
        while rows:
            n = min(size, len(rows))
            while n < len(rows) and rows[n]["corner"] is not None and (rows[n]["corner"], rows[n]["place"]) == (rows[n - 1]["corner"], rows[n - 1]["place"]):
                n += 1  # what is at one place stays together: its undisturbed run is driven once
            tasks.append(rows[:n])
            rows = rows[n:]
    return sorted(tasks, key=lambda t: (t[0]["track"], t[0]["direction"], t[0]["line"]))


# --------------------------------------------------------------------------------------------------------------------- the parts
def spread(fn, tasks, workers, label) -> list:
    t0, out = time.time(), []
    with ProcessPoolExecutor(workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(fn, t) for t in tasks]), 1):
            out.append(f.result())
            if i % max(len(tasks) // 20, 1) == 0:
                print(f"{label}: {i} of {len(tasks)}, {time.time() - t0:.0f} s", flush=True)
    return out


def part_laps(workers, few=False):
    tasks = [(seed, t) for seed in (None, *SEEDS) for t in base.C["tracks"]]
    d = pd.DataFrame([r for x in spread(laps_task, tasks[:: 5 if few else 1], workers, "laps") for r in x])
    yield "same_laps", d.sort_values(["policy", "scenario", "variant"], key=lambda c: c.astype(str))


def part_walls(workers, few=False):
    from pilot.session.setup import lines_of

    d = recorded_rows()[["track", "direction", "line"]].drop_duplicates().to_dict("records")
    d += [dict(track=t, direction="forward", line="L0") for t in base.C["tracks"]]
    d = [x for x in {json.dumps(x): x for x in d}.values() if x["line"] in lines_of(x["track"])]
    yield "same_walls", pd.DataFrame(spread(walls_task, d[:3] if few else d, workers, "walls")).sort_values(["track", "direction", "line"])


def part_phase1(workers, few=False):
    from pilot import baseline
    from pilot.control import BACKENDS

    rows, ref = [], pd.read_csv(baseline.DIR / "reference_laps.csv")
    for b in BACKENDS["mpc"]:
        res = baseline.drive(baseline.jobs(not few), workers, b)
        n, bad, off = baseline.compare_saved(pd.DataFrame([r for r, _ in res]), ref)
        rows.append(dict(mpc=b, laps=len(res), largest_difference=max(v for _, d in res for v in d.values()), saved_laps=n, other_outcomes=bad, largest_difference_from_saved=off))
        print(rows[-1], flush=True)
    yield "same_phase1", pd.DataFrame(rows)


def part_recorded(workers, few=False):
    d = recorded_rows()
    want = {k: S["recorded"][k] for k in ("failed", "close")}
    assert d.set.value_counts().to_dict() == want, d.set.value_counts()
    tasks = recorded_tasks(d)
    res = spread(recorded_task, tasks[:: len(tasks) // 12] if few else tasks, workers, "recorded")
    yield "same_recorded", pd.DataFrame([r for x, _ in res for r in x]).sort_values(["case", "variant"])
    a = pd.DataFrame([r for _, x in res for r in x])
    yield "same_actions", a.groupby("policy", as_index=False).agg(observations=("observations", "sum"), action_off=("action_off", "max"), action_off_accel=("action_off_accel", "max"))


PARTS = {"laps": part_laps, "walls": part_walls, "phase1": part_phase1, "recorded": part_recorded}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parts", nargs="*", help=f"some of: {' '.join(PARTS)} (default: all)")
    ap.add_argument("--out", default=str(V.ROOT / "runs/phase5a"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--few", action="store_true", help="a small sample of each part, to try it")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in a.parts or PARTS:
        for name, d in PARTS[p](a.workers, a.few):
            big = len(d) > 5000
            d.to_csv(out / f"{name}.csv{'.gz' * big}", index=False, float_format="%.6g", **(dict(compression=dict(method="gzip", mtime=0)) if big else {}))
            print(f"{name}: {len(d)} rows", flush=True)


if __name__ == "__main__":
    main()
