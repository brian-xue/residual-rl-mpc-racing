"""Phase II benchmark: fixed scenarios, timed flying laps and disturbed starts (docs/phase2_benchmark.md).

    uv run python -m pilot.bench scenarios                          # write benchmarks/phase2_v2/ (once; refuses to change it)
    uv run python -m pilot.bench run --kinds laps stints --plans v8.4_a4_b4 v10_a4_b4 --out runs/bench
    uv run python -m pilot.bench report runs/bench --ref v8.4_a4_b4
    uv run python -m pilot.bench check                              # exit checks of step 0 (Phase I settings)
    uv run python -m pilot.bench select runs/bench --stage dev       # selection rules of step 1B; its saved output is the shortlist

Four kinds of run, all with ``pilot.runner.run`` and the controllers of ``pilot.control``:

    laps       one lap from three fixed positions                 safety, regression against Phase I
    p2         3 s after a disturbed start                         disturbance rejection
    recovery   a whole lap after a disturbed start, and its twin   time lost, time to recover
    stints     a warm-up lap and five timed laps in one run        pace and consistency
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from . import telemetry  # noqa: E402
from .checkpoints import CheckpointError, find, identify, manifest, sha256  # noqa: E402
from .closedloop import ROOT, Track  # noqa: E402
from .control import Command, Observation, ReferenceData, make_controller  # noqa: E402
from .diagnostics import INPUTS, InputRecorder, input_ranges, sector_profile, training_inputs  # noqa: E402
from .runner import load_config, run, standard_starts  # noqa: E402
from .sim import NOMINAL_PARAMS  # noqa: E402
from .trim import trim_state  # noqa: E402

CONFIG = ROOT / "configs/phase2.yaml"
DIR = ROOT / "benchmarks/phase2_v2"
V1 = ROOT / "benchmarks/phase2"  # the raw draws come from here
KINDS = ("laps", "p2", "recovery", "stints")
TABLES = (*KINDS, "sectors", "profile", "inputs")
FROZEN = ("pilot/bench.py", "pilot/score.py", "pilot/diagnostics.py", "pilot/line.py", "pilot/closedloop.py", "pilot/control.py", "pilot/runner.py", "pilot/mpc.py", "pilot/reference.py",
          "pilot/residual_env.py", "pilot/tires.py", "pilot/trim.py", "pilot_core/src/kernel.rs", "uv.lock")
_C: dict = {}


def spec() -> dict:
    if "spec" not in _C:
        _C["spec"] = yaml.safe_load(CONFIG.read_text())
    return _C["spec"]


# ------------------------------------------------------------------------------------------------ plans and tracks
def plans() -> dict:
    """{name: limits}; the Phase I plan is the first."""
    p = spec()["plans"]
    return {f"v{v:g}_a{a:.3g}_b{b:.3g}": dict(v_cap=v, a_acc=a, a_dec=b) for v in p["v_cap"] for a in p["a_acc"] for b in p["a_dec"]}


def add_plans(extra: dict, **cfg):
    """More plans for ``simulate`` in this process: {name: limits}. The grid of the benchmark and its scenarios stay as they are.
    ``cfg``: further settings of these plans, e.g. start=dict(beyond_grip="nearest")."""
    if clash := set(extra) & set(plans()):
        raise ValueError(f"already in the grid: {sorted(clash)}")
    _C.setdefault("extra_plans", {}).update(extra)
    _C["extra_cfg"] = cfg


def limits_of(plan: str) -> dict:
    return {**_C.get("extra_plans", {}), **plans()}[plan]


def reference_plan() -> str:
    return next(iter(plans()))


def bench_track(name: str, direction="forward", line_file=None) -> Track:
    """A Track with the Phase I settings, cached per process."""
    key = (name, direction, line_file)
    if key not in _C:
        cfg = load_config(ROOT / spec()["base"], track=name)
        cfg["reference"] = {**cfg["reference"], "direction": direction, **({"line_file": line_file} if line_file else {})}
        _C[key] = Track(cfg)
        _C[key].wall_side_clearance()
    return _C[key]


def with_plan(track: Track, limits: dict) -> Track:
    """The same line, walls and simulator pool with other speed-plan limits. Nothing else in the config changes."""
    t = copy.copy(track)
    t.cfg = {**track.cfg, "speed_plan": {**track.cfg["speed_plan"], **limits}}
    t._plans = {}
    return t


def planned_track(name: str, plan: str, direction="forward") -> Track:
    """The track with one plan, from the grid or added, cached per process."""
    key = ("plan", name, direction, plan)
    if key not in _C:
        _C[key] = with_plan(bench_track(name, direction), limits_of(plan))
        if plan not in plans():
            _C[key].cfg.update(_C["extra_cfg"])
    return _C[key]


def requested(track: Track) -> float:
    """The lateral level given to ``pilot.runner.run``: high enough that the plan's own cap is what is driven."""
    return max(float(spec()["a_lat"]), track.cfg["speed_plan"]["a_lat_cap"])


def all_plans(track: Track) -> dict:
    """{plan name: the track with that plan}, made once per track: computing a speed profile takes longer than a short run."""
    if not hasattr(track, "_all_plans"):
        track._all_plans = {name: with_plan(track, p) for name, p in plans().items()}
    return track._all_plans


def speeds(track: Track):
    """(v, a) of the plan that is driven, at every point of the line."""
    sp_ = track.cfg["speed_plan"]
    v = track.plan(sp_["a_lat_cap"], None, sp_["friction_ellipse"])
    return v, v * np.gradient(v, track.ref.ds)


# ------------------------------------------------------------------------------------------------ scenarios
def make_starts(track: Track) -> pd.DataFrame:
    """Map positions of the Phase I standard starts. The speed there depends on the plan, the place does not."""
    rows = []
    for k, s in enumerate(standard_starts(track)):
        x, y, psi = track.ref.pose_at(s)
        rows.append(dict(start=k, s=s, x=x, y=y, psi=psi))
    return pd.DataFrame(rows)


def make_gates(track: Track, start_s: float) -> pd.DataFrame:
    """Start/finish and both ends of every corner, in driving order from the start: name of the sector that BEGINS there."""
    ref, sp_, c = track.ref, track.cfg["speed_plan"], spec()["sectors"]
    corner = np.abs(ref.kappa) > sp_["a_lat_cap"] / sp_["v_cap"] ** 2
    i0 = int(ref.idx(start_s))
    m = np.roll(corner, -i0)
    m[0] = m[-1] = False  # the start lies on a straight
    e = np.flatnonzero(np.diff(m.astype(int)))
    ends = [[a + 1, b + 1] for a, b in zip(e[::2], e[1::2])]
    out = []
    for a, b in ends:
        if out and (a - out[-1][1]) * ref.ds < c["merge_gap_m"]:
            out[-1][1] = b
        else:
            out.append([a, b])
    out = [z for z in out if (z[1] - z[0]) * ref.ds >= c["min_length_m"]]
    pts = [(0, "S1")] + [(j, n) for k, (a, b) in enumerate(out) for j, n in ((a, f"C{k + 1}"), (b, f"S{k + 2}"))]
    i = (np.array([p[0] for p in pts]) + i0) % ref.n
    return pd.DataFrame(dict(gate=range(len(pts)), sector=[p[1] for p in pts], s=ref.s[i], x=ref.x[i], y=ref.y[i], psi=ref.psi[i]))


def draw_starts(track: Track, seed: str, mus, accept=None) -> tuple[pd.DataFrame, dict]:
    """P2 disturbances, one per entry of ``mus``. A draw is replaced if the start is off track, near a wall, needs too much grip on the fastest plan,
    or has no steady cornering state on ANY plan of the grid. No controller is involved, and none is dropped later."""
    c, ref = spec()["p2"], track.ref
    grid = [speeds(tk) for tk in all_plans(track).values()]
    v_max = np.max([v for v, _ in grid], axis=0)
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    o, rows, rejected = c["offsets"], [], dict(off_track=0, near_wall=0, grip=0, no_steady_state=0, failed_screen=0)
    at = lambda z, s: float(np.interp(s, np.r_[ref.s, ref.length], np.r_[z, z[0]]))  # noqa: E731
    while len(rows) < len(mus):
        mu, s = mus[len(rows)], round(float(rng.uniform(0, ref.length)), 3)
        ey, ep, dv = (float(np.round(rng.uniform(-1, 1) * m, 5)) for m in (o["e_y"], o["heading"], o["speed"]))
        i = int(ref.idx(s))
        x, y, p = ref.x[i] - ey * np.sin(ref.psi[i]), ref.y[i] + ey * np.cos(ref.psi[i]), ref.psi[i] + ep
        if track.geo.check(x, y, p, 0.0)[0]:
            rejected["off_track"] += 1
        elif track.geo.wall_clearance(x, y, p) < c["min_wall_clearance_m"]:
            rejected["near_wall"] += 1
        elif (v_max[i] + dv) ** 2 * abs(ref.kappa[i]) > c["max_grip_use"] * mu * NOMINAL_PARAMS["mu"] * 9.81:
            rejected["grip"] += 1
        else:
            try:
                for v, a in grid:
                    trim_state(max(at(v, s) + dv, 0.5), at(a, s), float(ref.kappa_at(s)), mu)
            except ValueError:
                rejected["no_steady_state"] += 1
                continue
            row = dict(draw=len(rows), mu_scale=mu, s=s, x=ref.x[i], y=ref.y[i], ey0=ey, epsi0=ep, dv0=dv)
            if accept is not None and not accept(row):
                rejected["failed_screen"] += 1
                continue
            rows.append(row)
    return pd.DataFrame(rows, columns=["draw", "mu_scale", "s", "x", "y", "ey0", "epsi0", "dv0"]), rejected


class _Constant:
    """Holds one command. Used by the fixed-action screen only."""

    name = "constant"

    def __init__(self, steer, accel):
        self.command = Command(float(steer), float(accel))

    def reset(self, *_):
        pass

    def act(self, _):
        return self.command


def failed_screen(track: Track, d, first_only=False) -> list[str]:
    """Plans on which every constant command of the screen ends at a wall. A finite set of actions: a draw that fails is
    hard, not proven unrecoverable, since a controller may change its command over time."""
    c, out = spec()["p2"]["screen"], []
    for name, tk in all_plans(track).items():
        hits = (run(tk, _Constant(st, a), spec()["a_lat"], d["mu_scale"], d["s"], ey0=d["ey0"], epsi0=d["epsi0"], dv0=d["dv0"], duration=c["duration_s"]).metrics["outcome"]
                == "wall_collision" for a in c["accel"] for st in c["steer"])
        if all(hits):
            out.append(name)
            if first_only:
                break
    return out


def make_draws(track: Track, name: str) -> tuple[pd.DataFrame, dict]:
    """Both P2 sets in one table. ``draw``: 0-99 are the raw draws, 100 + slot is the replacement of raw draw ``slot``."""
    n, mus = spec()["p2"]["draws_per_track"], spec()["mu_scale"]["main"]
    raw, r1 = draw_starts(track, f"phase2-p2-{name}", [mus[k % len(mus)] for k in range(n)])
    failed = [failed_screen(track, d) for d in raw.to_dict("records")]
    raw = raw.assign(slot=raw.draw, raw=True, screened=[not f for f in failed], replaces=-1, failed_screen=[" ".join(f) for f in failed])
    out = raw[~raw.screened]
    new, r2 = draw_starts(track, f"phase2-p2-screened-{name}", list(out.mu_scale), accept=lambda d: not failed_screen(track, d, first_only=True))
    slots = out.slot.to_numpy()
    new = new.assign(draw=n + slots, slot=slots, raw=False, screened=True, replaces=slots, failed_screen="")
    both = pd.concat([raw, new], ignore_index=True) if len(new) else raw
    ref = track.ref
    i = ref.idx(both.s.to_numpy())
    pose = zip(ref.x[i] - both.ey0 * np.sin(ref.psi[i]), ref.y[i] + both.ey0 * np.cos(ref.psi[i]), ref.psi[i] + both.epsi0)
    both["wall_m"] = [round(track.geo.wall_clearance(*p), 6) for p in pose]
    return both, dict(raw=r1, replacements=r2)


def _starts_of(name):
    tk = bench_track(name)
    starts = make_starts(tk)
    for p in plans().values():  # the standard starts must be drivable states on every plan too
        v, a = speeds(with_plan(tk, p))
        for s in starts.s:
            i = int(tk.ref.idx(s))
            for mu in spec()["mu_scale"]["main"] + spec()["mu_scale"]["stress"]:
                trim_state(float(v[i]), float(a[i]), float(tk.ref.kappa[i]), mu)
    return [d.assign(track=name) for d in (starts, make_gates(tk, float(starts.s[0])))]


def _draws_of(name):
    d, rejected = make_draws(bench_track(name), name)
    return d.assign(track=name), rejected


def write_scenarios(out=DIR, force=False):
    import datetime

    out = pathlib.Path(out)
    if (out / "manifest.json").exists() and not force:
        sys.exit(f"error: {out} exists. The scenarios are fixed; a new version needs its own folder (--out)")
    names = spec()["tracks"]["dev"] + spec()["tracks"]["val"]
    with ProcessPoolExecutor(8) as ex:
        draws = [ex.submit(_draws_of, n) for n in names]
        base = [ex.submit(_starts_of, n) for n in names]
        seeds = sorted(int(c.split(":")[1]) for c in spec()["controllers"] if ":" in c)
        roll = {s: [ex.submit(training_inputs, s, k) for k in range(8)] for s in seeds}
        res, base, inputs = [f.result() for f in draws], [f.result() for f in base], input_ranges({s: [f.result() for f in fs] for s, fs in roll.items()})
    out.mkdir(parents=True, exist_ok=True)
    tables = dict(starts=pd.concat([b[0] for b in base]), gates=pd.concat([b[1] for b in base]), p2_draws=pd.concat([r[0] for r in res]))
    for f, d in tables.items():
        d[["track", *[c for c in d if c != "track"]]].to_csv(out / f"{f}.csv", index=False, float_format="%.6f")
    inputs.to_csv(out / "policy_inputs.csv", index=False, float_format="%.6g")
    old = pd.read_csv(V1 / "p2_draws.csv")
    new = pd.read_csv(out / "p2_draws.csv")
    if not new[new.raw][list(old)].reset_index(drop=True).equals(old):
        sys.exit("error: the raw draws are not those of version 1")
    files = {f"{f}.csv": sha256(out / f"{f}.csv") for f in (*tables, "policy_inputs")}
    maps = pathlib.Path.home() / ".gymkhana/maps"
    m = dict(name="phase2", version=2, created=datetime.date.today().isoformat(), git=telemetry._git(), config="configs/phase2.yaml", settings=spec(),
             base_config=load_config(ROOT / spec()["base"]), plans=plans(),
             sha256={**files, "configs/phase2.yaml": sha256(CONFIG), spec()["base"]: sha256(ROOT / spec()["base"]),
                     **{f: sha256(ROOT / f) for f in FROZEN}},
             checkpoints=[{k: e[k] for k in ("seed", "asset", "sha256")} for e in manifest()["checkpoints"]],
             maps={t: {f.name: sha256(f) for f in sorted((maps / t).iterdir()) if f.is_file()} for t in names},
             versions=telemetry.versions(), p2_rejected={n: r[1] for n, r in zip(names, res)},
             final_tracks="not generated: starts, gates and draws of the final tracks come from the same code in step 5")
    (out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {out}: " + ", ".join(files))
    print(new.assign(replaced=new.replaces >= 0).groupby("track")[["raw", "screened", "replaced"]].sum().to_string())


def changed_code(folder=DIR) -> list[str]:
    """Frozen files that differ from the manifest. Written into every run.json."""
    m = json.loads((pathlib.Path(folder) / "manifest.json").read_text())
    return [f for f in (*FROZEN, "configs/phase2.yaml", spec()["base"]) if sha256(ROOT / f) != m["sha256"][f]]


def load_scenarios(folder=DIR) -> dict:
    """The saved scenarios. Refuses files that are not the ones in the manifest."""
    folder = pathlib.Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    for f in ("starts.csv", "gates.csv", "p2_draws.csv", "policy_inputs.csv"):
        if sha256(folder / f) != m["sha256"][f]:
            raise ValueError(f"{folder / f} does not match the manifest")
    if m["settings"] != spec():
        raise ValueError(f"{CONFIG.name} has changed since the scenarios were written")
    return {f: pd.read_csv(folder / f"{f}.csv") for f in ("starts", "gates", "p2_draws", "policy_inputs")}


def scenarios_of(track: str, direction="forward") -> dict:
    """Starts, gates and draws of one track. Reverse driving has its own, from the same rules applied to the reversed line."""
    if direction == "forward":
        sc = _C.setdefault("scenarios", None) or load_scenarios()
        _C["scenarios"] = sc
        return {k: d[d.track == track] for k, d in sc.items() if "track" in d}
    key = ("scenarios", track, direction)
    if key not in _C:
        tk = bench_track(track, direction)
        starts = make_starts(tk)
        _C[key] = dict(starts=starts, gates=make_gates(tk, float(starts.s[0])), p2_draws=make_draws(tk, f"{track}-{direction}")[0])
    return _C[key]


# ------------------------------------------------------------------------------------------------ timing
def crossing(log: pd.DataFrame, gate, target: float, window=4.0):
    """Time at which the car passes a gate: a fixed line on the map, at right angles to the direction ``gate.psi``.

    ``log``: samples every 50 ms with t, progress, x, y, v, yaw, slip. ``target``: progress [m] at which the gate is expected.
    Between the two samples around the gate, the distance to it is a cubic through both positions and speeds. None if the
    gate is not crossed in driving direction near ``target``."""
    i = np.flatnonzero(np.abs(log["progress"].to_numpy() - target) <= window)
    if len(i) < 2:
        return None
    w = log.iloc[i]
    c, s = np.cos(gate.psi), np.sin(gate.psi)
    d = ((w.x - gate.x) * c + (w.y - gate.y) * s).to_numpy()
    rate = (w.v * np.cos(w.yaw + w.slip - gate.psi)).to_numpy()
    k = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0) & (rate[:-1] > 0) & (np.diff(i) == 1))
    if not len(k):
        return None
    k = k[0]
    t = w.t.to_numpy()
    h, d0, d1, m0, m1 = t[k + 1] - t[k], d[k], d[k + 1], rate[k], rate[k + 1]
    f = lambda u: (2 * u**3 - 3 * u**2 + 1) * d0 + (u**3 - 2 * u**2 + u) * h * m0 + (3 * u**2 - 2 * u**3) * d1 + (u**3 - u**2) * h * m1  # noqa: E731
    return float(t[k] + h * (1.0 if d1 == 0 else brentq(f, 0.0, 1.0, xtol=1e-12)))


def samples(res) -> pd.DataFrame:
    """The log plus the state at the end of the run."""
    c = ["t", "progress", "x", "y", "v", "yaw", "slip"]
    return pd.concat([res.log[c], pd.DataFrame([{k: res.end[k] for k in c}])], ignore_index=True)


def gate_times(res, track: Track, gates: pd.DataFrame, start_s: float, laps: int) -> np.ndarray:
    """Crossing times, shape (laps, gates + 1), for laps 1..laps after the warm-up lap 0; NaN where a gate was not reached.
    The last column is the next lap's start/finish crossing, so sectors always add up to the lap."""
    ref, log = track.ref, samples(res)
    s_g = np.array([ref.project(g.x, g.y)[0] for g in gates.itertuples()])
    rel = np.r_[0.0, np.mod(s_g[1:] - start_s, ref.length)]
    gs = list(gates.itertuples())
    t = np.array([[crossing(log, g, (lap * ref.length) + r) or np.nan for g, r in zip(gs, rel)] for lap in range(1, laps + 2)])
    return np.c_[t[:-1], t[1:, 0]]


# ------------------------------------------------------------------------------------------------ runs
def failure(m: dict) -> str:
    """'' for a safe run, else the first reason. ``running`` (a run with a time limit that nothing ended) is not a failure."""
    if m["outcome"] not in ("completed", "running"):
        return m["outcome"]  # wall_collision, spin, timeout
    return "off_track" if m["off_track_steps"] else "solver" if m["solver_failures"] else "tracking" if m["max_ey"] > 0.5 else ""


def failure_place(why: str, res):
    """(s, progress) where a run failed: where it ended, or the first sample that broke the rule."""
    if not why:
        return None, None
    log = res.log
    if why == "off_track":
        i = np.flatnonzero(log.n_tires_in == 0)
    elif why == "solver":
        i = np.flatnonzero(~log.solver_ok.astype(bool))
    elif why == "tracking":
        i = np.flatnonzero(log.e_y.abs() > 0.5)
    else:
        return res.end["s"], res.end["progress"]
    k = int(i[0]) if len(i) else int(log.e_y.abs().argmax())  # between two samples: the largest error is next to it
    return float(log.s.iloc[k]), float(log.progress.iloc[k])


def sector_at(gates: pd.DataFrame, s: float, start_s: float, length: float) -> str:
    r = np.mod(gates.s.to_numpy() - start_s, length)
    r[0] = 0.0
    return gates.sector.iloc[int(np.searchsorted(r, (s - start_s) % length, side="right")) - 1]


def exact_lap_time(res, length: float):
    """Lap time without the 10 ms steps of the simulator: the overshoot past the line is taken off at the final speed."""
    if res.metrics["outcome"] != "completed":
        return None
    return res.end["t"] - (res.end["progress"] - length) / res.end["v"]


def _row(job, res, track, gates):
    m, log = dict(res.metrics), res.log
    m["outcome"] = m["outcome"] or "running"
    ax = np.diff(log.v.to_numpy()) / np.maximum(np.diff(log.t.to_numpy()), 1e-9) if len(log) > 1 else np.zeros(1)
    why = failure(m)
    ref, sp_ = track.ref, track.cfg["speed_plan"]
    s0, (s_f, p_f) = float(gates.s.iloc[0]), failure_place(why, res)
    return {**job, "failure": why, "safe": why == "", "outcome": m["outcome"], "time_s": res.end["t"], "lap_time": m["lap_time"], "lap_time_exact": exact_lap_time(res, ref.length), "plan_time": m["plan_lap_time"],
            "progress_m": res.end["progress"], "fail_s": s_f, "fail_progress": p_f, "fail_sector": sector_at(gates, s_f, s0, ref.length) if why else None,
            **{k: m[k] for k in ("off_track_steps", "solver_failures", "max_ey", "rms_ey", "vmax", "beta_max", "dsteer_rms")},
            # each limit against its own setting; LapSim's ellipse measure divides both by the braking limit
            "peak_accel": float(ax.max()), "peak_brake": float(-ax.min()), "accel_use": float(ax.max() / sp_["a_acc"]), "brake_use": float(-ax.min() / sp_["a_dec"]),
            "v0": float(log.v.iloc[0]), "v_plan0": float(log.v_plan.iloc[0]), "delta0": float(log.delta.iloc[0]), "beta0": float(log.slip.iloc[0]), "yaw_rate0": float(log.yaw_rate.iloc[0])}


def recovery(res, twin, length: float) -> dict:
    """Compare a disturbed lap with the undisturbed lap from the same place, at equal progress."""
    c = spec()["recovery"]
    if not twin.metrics["safe"]:
        return dict(recovered=None, recovery_s=None, time_lost=None, twin_safe=False)
    a, b = res.log, twin.log
    dey = np.abs(a.e_y - np.interp(a.progress, b.progress, b.e_y))
    dv = np.abs(a.v - np.interp(a.progress, b.progress, b.v))
    ok = ((dey <= c["band"]["e_y"]) & (dv <= c["band"]["speed"]) & (a.progress <= length)).to_numpy()
    n = int(round(c["hold_s"] / 0.05)) + 1
    held = np.flatnonzero(np.convolve(ok.astype(int), np.ones(n, int), "valid") == n) if len(ok) >= n else []
    lost = exact_lap_time(res, length) - exact_lap_time(twin, length) if res.metrics["lap_time"] else None
    return dict(recovered=bool(len(held)), recovery_s=float(a.t.iloc[held[0]]) if len(held) else None, time_lost=lost, twin_safe=True)


def simulate(job, traces=None):
    """One run. Returns (run row, tables). ``job``: kind, plan, controller, track, direction, mu_scale, scenario.
    ``tables``: sectors and profile (stints), inputs (learned controllers).
    ``traces``: folder for the full telemetry of the run (docs/telemetry.md); pilot.replay can draw it."""
    base = bench_track(job["track"], job["direction"])
    tk = planned_track(job["track"], job["plan"], job["direction"])
    name, _, seed = job["controller"].partition(":")
    kc = ("controller", job["controller"])
    if kc not in _C:
        _C[kc] = make_controller(name, base.cfg, find(int(seed)) if seed else None)
        if seed:
            t = (_C.get("scenarios") or load_scenarios())["policy_inputs"]
            _C[kc].policy.model = InputRecorder(_C[kc].policy.model, t[t.seed == int(seed)])
    ctrl, a_lat, L = _C[kc], requested(tk), tk.ref.length
    gates, starts, draws = (scenarios_of(job["track"], job["direction"])[k] for k in ("gates", "starts", "p2_draws"))
    kind, k, extra = job["kind"], job["scenario"], {}

    def drive_one(s, twin=False, **kw):
        r = run(tk, ctrl, a_lat, job["mu_scale"], s, **kw)
        if traces:
            stem = "_".join([job["plan"], job["track"], job["direction"], f"mu{job['mu_scale']:g}", f"n{k}", job["controller"].replace(":", "")] + ["undisturbed"] * twin)
            telemetry.save(telemetry.from_result(r, tk, identify(find(int(seed))) if seed else None), pathlib.Path(traces) / kind / stem)
        if seed:
            seen = ctrl.policy.model.take()
            if not twin:
                extra["inputs"] = seen
        return r

    def finish(row):
        if seed:
            row["outside_share"] = extra["inputs"]["any"] / extra["inputs"]["steps"]
        return row, extra

    if kind in ("laps", "stints"):
        s = float(starts.s.iloc[k])
        if kind == "laps":
            return finish(_row({**job, "start_s": s}, drive_one(s), tk, gates))
        st = spec()["stints"]
        n = st["warmup_laps"] + st["timed_laps"]
        r = drive_one(s, goal_m=n * L + st["overrun_m"])
        t = gate_times(r, tk, gates, s, n - 1)
        laps = np.diff(t[:, [0, -1]], axis=1)[:, 0]
        row = _row({**job, "start_s": s}, r, tk, gates)
        row.update(lap_time=None, lap_time_exact=None, failed_lap=int(row["fail_progress"] // L) if not row["safe"] else None, **{f"lap{i + 1}": x for i, x in enumerate(laps)})
        if row["safe"] and np.isnan(laps).any():
            raise RuntimeError(f"a gate crossing is missing in a safe stint: {job}")
        ids = {c: job[c] for c in ("plan", "controller", "track", "direction", "mu_scale")}
        extra["sectors"] = [dict(**ids, lap=i + 1, sector=g, sector_time=float(x)) for i, d in enumerate(np.diff(t, axis=1)) for g, x in zip(gates.sector, d) if np.isfinite(x)]
        extra["profile"] = [dict(**ids, **x) for x in sector_profile(r.log, tk, gates, s, st["profile_lap"], job["mu_scale"])]
        return finish(row)
    d = draws[draws.draw == k].iloc[0]
    job = {**job, "slot": int(d.slot), "raw": bool(d.raw), "screened": bool(d.screened)}
    pert = {c: float(d[c]) for c in ("ey0", "epsi0", "dv0")}
    if kind == "p2":
        r = drive_one(float(d.s), **pert, duration=spec()["p2"]["duration_s"])
        return finish(_row({**job, "start_s": float(d.s), **pert}, r, tk, gates))
    r, twin = drive_one(float(d.s), **pert), drive_one(float(d.s), twin=True)
    return finish({**_row({**job, "start_s": float(d.s), **pert}, r, tk, gates), **recovery(r, twin, L)})


def make_jobs(kinds, plan_names, controllers, tracks, direction="forward", stress=False) -> list[dict]:
    c, mus = spec(), spec()["mu_scale"]["main"]
    out = []
    for kind in kinds:
        for t in tracks:
            if kind == "laps":
                cells = [(m, k) for m in mus + c["mu_scale"]["stress"] * stress for k in range(c["laps"]["starts"])]
            elif kind == "stints":
                cells = [(m, 0) for m in mus]
            else:
                d = scenarios_of(t, direction)["p2_draws"]
                d = d[d.slot < c["recovery"]["draws_per_track"]] if kind == "recovery" else d
                cells = list(zip(d.mu_scale, d.draw))
            out += [dict(kind=kind, plan=p, controller=a, track=t, direction=direction, mu_scale=float(m), scenario=int(k)) for p in plan_names for a in controllers for m, k in cells]
    return out


def _many(js, traces=None):
    return [simulate(j, traces) for j in js]


def drive(jobs, workers=8, traces=None, setup=None):
    """All jobs in parallel, same-track batches. Returns {name: table} for the kinds driven and TABLES; row order does not depend on timing.
    ``setup``: called once in every worker process, e.g. to add plans."""
    cost = dict(laps=1.0, p2=0.06, recovery=2.0, stints=6.0)
    batches = []
    for t in sorted({j["track"] for j in jobs}):
        size = float("inf")
        for i, j in enumerate(jobs):
            if j["track"] != t:
                continue
            if size > 24:
                batches.append([])
                size = 0.0
            batches[-1].append((i, j))
            size += cost[j["kind"]]
    batches.sort(key=lambda b: -sum(cost[j["kind"]] for _, j in b))
    got, t0 = {}, time.time()
    n = 0
    with ProcessPoolExecutor(min(workers, len(batches)), initializer=setup) as ex:
        fs = {ex.submit(_many, [j for _, j in b], traces): b for b in batches}
        for f in as_completed(fs):
            got.update(zip([i for i, _ in fs[f]], f.result()))
            if len(got) * 10 // len(jobs) > n:
                n = len(got) * 10 // len(jobs)
                print(f"  {len(got)} of {len(jobs)} runs, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(jobs)} runs, {time.time() - t0:.0f} s", flush=True)
    res = [got[i] for i in range(len(jobs))]
    out = {k: pd.DataFrame([r for r, _ in res if r["kind"] == k]) for k in KINDS if any(j["kind"] == k for j in jobs)}
    for name in ("sectors", "profile"):
        if "stints" in out:
            out[name] = pd.DataFrame([x for _, extra in res for x in extra.get(name, [])])
    total = {}
    for r, extra in res:
        if (e := extra.get("inputs")) is not None:
            key = tuple(r[c] for c in ("kind", "plan", "controller", "track", "direction", "mu_scale"))
            t = total.get(key)
            total[key] = dict(e) if t is None else dict(steps=t["steps"] + e["steps"], below=t["below"] + e["below"], above=t["above"] + e["above"],
                                                        lo=np.minimum(t["lo"], e["lo"]), hi=np.maximum(t["hi"], e["hi"]))
    if total:
        out["inputs"] = pd.DataFrame([dict(zip(("kind", "plan", "controller", "track", "direction", "mu_scale"), key), input=n, steps=t["steps"],
                                           **{c: t[c][i] for c in ("below", "above", "lo", "hi")}) for key, t in total.items() for i, n in enumerate(INPUTS)])
    return out


def save(tables: dict, out: pathlib.Path):
    for k, d in tables.items():
        d.to_csv(out / f"{k}.csv.gz", index=False, compression=dict(method="gzip", mtime=0))  # same tables, same bytes


def load(folder) -> dict:
    """The tables of a results folder. ``failure`` is '' for a safe run."""
    out = {}
    for k in TABLES:
        f = next((f for x in (".csv.gz", ".csv") if (f := pathlib.Path(folder) / f"{k}{x}").exists()), None)
        if f is not None:
            out[k] = pd.read_csv(f)
            if "failure" in out[k]:
                out[k]["failure"] = out[k].failure.fillna("")
    if not out:
        raise ValueError(f"no results in {folder}")
    return out


def available(controllers):
    for a in controllers:
        if ":" in a:
            find(int(a.split(":")[1]))  # raises CheckpointError; a missing policy is never skipped in a benchmark
    return list(controllers)


# ------------------------------------------------------------------------------------------------ checks
def limits_check(track="Austin", steps=40) -> pd.DataFrame:
    """Do the planner limits act alone? Per plan: the largest planned acceleration and braking, and whether SlipMPC has the same
    constraints and gives the same commands as with the Phase I plan when both are shown the same reference."""
    base = bench_track(track)
    log = run(base, make_controller("slip-mpc", base.cfg), spec()["a_lat"], 0.8, 0.0, duration=steps * 0.05).log
    v0, a0 = speeds(base)
    at = lambda z: lambda s: np.interp(np.mod(s, base.ref.length), np.r_[base.ref.s, base.ref.length], np.r_[z, z[0]])  # noqa: E731
    shown = ReferenceData(base.ref, at(v0), at(a0), base.wall_side_clearance)

    def replay(cfg):
        c = make_controller("slip-mpc", cfg)
        c.reset(shown)
        cmd = [c.act(Observation(r.t, r.s, r.e_y, r.e_psi, r.v_plan, r.x, r.y, r.delta, r.v, r.yaw, r.yaw_rate, r.slip)) for r in log.itertuples()]
        m = c.mpc
        return dict(a_max=m.a_max, v_switch=m.v_switch, s_max=m.s_max, du_max=m.du_max, ellipse=m.ell, **m.w), np.array([(x.steer, x.accel) for x in cmd])

    want, rows = replay(base.cfg), []
    for name, p in plans().items():
        tk = with_plan(base, p)
        v, _ = speeds(tk)
        a = np.diff(np.r_[v, v[0]] ** 2) / (2 * tk.ref.ds)
        limits, cmd = replay(tk.cfg)
        rows.append(dict(plan=name, v_max=v.max(), planned_accel=a.max(), planned_brake=-a.min(), motor_at_top=want[0]["a_max"] * min(1.0, want[0]["v_switch"] / v.max()),
                         plan_time=float(np.sum(tk.ref.ds / v)), same_mpc_limits=limits == want[0], same_commands=bool(np.array_equal(cmd, want[1]))))
    return pd.DataFrame(rows)


def check(workers=8) -> bool:
    """Phase I settings through this harness against the frozen Phase I laps, and the timing of a stint."""
    from .baseline import DIR as P1
    from .baseline import METRICS, compare_saved

    dev, ref, ctl = spec()["tracks"]["dev"], reference_plan(), available(spec()["controllers"])
    print(f"Phase I settings: {ref} = {plans()[ref]}")
    r = drive(make_jobs(["laps", "stints"], [ref], ctl, dev), workers)
    new = r["laps"].assign(a_lat=spec()["a_lat"], ey0=0.0, epsi0=0.0, dv0=0.0)
    n, bad, diff = compare_saved(new[["controller", "track", "a_lat", "mu_scale", "start_s", "ey0", "epsi0", "dv0", *METRICS]], pd.read_csv(P1 / "reference_laps.csv"))
    ok1 = n == len(new) and bad == 0 and diff == 0
    print(f"{'PASS' if ok1 else 'FAIL'}  single laps against the frozen Phase I laps: {n} of {len(new)} matched, {bad} different outcomes, largest difference {diff:g}")
    st, sec = r["stints"], r["sectors"]
    good = st[st.safe]
    laps = good[[f"lap{i + 1}" for i in range(spec()["stints"]["timed_laps"])]].to_numpy()
    tot = sec.merge(good[["controller", "track", "mu_scale"]]).groupby(["controller", "track", "mu_scale", "lap"]).sector_time.sum()
    want = good.melt(["controller", "track", "mu_scale"], [f"lap{i + 1}" for i in range(laps.shape[1])]).assign(lap=lambda d: d.variable.str[3:].astype(int))
    err = float((want.set_index(["controller", "track", "mu_scale", "lap"]).value - tot).abs().max())
    ok2 = len(good) > 0 and np.isfinite(laps).all() and err < 1e-9
    print(f"{'PASS' if ok2 else 'FAIL'}  sectors add up to the lap: largest difference {err:.1e} s over {laps.size} timed laps")
    lost = st[~st.safe]
    ok3 = not (st.failure == "timeout").any()
    print(f"{'PASS' if ok3 else 'FAIL'}  six laps in one run fit the time limit: {len(good)} of {len(st)} stints safe, no timeout" + ("" if lost.empty else "; failed: "
          + ", ".join(f"{x.controller} {x.track} {x.mu_scale:g} ({x.failure}, lap {x.failed_lap:.0f}, {x.fail_sector})" for x in lost.itertuples())))
    d = limits_check()
    p = pd.DataFrame(plans()).T
    ok4 = bool(d.same_mpc_limits.all() and d.same_commands.all() and (d.planned_accel <= p.a_acc.to_numpy() + 1e-6).all() and (d.planned_brake <= p.a_dec.to_numpy() + 1e-6).all())
    print(f"{'PASS' if ok4 else 'FAIL'}  planner limits act alone: each bounds its own pass, SlipMPC keeps the same constraints and commands")
    print(d.round(3).to_string(index=False))
    return ok1 and ok2 and ok3 and ok4


def main():
    from . import score

    ap = argparse.ArgumentParser(prog="python -m pilot.bench", description="Phase II benchmark: scenarios, runs, reports and checks.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scenarios", help="write the fixed starts, gates, disturbances and the manifest")
    s.add_argument("--out", default=str(DIR))
    r = sub.add_parser("run", help="drive scenarios and save one CSV per kind of run")
    r.add_argument("--kinds", nargs="+", choices=KINDS, default=["laps"])
    r.add_argument("--plans", nargs="+", default=[reference_plan()], metavar="PLAN", help=f"'all' or names such as {list(plans())[-1]}")
    r.add_argument("--controllers", nargs="+", default=spec()["controllers"], choices=spec()["controllers"])
    r.add_argument("--split", choices=("dev", "val"), default="dev")
    r.add_argument("--tracks", nargs="+", help="only these tracks of the split")
    r.add_argument("--reverse", action="store_true", help="drive the tracks the other way round")
    r.add_argument("--stress", action="store_true", help="add the stress friction level to the single laps")
    r.add_argument("--traces", action="store_true", help="also save the telemetry of every run (large; for a few runs)")
    r.add_argument("--out", required=True, help="new folder for the results")
    p = sub.add_parser("report", help="score saved runs against a reference plan")
    p.add_argument("folder")
    p.add_argument("--ref", default=reference_plan())
    q = sub.add_parser("select", help="apply the selection rules of step 1B to saved runs")
    q.add_argument("folder")
    q.add_argument("--stage", choices=("dev", "val"), required=True)
    q.add_argument("--shortlist", metavar="FILE", help="saved output of --stage dev; required for --stage val, where only its plans can be selected")
    q.add_argument("--descriptive", nargs="+", default=[], metavar="PLAN", help="plans driven on validation for information only")
    c = sub.add_parser("check", help="exit checks: Phase I laps through this harness, timing")
    for q in (r, c):
        q.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    try:
        if a.cmd == "scenarios":
            return write_scenarios(a.out)
        if a.cmd == "check":
            sys.exit(not check(a.workers))
        if a.cmd == "report":
            return print(score.report(a.folder, a.ref))
        if a.cmd == "select":
            if a.stage == "val" and not a.shortlist:
                sys.exit("error: --stage val needs --shortlist, the file frozen after development")
            return print(score.select_text(load(a.folder), reference_plan(), a.stage, score.read_shortlist(a.shortlist) if a.shortlist else None, a.descriptive))
        names = list(plans()) if a.plans == ["all"] else a.plans
        if set(names) - set(plans()):
            sys.exit(f"error: unknown plan {sorted(set(names) - set(plans()))}; choose from {', '.join(plans())}")
        tracks = [t for t in spec()["tracks"][a.split] if not a.tracks or t in a.tracks]
        out = pathlib.Path(a.out)
        if out.exists() and any(out.iterdir()):
            sys.exit(f"error: {out} is not empty")
        git, changed = telemetry._git(), changed_code()
        if changed:
            print("warning: changed since the scenarios were frozen: " + ", ".join(changed))
        res = drive(make_jobs(a.kinds, names, available(a.controllers), tracks, "reverse" if a.reverse else "forward", a.stress), a.workers, out / "traces" if a.traces else None)
        out.mkdir(parents=True, exist_ok=True)
        save(res, out)
        (out / "run.json").write_text(json.dumps(dict(git=git, changed_since_freeze=changed, scenarios=sha256(DIR / "manifest.json"), kinds=a.kinds, plans=names, controllers=a.controllers, tracks=tracks, reverse=a.reverse, stress=a.stress), indent=1) + "\n")
        print(f"saved in {out}")
    except (CheckpointError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
