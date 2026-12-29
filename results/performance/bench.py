"""Where does the time of the racing stack go? Measurements for docs/performance_baseline.md, settings in configs/performance.yaml.

    PYTHONPATH=. uv run python results/performance/bench.py run --out runs/performance                     # everything, one process after the other: about 45 minutes
    PYTHONPATH=. uv run python results/performance/bench.py run --parts laps cold --out runs/performance    # some parts: laps python deep threads paced cold micro replay rust infer native history
    PYTHONPATH=. uv run python results/performance/bench.py show                                            # the laps, in words

Nothing here changes the programs: the marks are put into copies of functions in the memory of the measuring process (marks.py), and the other ways to evaluate
the policy (actors.py) are used here only. Every measurement is a fresh process, and only one runs at a time. Leave the machine alone meanwhile.
"""

from __future__ import annotations

import os

if os.environ.get("PERFORMANCE_THREADS") != "default":
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # as in the evaluation programs
        os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import collections  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = yaml.safe_load((ROOT / "configs/performance.yaml").read_text())
TICK = 125 / 3  # [ns] of the clock on Apple silicon (24 MHz). Times are saved in ticks: small whole numbers, nothing lost
PARTS = ("laps", "python", "deep", "threads", "paced", "cold", "micro", "replay", "rust", "infer", "native", "history")
clock = time.perf_counter_ns
ticks = lambda ns: np.rint(np.asarray(ns, float) / TICK).astype(np.int64)  # noqa: E731


# ---------------------------------------------------------------------------------------------------------------- what is driven
def scenarios() -> dict:
    """{name: track, friction, start, pushes}. 4 tracks x (normal, low grip, pushes)."""
    out = {}
    for t in C["tracks"]:
        out[f"{t} normal"], out[f"{t} low"] = dict(track=t, **C["normal"]), dict(track=t, **C["low"])
        out[f"{t} pushes"] = dict(track=t, **C["pushes"]["tracks"][t])
    return out


class Pushes:
    """Given to ``pilot.runner.run(disturb=...)``: one push after the other, each of the kind that Phase II calibrated."""

    def __init__(self, sc, length):
        from pilot.disturb import Disturbance

        side, yaw = sc["sign"] * C["pushes"]["side"], sc["sign"] * C["pushes"]["yaw"]
        kinds = [dict(force=side), dict(moment=-yaw), dict(force=-side), dict(moment=yaw)]
        self.events, self.i = [Disturbance(at_m=float(m), **kinds[i % 4]) for i, m in enumerate(np.arange(sc["every_m"], length - 5, sc["every_m"]))], 0

    def __call__(self, sim):
        if self.i == len(self.events):
            return None
        d = self.events[self.i]
        push = d(sim)
        self.i += d.t is not None and d.left == 0
        return push


class Paced:
    """A lap in real time: waits for the next 50 ms before every control instant, as a controller on a car would."""

    def __init__(self, inner):
        self.inner, self.next, self.late = inner, None, []

    def __call__(self, sim):
        now = time.perf_counter()
        self.next = now if self.next is None else self.next + sim.Ts
        if self.next > now:
            time.sleep(self.next - now)
        self.late.append(time.perf_counter() - self.next)
        return self.inner(sim) if self.inner else None


# ------------------------------------------------------------------------------------------------------------------- the machine
_lib = ctypes.CDLL(None)


def busy() -> float:
    """CPU seconds that all cores together have worked since the machine was started."""
    load, n = (ctypes.c_uint * 4)(), ctypes.c_uint(4)
    _lib.host_statistics(_lib.mach_host_self(), 3, load, ctypes.byref(n))  # user, system, idle, nice in 1/100 s
    return (load[0] + load[1] + load[3]) / 100


def wait_for_quiet() -> float:
    """Waits until the machine is quiet, but not forever. Returns how many cores were busy at last."""
    end = time.monotonic() + C["quiet"]["wait_max_s"]
    while True:
        b, t = busy(), time.monotonic()
        time.sleep(1.0)
        cores = (busy() - b) / (time.monotonic() - t)
        if cores < C["quiet"]["wait_below_cores"] or time.monotonic() > end:
            return round(cores, 2)


def pace() -> float:
    """[ms] for a fixed piece of work, best of 3. The computer used here has no fan: this shows when it slows down."""
    out = []
    for _ in range(3):
        t, x = clock(), 0.0
        for i in range(50_000):
            x += i * 1e-9
        out.append(clock() - t)
    return min(out) / 1e6


def source_hashes() -> dict:
    """Which programs were measured, and with what."""
    sha = lambda files: hashlib.sha256(b"".join(p.read_bytes() for p in sorted(files))).hexdigest()  # noqa: E731
    out = {"pilot": sha((ROOT / "pilot").glob("*.py")), "pilot_core": sha((ROOT / "pilot_core/src").glob("*.rs"))}
    return {**out, **{str(p.relative_to(ROOT)): sha([p]) for p in [ROOT / "configs/performance.yaml", *(HERE / f"{n}.py" for n in ("bench", "marks", "cold", "actors")), HERE / "native/src/main.rs"]}}


def machine() -> dict:
    """Hardware, versions, and what really does the work. No name of the machine, its user or other programs."""
    import importlib.metadata as md

    import osqp
    import scipy
    import torch

    from pilot.kernel import rust_available
    from pilot.telemetry import _git, versions

    sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()  # noqa: E731
    sysctl = lambda k: sh("sysctl", "-n", k)  # noqa: E731
    blas = lambda m: m.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]  # noqa: E731
    solver = osqp.OSQP()
    so = next((ROOT / ".venv/lib").glob("python3*/site-packages/pilot_core/*.so"), None)
    return dict(
        date=time.strftime("%Y-%m-%d %H:%M"), git=_git(), chip=sysctl("machdep.cpu.brand_string"), model=sysctl("hw.model"), performance_cores=int(sysctl("hw.perflevel0.physicalcpu")),
        efficiency_cores=int(sysctl("hw.perflevel1.physicalcpu")), memory_gb=int(sysctl("hw.memsize")) // 2**30, macos=platform.mac_ver()[0], power=sh("pmset", "-g", "batt").split("'")[1:2],
        low_power_mode=re.findall(r"lowpowermode\s+(\d)", sh("pmset", "-g")), python=platform.python_version(),
        versions={**versions(), **{p: md.version(p) for p in ("pandas", "numba")}},
        backends=dict(plant_rust=rust_available(), numpy_blas=blas(np), scipy_blas=blas(scipy), osqp_algebra=solver.algebra, osqp_linear_solver="QDLDL (direct, builtin)", torch_blas=re.findall(r"BLAS_INFO=(\w+)", torch.__config__.show()),
                      torch_mkldnn=torch.backends.mkldnn.is_available(), torch_device="cpu", torch_threads=torch.get_num_threads()),
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        source_sha256=source_hashes(), rust_binary_sha256=hashlib.sha256(so.read_bytes()).hexdigest() if so else None,
    )


# ------------------------------------------------------------------------------------------------- measuring processes: whole laps
def controller_of(name, cfg, seed=None):
    from pilot.checkpoints import find
    from pilot.control import make_controller

    kind = C["controllers"][name][0]
    return make_controller(kind, cfg, find(C["policy"] if seed is None else seed) if kind == "slip-rl" else None)


def tracks_of(names, kernel):
    from pilot.runner import Track, load_config

    return {t: Track({**load_config(track=t), "kernel": kernel}) for t in dict.fromkeys(scenarios()[n]["track"] for n in names)}


def one(run, track, controller, sc, paced=False, **more):
    """One lap of a scenario with ``pilot.runner.run`` or its copy with marks."""
    from pilot.runner import standard_starts

    push = Pushes(sc, track.ref.length) if "every_m" in sc else None
    if paced:
        push = Paced(push)
    return run(track, controller, a_lat=C["a_lat"], mu_scale=sc["mu_scale"], start_s=standard_starts(track)[sc["start"]], disturb=push, **more), push


def digest(log) -> str:
    """Of all that a lap consists of. Only the two columns with times are left out."""
    d = log.drop(columns=["solve_ms", "act_ms"])
    return hashlib.sha256(",".join(d.columns).encode() + d.to_numpy(float).tobytes()).hexdigest()[:16]


def job_laps(job):
    """Laps of one controller: every scenario with every tier, in random order."""
    import marks
    from pilot import fastmpc, runner

    fastmpc.enable(C["controllers"][job["controller"]][1])
    scs, tracks = {n: scenarios()[n] for n in job["scenarios"]}, tracks_of(job["scenarios"], job["kernel"])
    starts = {t: runner.standard_starts(tk) for t, tk in tracks.items()}
    runner.standard_starts = lambda tk: starts[tk.cfg["track"]]
    controller = controller_of(job["controller"], next(iter(tracks.values())).cfg)
    tools = {t: marks.Marks(t) for t in job["tiers"]}
    cost = marks.cost_of_a_mark()
    for t, tk in tracks.items():  # the first second of a track loads what is kept afterwards: simulator, geometry, wall distances
        one(runner.run, tk, controller, dict(track=t, **C["normal"]), duration=1.0)
    rng = np.random.default_rng([C["seed"], zlib.crc32(f"{job['part']} {job['controller']} {job['kernel']}".encode()), job["round"]])
    todo = [(next(iter(scs)), t, True) for t in job["tiers"]] if not job.get("paced") else []
    todo += [(n, t, False) for n in rng.permutation(list(scs)) for t in rng.permutation(job["tiers"])]
    laps, steps, stages, deep, collections_ = [], [], [], [], []
    who = dict(part=job["part"], controller=job["controller"], kernel=job["kernel"], round=job["round"])
    for i, (n, tier, warm_up) in enumerate(todo):
        sc, m = scs[n], tools[tier]
        tk = tracks[sc["track"]]
        gc.collect()
        fixed = pace()
        b0, c0 = busy(), time.process_time()
        with m:
            t0 = clock()
            r, push = one(m.run, tk, controller, sc, job.get("paced", False))
            t1 = clock()
        c1, b1 = time.process_time(), busy()
        mpc = getattr(controller, "base", controller).mpc
        assert type(mpc).__name__ == ("FastSlipMPC" if C["controllers"][job["controller"]][1] else "SlipMPC")
        tape = m.take(t1) if tier != "off" else None
        if warm_up:
            continue
        lap = {**who, "order": i, "scenario": n, "tier": tier}
        g = tape.gc if tape is not None else np.zeros((0, 3))
        laps.append({**lap, "wall_ms": (t1 - t0) / 1e6, "cpu_ms": (c1 - c0) * 1e3, "intervals": len(r.log), "background_cores": round(max((b1 - b0) - (c1 - c0), 0) / ((t1 - t0) / 1e9), 3), "digest": digest(r.log),
                     **{k: r.metrics[k] for k in ("outcome", "safe", "lap_time", "max_ey", "rms_ey", "vmax", "beta_max", "dsteer_rms", "solver_failures")},
                     "mark_ns": round(cost, 1), "fixed_work_ms": round(fixed, 4), "late_ms_median": np.median(push.late) * 1e3 if job.get("paced") else None, "late_ms_max": np.max(push.late) * 1e3 if job.get("paced") else None,
                     "setup_ms": tape.ns[0].sum() / 1e6 if tape is not None else None, "finish_ms": tape.ns[-1].sum() / 1e6 if tape is not None else None})
        steps.append(pd.DataFrame({**who, "scenario": n, "tier": tier, "step": np.arange(len(r.log)), "act": ticks(r.log.act_ms * 1e6), "solve": ticks(r.log.solve_ms * 1e6)}))
        if tape is None:
            continue
        ids = {k: v for k, v in marks.ID.items() if k in marks.STAGES and k not in ("setup", "finish")}
        d = pd.DataFrame({**who, "scenario": n, "step": np.arange(len(r.log)), **{k: ticks(tape.ns[1:-1, v]) for k, v in ids.items()}, "core": tape.cores})
        for k, name in enumerate(marks.SOLVER):
            d[f"osqp_{name}"] = ticks(tape.solver[:, k] * 1e9) if name.endswith("_time") else tape.solver[:, k].astype(int)
        stages.append(d.assign(tier=tier))
        collections_ += [{**lap, "interval": int(a) - 1, "ms": b / 1e6, "generation": int(c)} for a, b, c in g]
        if tier in ("deep", "plant"):
            inside = {k: v for k, v in tape.inside().items() if k[1]}
            deep += [{**who, "scenario": n, "tier": tier, "stage": a, "inside": b, "intervals": len(r.log), "marks": x[1:-1].mean(), **{q: v for q, v in zip(("ns_mean", "ns_median", "ns_p99"), (ns[1:-1].mean(), np.median(ns[1:-1]), np.percentile(ns[1:-1], 99)))}}
                     for (a, b), (ns, x) in inside.items() if x[1:-1].any()]
    return dict(laps=pd.DataFrame(laps), steps=pd.concat(steps), stages=pd.concat(stages) if stages else None, deep=pd.DataFrame(deep) if deep else None, collections=pd.DataFrame(collections_) if collections_ else None)


# --------------------------------------------------------------------------------------------- measuring processes: building blocks
def per_call(f, args, passes) -> dict:
    """[ns] per call of ``f`` over recorded arguments: median, smallest and largest pass. One more pass before them warms up."""
    out = []
    for _ in range(passes + 1):
        t = clock()
        for a in args:
            f(*a)
        out.append((clock() - t) / len(args))
    x = np.array(out[1:])
    return dict(ns=float(np.median(x)), ns_min=float(x.min()), ns_max=float(x.max()), passes=passes, inputs=len(args))


def recorded(every=10) -> dict:
    """Real inputs from the laps ``few``: linearisation points of the MPC, states and commands of the car."""
    from pilot import fastmpc, runner

    fastmpc.enable(True)
    tracks, disc, inputs, logs = tracks_of(C["few"], "rust"), fastmpc.FastSlipMPC._disc_all, [], {}

    def recording(self, X, U, kap, T):
        inputs.append((X.copy(), U.copy(), kap.copy(), T))
        return disc(self, X, U, kap, T)

    fastmpc.FastSlipMPC._disc_all = recording
    controller = controller_of("fast", next(iter(tracks.values())).cfg)
    try:
        for n in C["few"]:
            sc = scenarios()[n]
            logs[n] = one(runner.run, tracks[sc["track"]], controller, sc)[0].log
    finally:
        fastmpc.FastSlipMPC._disc_all = disc
        fastmpc.enable(False)
    return dict(tracks=tracks, mpc=controller.mpc, solves=inputs[::every], logs=logs)


def job_micro(job):
    """Building blocks of the two dynamics, one call at a time, on recorded inputs."""
    import marks  # noqa: F401, before enable()
    from scipy.linalg import expm

    from pilot import fastmpc, mpc, tires
    from pilot.closedloop import LapSim, Scenario
    from pilot.sim import agent, vehicle_params

    R, passes = recorded(), C["repeats"]["micro"]
    f, solves = R["mpc"], R["solves"]
    slip = mpc.SlipMPC(f.p, f.Ts, f.N, f.lw, f.w, f.s_max, f.du_max)
    flat = [(X[k], U[k], kap[k]) for X, U, kap, _ in solves[::2] for k in range(len(X))]
    rows = []

    def block(group, name, unit, fn, args, per_step, what=""):
        rows.append(dict(group=group, block=name, unit=unit, calls_per_step=per_step, what=what, **per_call(fn, args, passes)))

    # prediction model of the MPC: dynamic single track, linear tires, nominal friction, written in NumPy
    block("prediction", "f", "state", slip.f, flat, 8 * 21, "SlipMPC.f: one state")
    batch = []
    for X, U, kap, _ in solves:
        XX, UU = np.repeat(X[:, None], 8, 1), np.repeat(U[:, None], 8, 1)
        batch.append((XX, UU, np.repeat(kap[:, None], 8, 1)))
    block("prediction", "f, 160 states at once", "batch", f._f_all, batch, 1, "FastSlipMPC._f_all: 20 stages x 8")
    copies = lambda x, u, k: (x.copy(), np.array(u, float))  # noqa: E731
    block("prediction", "copies for a difference", "pair", copies, flat, 7 * 21, "x.copy(), np.array(u, float)")
    # discretisation
    Ms = []
    for X, U, kap, T in solves:
        n, M = 5, np.zeros((len(X), 8, 8))
        for k in range(len(X)):
            f0 = slip.f(X[k], U[k], kap[k])
            for i in range(7):
                x, u = X[k].copy(), U[k].copy()
                (x if i < n else u)[i if i < n else i - n] += 1e-6
                M[k, :n, i] = (slip.f(x, u, kap[k]) - f0) / 1e-6
            M[k, :n, 7] = f0 - M[k, :n, :n] @ X[k] - M[k, :n, n:7] @ U[k]
        Ms.append(M * T)
    block("discretisation", "expm, one 8 x 8", "stage", expm, [(M[k],) for M in Ms[::2] for k in range(len(M))], 21, "scipy.linalg.expm")
    block("discretisation", "expm, stack of 20", "batch", expm, [(M,) for M in Ms], 1, "scipy.linalg.expm on (20, 8, 8)")
    block("discretisation", "scalar, 1 stage", "stage", lambda x, u, k: slip._disc(x, u, k, 0.05), flat, 20, "SlipMPC._disc")
    block("discretisation", "scalar, 20 stages", "horizon", lambda X, U, kap, T: [slip._disc(X[k], U[k], kap[k], T) for k in range(len(X))], solves, 1, "20 x SlipMPC._disc")
    for N in (1, 2, 5, 10, 20, 40):
        args = [(np.concatenate([X, X])[:N], np.concatenate([U, U])[:N], np.concatenate([k, k])[:N], T) for X, U, k, T in solves]
        block("discretisation", f"batched, {N} stage{'s' * (N > 1)}", "batch", f._disc_all, args, int(N == 20), "FastSlipMPC._disc_all")
    block("delay", "as it is (scalar)", "step", lambda x, u, k: slip.predict(x, u, k, 0.03), flat, 1, "SlipMPC.predict, the same in FastSlipMPC")

    def batched_delay(X, U, kap):
        Phi, Gam, w = f._disc_all(X, U, kap, 0.03)
        return Phi[0] @ X[0] + Gam[0] @ U[0] + w[0]

    block("delay", "batched, 1 stage", "step", batched_delay, [(X[:1], U[:1], k[:1]) for X, U, k, _ in solves], 1, "only here: predict with FastSlipMPC._disc_all")
    same = [np.array_equal(np.array(a), np.array(b)) for X, U, kap, T in solves
            for a, b in zip(zip(*[slip._disc(X[k], U[k], kap[k], T) for k in range(len(X))]), f._disc_all(X, U, kap, T))]
    # matrices and memory
    AB = []
    for X, U, kap, T in solves[::4]:
        Phi, Gam, _ = f._disc_all(X, U, kap, T)
        Ad, Bd = np.zeros((20, 7, 7)), np.zeros((20, 7, 2))
        Ad[:, :5, :5], Ad[:, :5, 5:7], Ad[:, 5, 5], Ad[:, 6, 6] = Phi, Gam, 1.0, 1.0
        Bd[:, :5], Bd[:, 5, 0], Bd[:, 6, 1] = Gam, 1.0, 1.0
        AB.append((Ad, Bd, np.c_[X, U], kap))
    slip._mask = slip._build([np.ones((7, 7))] * 20, [np.ones((7, 2))] * 20, np.ones((20, 7)), np.ones(20)) != 0
    dense = [(slip._build(*a),) for a in AB[:8]]
    block("memory", "constraint matrix, dense", "step", slip._build, AB, 1, "SlipMPC._build: 340 x 200 = 544 kB, 2.4% of it used")
    block("memory", "read the entries for OSQP", "step", lambda A: A.T[slip._mask.T], dense * 8, 1, "A.T[mask.T]")
    block("memory", "340 x 200 zeros, written once", "array", lambda: np.zeros((slip.m, slip.nx)).fill(1.0), [()] * 200, 1, "np.zeros and a first write")
    block("memory", "np.r_ of 12 pieces", "call", lambda a: np.r_[a, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, a, a], [(np.arange(6.0),)] * 200, 1, "as in the observation")
    block("memory", "np.concatenate of 3 pieces", "call", lambda a: np.concatenate([a, a, a]), [(np.arange(6.0),)] * 200, 1)
    # the plant in Python: single track, Pacejka tires, true friction, RK4 (Gym-Khana)
    tk = R["tracks"]["Catalunya"]
    log = R["logs"]["Catalunya pushes"]
    st = log[["x", "y", "delta", "v", "yaw", "yaw_rate", "slip"]].to_numpy()
    cmd = np.c_[np.clip((log.delta_cmd - log.delta) / 0.05, -3.2, 3.2), log.accel_cmd]
    sim = LapSim(tk, Scenario(C["a_lat"], 0.8, 0.0), 0.0, tk.cfg, trim_init=True, controller=controller_of("slip", tk.cfg))
    p, car = vehicle_params(0.8), agent(sim.env)
    law, dyn = p["tire_model"], car.model.f_dynamics
    cars = [(x, u) for x, u in zip(st, cmd)]
    block("plant, Python", "tire forces", "state", lambda x, u: tires.axle_forces(x, u[1], p, law), cars, 20, "pilot.tires.axle_forces")
    block("plant, Python", "state derivative", "state", lambda x, u: dyn(x, u, p), cars, 20, "tire forces included")
    block("plant, Python", "RK4 step", "physics step", lambda x, u: car.integrator.integrate(f=dyn, x=x, u=u, dt=0.01, params=p), cars, 5, "4 derivatives included")
    block("plant, Python", "track limits and walls", "physics step", lambda x, u: tk.geo.check(x[0], x[1], x[4], x[2]), cars, 5, "TrackGeometry.check (shapely)")
    at = [int(tk.ref.project(x[0], x[1])[2]) for x in st]
    block("plant, Python", "projection on the line", "physics step", lambda x, i: tk.ref.project(x[0], x[1], i), list(zip(st, at)), 5, "Reference.project")
    block("plant, Python", "planned speed", "call", lambda s: sim.vplan_at(s), [(s,) for s in log.s], 5, "np.interp on the plan")
    # the crossing from Python to Rust and back: a lap that is over does nothing in Rust
    k = sim.kernel
    while not k.advance(0.4, 0.0, 0.0)[0]:
        pass
    block("plant, Rust", "call without work", "interval", lambda: sim._take(k.advance(0.0, 0.0, 0.0)), [()] * 2000, 1, "PyO3 call and copying the state back")
    sim.close()
    # calls of a control step
    calls = {}
    for name in C["controllers"]:
        fastmpc.enable(C["controllers"][name][1])
        c, tk = controller_of(name, tk.cfg), R["tracks"]["Spielberg"]
        s = LapSim(tk, Scenario(C["a_lat"], 1.0, 0.0), 0.0, tk.cfg, trim_init=True, controller=c)
        out = []
        for i in range(60):
            n = collections.Counter()
            if i >= 10:
                sys.setprofile(lambda frame, event, arg, n=n: n.update((event,)))
            s.plan()
            sys.setprofile(None)
            s.apply(), s.advance_interval()
            if i >= 10:
                out.append((n["call"], n["c_call"]))
        s.close()
        calls[name] = dict(python=float(np.median([a for a, _ in out])), c=float(np.median([b for _, b in out])))
    fastmpc.enable(False)
    return dict(micro=pd.DataFrame(rows), micro_info=dict(scalar_and_batched_equal=[int(np.sum(same)), len(same)], calls_per_control_step=calls, dense_matrix=[slip.m, slip.nx, int(slip._mask.sum())]))


def job_replay(job):
    """The QPs of whole laps, solved again in their order with other settings of OSQP. Nobody drives with the results: every QP is the one from the lap, whatever
    the solver answered before. Shows what the number of iterations depends on, and how much the first command would differ."""
    import marks  # noqa: F401
    import osqp

    from pilot import fastmpc, runner

    fastmpc.enable(True)
    tracks, laps, setup, update = tracks_of(C["few"], "rust"), {}, osqp.OSQP.setup, osqp.OSQP.update
    controller, lap = controller_of("fast", next(iter(tracks.values())).cfg), []
    osqp.OSQP.setup = lambda self, P, q, A, l, u, **k: (lap.append((P.copy(), q.copy(), A.copy(), l.copy(), u.copy(), k)), setup(self, P, q, A, l, u, **k))[1]
    osqp.OSQP.update = lambda self, **k: (lap.append({n: x.copy() for n, x in k.items()}), update(self, **k))[1]
    try:
        for n in C["few"]:
            log = one(runner.run, tracks[scenarios()[n]["track"]], controller, scenarios()[n])[0].log
            laps[n], lap = (lap, log), []
    finally:
        osqp.OSQP.setup, osqp.OSQP.update = setup, update
    mpc, N = controller.mpc, controller.mpc.N
    at = np.cumsum([0, 7 * N, 2 * N, N]), np.cumsum([0, 7 * N, 3 * N, 2 * N, 4 * N, N])  # blocks of x: states, inputs, slacks. Of y: dynamics, limits, steps, slip angles, slacks

    def shifted(v, ends):
        parts = [v[a:b].reshape(N, -1) for a, b in zip(ends, ends[1:])]
        return np.concatenate([np.concatenate([p[1:], p[-1:]]).ravel() for p in parts])

    rows, first = [], {}
    for name, change in C["replay"].items():
        change = dict(change)
        shift = change.pop("shifted_start", False)
        for n, (qps, log) in laps.items():
            solver, last, out = osqp.OSQP(), None, []
            for i, qp in enumerate(qps):
                if i == 0:
                    P, q, A, l, u, k = qp
                    solver.setup(P, q, A, l, u, **{**k, **change})
                else:
                    solver.update(**qp)
                    if shift:
                        solver.warm_start(x=shifted(last.x, at[0]), y=shifted(last.y, at[1]))
                last = solver.solve()
                f = last.info
                out.append((f.iter, f.rho_updates, f.status_val, f.solve_time * 1e6, f.polish_time * 1e6, f.run_time * 1e6, *last.x[mpc._u(0):mpc._u(0) + 2]))
            x = np.array(out)
            if name == "as it is":  # must be what happened in the lap: steering is the sum of the first inputs
                first[n] = x
                assert np.array_equal(np.r_[log.delta_mpc[0], log.delta_mpc[:-1].to_numpy() + x[1:, 6]][1:], log.delta_mpc[1:].to_numpy()), "the replay is not the lap"
            d = np.abs(x[:, 6:] - first[n][:, 6:])
            q = lambda c, p: float(np.percentile(x[1:, c], p))  # noqa: B023, E731
            rows.append(dict(settings=name, scenario=n, solves=len(x), not_solved=int((x[:, 2] != 1).sum()), iter_mean=x[1:, 0].mean(), iter_median=q(0, 50), iter_p95=q(0, 95), iter_p99=q(0, 99), iter_max=x[1:, 0].max(),
                             rho_updates=x[1:, 1].mean(), iterate_us_median=q(3, 50), polish_us_median=q(4, 50), native_us_mean=x[1:, 5].mean(), native_us_median=q(5, 50), native_us_p95=q(5, 95), native_us_p99=q(5, 99), native_us_max=x[1:, 5].max(),
                             steer_diff_median=float(np.median(d[:, 0])), steer_diff_p99=float(np.percentile(d[:, 0], 99)), steer_diff_max=float(d[:, 0].max()), accel_diff_p99=float(np.percentile(d[:, 1], 99)), accel_diff_max=float(d[:, 1].max())))
    return dict(replay=pd.DataFrame(rows))


def job_rust(job):
    """The plant in Rust without Python around it: native/ is a small program that links pilot_core and repeats its functions on recorded states."""
    import shapely

    from pilot.sim import vehicle_params

    R = recorded()
    tk, log = R["tracks"]["Catalunya"], R["logs"]["Catalunya pushes"]
    p, g, ref = vehicle_params(0.8), tk.geo, tk.ref
    rings = [shapely.get_coordinates(r) for q in shapely.get_parts(g.legal) for r in shapely.get_rings(q)]
    st = log[["x", "y", "delta", "v", "yaw", "yaw_rate", "slip"]].to_numpy()
    cmd = np.c_[np.clip((log.delta_cmd - log.delta) / 0.05, -3.2, 3.2), log.accel_cmd]
    at = np.array([ref.project(x[0], x[1])[2] for x in st], float)
    keys = ("mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I", "s_min", "s_max", "sv_min", "sv_max", "v_switch", "a_max", "v_min", "v_max", "mu0", "tire_shape_C")
    v = tk.plan(4.93906, None, True)
    tables = dict(params=[p[k] for k in keys], states=np.c_[st, cmd, at], line=np.c_[ref.s, ref.x, ref.y, ref.psi, ref.kappa], length=[ref.length], plan=np.c_[np.r_[ref.s, ref.length], np.r_[v, v[0]]],
                  walls=shapely.bounds(g.wall_boxes), tires=g.tire_offsets, sizes=[g.patch_len, g.patch_w, g.length, g.width], **{f"ring{i}": r for i, r in enumerate(rings)})
    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/input.txt", "w") as f:
            for name, x in tables.items():
                x = np.asarray(x, float)
                f.write(f"{name} {x.size}\n" + " ".join(repr(float(q)) for q in x.ravel()) + "\n")
        exe = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", HERE / "native/target")) / "release/plant_bench"
        out = subprocess.run([exe, f"{d}/input.txt", str(C["repeats"]["micro"])], capture_output=True, text=True, check=True).stdout
    return dict(rust=pd.DataFrame([json.loads(x) for x in out.splitlines()]))


# -------------------------------------------------------------------------------------------------- measuring processes: the policy
def job_infer(job):
    """The network of the three released policies, evaluated in four ways on observations from driving."""
    import marks  # noqa: F401
    import torch

    import actors
    from pilot import fastmpc, residual_env, runner
    from pilot.checkpoints import find
    from stable_baselines3 import PPO

    fastmpc.enable(True)  # the same laps, faster
    tracks, build, seen = tracks_of(scenarios(), "rust"), residual_env.build_obs, []
    cfg = next(iter(tracks.values())).cfg

    def recording(*a, **k):
        o = build(*a, **k)
        seen.append(o.copy())
        return o

    rng, rows, times, info = np.random.default_rng(C["seed"]), [], [], {}
    for seed in job.get("seeds", (0, 1, 2)):
        path = find(seed)
        controller, seen[:] = controller_of("fast_rl", cfg, seed), []
        model = residual_env._MODELS[str(path)]
        ways = dict(sb3=model, torch_policy=actors.TorchPolicy(model), torch_direct=actors.TorchActor(model), numpy=actors.NumpyActor(actors.weights(model)))
        residual_env.build_obs = recording
        base = {n: one(runner.run, tracks[sc["track"]], controller, sc)[0] for n, sc in scenarios().items()}
        residual_env.build_obs = build
        real = np.array(seen)
        inputs = dict(driving=real, random=rng.normal(size=real.shape).clip(-5, 5).astype(np.float32))
        for kind, X in inputs.items():
            ref = np.array([model.predict(x, deterministic=True)[0] for x in X])
            for way, m in ways.items():
                a = np.array([m.predict(x, deterministic=True)[0] for x in X])
                d = np.abs(a.astype(float) - ref)
                rows.append(dict(seed=seed, inputs=kind, way=way, n=len(X), max_difference=float(d.max()), mean_difference=float(d.mean()), max_steering_rad=float(d[:, 0].max()) * cfg["residual"]["r_max"],
                                 equal_percent=float((d.max(1) == 0).mean() * 100), clipped_percent=float((np.abs(ref) >= 1).any(1).mean() * 100), dtype=str(a.dtype)))
        for p in range(C["repeats"]["infer"] + 1):  # the first pass warms up
            for way in rng.permutation(list(ways)):
                f, t = ways[way].predict, np.empty(len(real), np.int64)
                for i, x in enumerate(real):
                    a = clock()
                    f(x, deterministic=True)
                    t[i] = clock() - a
                if p:
                    times.append(dict(seed=seed, way=way, run=p, **summary(t)))
        for way in ("torch_direct", "numpy"):  # does the car drive the same way?
            residual_env._MODELS[str(path)] = ways[way]
            other = controller_of("fast_rl", cfg, seed)
            for n, sc in scenarios().items():
                a, b = base[n], one(runner.run, tracks[sc["track"]], other, sc)[0]
                k = min(len(a.log), len(b.log))
                diff = {c: float(np.abs(a.log[c][:k] - b.log[c][:k]).max()) for c in ("e_y", "v", "delta_cmd")}
                rows.append(dict(seed=seed, inputs=f"lap: {n}", way=way, n=k, max_difference=float(np.abs(a.log.delta_res[:k] - b.log.delta_res[:k]).max()) / cfg["residual"]["r_max"], same_outcome=a.metrics["outcome"] == b.metrics["outcome"],
                                 same_lap_time=a.metrics["lap_time"] == b.metrics["lap_time"], same_safe=a.metrics["safe"] == b.metrics["safe"], bitwise=digest(a.log) == digest(b.log), max_e_y=diff["e_y"], max_v=diff["v"], max_steer=diff["delta_cmd"]))
        residual_env._MODELS[str(path)] = model
        with tempfile.TemporaryDirectory() as d:
            actors.export(model, f"{d}/actor.npz")
            load = lambda f, *a, **k: [(-clock() + (f(*a, **k), clock())[1]) / 1e6 for _ in range(12)][2:]  # noqa: E731
            info[f"seed {seed}"] = dict(checkpoint_kb=path.stat().st_size / 1024, actor_kb=pathlib.Path(f"{d}/actor.npz").stat().st_size / 1024, ppo_load_again_ms=float(np.median(load(PPO.load, path, device="cpu"))),
                                        actor_load_ms=float(np.median(load(actors.NumpyActor.load, f"{d}/actor.npz"))), actor_parameters=int(sum(w.size + b.size for w, b in actors.weights(model))),
                                        all_parameters=int(sum(q.numel() for q in model.policy.parameters())), observations=len(real))
    info["torch_threads"] = torch.get_num_threads()
    return dict(infer=pd.DataFrame(times), infer_agreement=pd.DataFrame(rows), infer_info=info)


def summary(x) -> dict:
    x = np.asarray(x, float)
    q = np.percentile(x, [25, 50, 75, 95, 99, 99.9])
    return dict(n=len(x), mean=x.mean(), sd=x.std(), p25=q[0], median=q[1], p75=q[2], p95=q[3], p99=q[4], p999=q[5], max=x.max())


# ------------------------------------------------------------------------------------------- measuring processes: seen from outside
def job_loop(job):
    """Laps without end, for a profiler that looks at the process from outside."""
    import marks  # noqa: F401
    from pilot import fastmpc, runner

    fastmpc.enable(C["controllers"][job["controller"]][1])
    tracks = tracks_of(C["few"], job["kernel"])
    controller, end = controller_of(job["controller"], next(iter(tracks.values())).cfg), None
    while end is None or time.monotonic() < end:
        for n in C["few"]:
            one(runner.run, tracks[scenarios()[n]["track"]], controller, scenarios()[n])
        if end is None:
            print("ready", flush=True)
            end = time.monotonic() + job["seconds"]
    return {}


LIBRARIES = [("osqp", r"ext_builtin"), ("torch", r"torch|c10"), ("plant in Rust", r"pilot_core"), ("BLAS and LAPACK", r"BLAS|LAPACK|vecLib|Sparse"), ("SciPy", r"_matfuncs|_cythonized|_decomp|_fblas|_flapack|cython_|_sparsetools"),
             ("NumPy", r"_multiarray|_umath"), ("memory: malloc", r"libsystem_malloc"), ("memory: copy, clear", r"libsystem_platform"), ("system calls", r"libsystem_kernel"), ("math", r"libsystem_m"), ("Python", r"[Pp]ython")]


PHASES = [("polishing", r"^polish$"), ("new matrix", r"^osqp_update_data_mat$"), ("new vectors", r"^osqp_update_data_vec$"), ("new step size", r"^(adapt_rho|osqp_update_rho)$"), ("setup", r"^osqp_setup$"), ("iterations", r"^osqp_solve$")]


def native(controller, kernel="rust", seconds=8) -> list[dict]:
    """What the processor is doing, every millisecond, with /usr/bin/sample. Only names of functions and libraries are kept. ``phase``: for OSQP, what the function is called for."""
    p = start("loop", dict(controller=controller, kernel=kernel, seconds=seconds + 6), stdout=subprocess.PIPE)
    p.stdout.readline()
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["/usr/bin/sample", str(p.pid), str(seconds), "1", "-mayDie", "-file", f"{d}/s.txt"], capture_output=True)
        text = pathlib.Path(f"{d}/s.txt").read_text()
    p.communicate()
    stack, count = [], collections.Counter()  # of the main thread: the others wait
    for x in text.split("Call graph:", 1)[1].split("Total number in stack", 1)[0].splitlines()[1:]:
        m = re.match(r"([ +!:|]*)(\d+) (?:(Thread_)|(.+?)  \(in ([^)]+)\))", x)
        if not m:
            continue
        if m[3] and stack:
            break
        depth, n = len(m[1]), int(m[2])
        while stack and stack[-1][0] >= depth:
            stack.pop()
        path = [q[1] for q in stack] + [m[4] or "thread"]
        key = lambda path, lib: (path[-1], lib or "", next((g for g, r in PHASES if any(re.match(r, f) for f in path)), ""))  # noqa: E731
        count[key(path, m[5])] += n
        if stack:
            count[stack[-1][2]] -= n  # time in a called function is not the caller's own
        stack.append((depth, path[-1], key(path, m[5])))
    group = lambda lib: next((g for g, r in LIBRARIES if re.search(r, lib)), "other")  # noqa: E731
    return [dict(controller=controller, kernel=kernel, group=group(lib), library=re.sub(r"\.cpython.*", "", lib), function=fn, phase=phase, samples=n) for (fn, lib, phase), n in count.most_common() if n > 0]


def cold(controller, i, clean=False, actor="sb3") -> list[dict]:
    """One fresh process, from its start to the end of a lap (cold.py). ``clean``: no compiled Python or numba files yet."""
    from pilot.checkpoints import find

    name, fast = C["controllers"][controller]
    policy = str(find(C["policy"])) if name == "slip-rl" else "-"
    env = {**os.environ}
    with tempfile.TemporaryDirectory() as d:
        if clean:
            env.update(PYTHONPYCACHEPREFIX=f"{d}/bytecode", NUMBA_CACHE_DIR=f"{d}/numba")
        if actor != "sb3":
            import actors
            from stable_baselines3 import PPO

            actors.export(PPO.load(policy, device="cpu"), f"{d}/actor.npz")
            actor = f"{d}/actor.npz"
        r = subprocess.run([sys.executable, str(HERE / "cold.py"), str(clock()), name, str(int(fast)), policy, actor], capture_output=True, text=True, env=env, cwd=ROOT)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    x = json.loads(r.stdout.strip().splitlines()[-1])
    who = dict(controller=controller, actor="numpy" if actor.endswith(".npz") else "sb3", caches="empty" if clean else "filled", run=i, act1_ms=x["act_ms"][0], act2_ms=x["act_ms"][1], act_median_ms=x["act_ms_median"], torch=x["torch"], outcome=x["outcome"])
    return [{**who, **s} for s in x["steps"]]


def job_history(job):
    """The unchanged program behind docs/performance_profile.md, on today's machine: only the parts with SlipMPC and with a policy. Its saved results stay as they are."""
    import importlib.util

    sys.argv = ["bench.py", "none"]
    sys.path.insert(0, str(ROOT / "results/analysis/profiling"))
    s = importlib.util.spec_from_file_location("old_bench", ROOT / "results/analysis/profiling/bench.py")
    old = importlib.util.module_from_spec(s)
    s.loader.exec_module(old)
    keep = {"laps": ("S-E (SlipMPC, py)", "RL δa+wall (rust)", "RL δa+wall (py)"), "mpc": ("S-E (SlipMPC, py)",)}.get(job["what"], tuple(old.WORKLOADS))  # "steps" and "infer" name their cases themselves
    with tempfile.TemporaryDirectory() as d:
        old.OUT, old.snapshot = pathlib.Path(d), lambda tag="": dict(tag=tag, load1=round(os.getloadavg()[0], 2))  # the old one lists other programs by name
        if job["what"] == "mpc":  # its loop names three controllers. The two kinematic ones are not part of this stack
            setup, lap = old.lap_setup, old.one_lap
            old.lap_setup = lambda n, *a: setup(n, *a) if n in keep else (None, None, None, None)
            old.one_lap = lambda cfg, *a, **k: lap(cfg, *a, **k) if cfg else (0.0, dict(outcome="left out", solve_ms_p99=None, solve_ms_max=None))
        else:
            old.WORKLOADS = {k: v for k, v in old.WORKLOADS.items() if k in keep}
        getattr(old, f"cmd_{job['what']}")()
        out = json.loads((old.OUT / f"{job['what']}.json").read_text())
        out.pop("env", None)
        return {f"history_{job['what']}": out}


# ----------------------------------------------------------------------------------------------------------------------- all of it
def start(kind, job, **k):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    if job.get("threads") == "default":
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env.pop(v, None)
        env["PERFORMANCE_THREADS"] = "default"
    return subprocess.Popen([sys.executable, str(HERE / "bench.py"), "job", kind, json.dumps(job)], env=env, text=True, cwd=ROOT, **k)


def process(kind, job) -> dict:
    """One measuring process. Waits for a quiet machine first. Returns its results, tables as DataFrames."""
    quiet = wait_for_quiet()
    with tempfile.TemporaryDirectory() as d:
        p = start(kind, {**job, "to": d}, stdout=subprocess.DEVNULL)
        if p.wait():
            raise RuntimeError(f"{kind} {job} failed")
        out = {f.stem: pd.read_pickle(f) for f in pathlib.Path(d).glob("*.pkl")}
    for v in out.values():
        if isinstance(v, pd.DataFrame) and "part" in v and "background_cores" in v:
            v["busy_before"] = quiet
    return out


def plan(parts) -> list[tuple]:
    """(part, kind of process, job), in the order in which they run: rounds, and in each round the controllers in random order."""
    names, few, R, out = list(C["controllers"]), C["few"], C["repeats"], []

    def rounds(part, n, only=names, **job):
        rng = np.random.default_rng([C["seed"], zlib.crc32(part.encode())])
        for r in range(n):
            out.extend((part, "laps", dict(part=part, controller=str(c), round=r, **job)) for c in rng.permutation(only))

    everything = list(scenarios())
    rounds("laps", R["rust"], kernel="rust", tiers=["off", "stages"], scenarios=everything)
    rounds("python", R["python"], kernel="python", tiers=["off", "plant"], scenarios=few)
    rounds("deep", R["deep"], kernel="rust", tiers=["off", "deep"], scenarios=few)
    rounds("threads", R["threads_default"], kernel="rust", tiers=["off"], scenarios=few, threads="default")
    rounds("paced", R["paced"], C["paced_controllers"], kernel="rust", tiers=["stages"], scenarios=["Spielberg pushes"], paced=True)
    out += [("micro", "micro", {}), ("replay", "replay", {}), ("rust", "rust", {}), ("infer", "infer", {}), *(("history", "history", dict(what=w)) for w in ("laps", "mpc", "steps", "infer"))]
    return [x for x in out if x[0] in parts]


def save(out, tables, infos, parts):
    """Writes the results of ``parts``. What other parts have left in the same tables stays."""
    for name, x in tables.items():
        d = pd.concat(x, ignore_index=True)
        big = name in ("steps", "stages")
        path = out / f"{name}.csv{'.gz' * big}"
        if "part" in d and path.exists():
            old = pd.read_csv(path)
            d = pd.concat([old[~old.part.isin(parts)], d], ignore_index=True)
        d.to_csv(path, index=False, float_format="%.6g", **(dict(compression=dict(method="gzip", mtime=0)) if big else {}))
    for name, x in infos.items():
        (out / f"{name}.json").write_text(json.dumps(x, indent=1, default=float) + "\n")


def cmd_run(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    t0, rng = time.monotonic(), np.random.default_rng(C["seed"] + 1)
    say = lambda *x: print(f"[{time.monotonic() - t0:6.0f} s]", *x, flush=True)  # noqa: E731
    runs = json.loads((out / "machine.json").read_text()) if (out / "machine.json").exists() else []
    try:
        (out / "machine.json").write_text(json.dumps([*runs, dict(parts=a.parts, **machine())], indent=1) + "\n")
        for part in [p for p in PARTS if p in a.parts]:
            tables, infos = collections.defaultdict(list), {}
            for _, kind, job in plan([part]):
                say(part, *(str(v) for k, v in job.items() if k in ("controller", "kernel", "round", "what")))
                for name, x in process(kind, job).items():
                    (tables[name].append(x) if isinstance(x, pd.DataFrame) else infos.update({name: x}))
            if part == "cold":
                for i in range(C["repeats"]["cold"]):
                    say("cold", i)
                    for c in rng.permutation([*C["controllers"], "numpy"]):
                        wait_for_quiet()
                        tables["cold"].append(pd.DataFrame(cold("slip_rl", i, actor="numpy") if c == "numpy" else cold(str(c), i)))
                for i in range(C["repeats"]["first_ever"]):
                    say("first run after an installation", i)
                    tables["cold"] += [pd.DataFrame(cold(c, i, clean=True)) for c in ("slip", "slip_rl")]
            if part == "native":
                for c in C["controllers"]:
                    say("native", c)
                    wait_for_quiet()
                    tables["native"].append(pd.DataFrame(native(c)))
            save(out, tables, infos, [part])
    finally:
        awake.terminate()
    say("done")


def cmd_job(a):
    job = json.loads(a.job)
    sys.path.insert(0, str(HERE))
    for name, x in (globals()[f"job_{a.kind}"](job) or {}).items():
        if x is not None:
            pd.to_pickle(x, f"{job['to']}/{name}.pkl")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--out", default=str(ROOT / "runs/performance"))
    sub.add_parser("show")
    p = sub.add_parser("job")
    p.add_argument("kind")
    p.add_argument("job")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "job":
        cmd_job(a)
    else:
        for n, sc in scenarios().items():
            print(f"{n:20s}", ", ".join(f"{k} {v}" for k, v in sc.items() if k != "track"))


if __name__ == "__main__":
    main()
