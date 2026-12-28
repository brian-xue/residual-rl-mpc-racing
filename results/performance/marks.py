"""Timing marks inside the programs as they are now, without editing them (docs/performance_baseline.md).

``with Marks("stages") as m: m.run(track, controller, ...)`` takes the source of some functions of ``pilot`` (and of the installed OSQP and Gym-Khana), puts
a mark before chosen statements, compiles these copies in the modules they come from and uses them until the end of the block. The files stay as they
are, and so does every other process. A mark only appends a number and the clock to a list: "from here on, this stage". So every moment of a lap belongs to
exactly one stage, and the stages add up to the lap.

A statement is named by how its first line begins ("$": and ends there), and has to be found exactly once. If somebody changes the code, this fails loudly instead of
measuring something else.
"""

from __future__ import annotations

import __future__
import ast
import collections
import ctypes
import gc
import inspect
import textwrap
import time

import numpy as np
import osqp
from gymkhana.envs import base_classes

from pilot import closedloop, control, fastmpc, mpc, residual_env, runner

# ------------------------------------------------------------------------------------------------------------- stages
STAGES = {  # a name with a slash belongs to the part before it. The order is that of a control interval
    "setup": "LapSim, start state, plan, new MPC",
    "loop": "loop, push",
    "plan/observe": "Observation for the controller",
    "act/enter": "call of the controller",
    "mpc/state": "measured state",
    "mpc/delay": "delay compensation",
    "mpc/warm": "warm start: previous plan, shifted",
    "mpc/preview": "reference preview: curvature, speed, acceleration",
    "mpc/dynamics": "linearise and discretise 20 stages",
    "mpc/vectors": "bounds and linear cost",
    "mpc/matrix": "constraint matrix",
    "mpc/update": "OSQP update (first step: setup)",
    "mpc/solve": "OSQP solve",
    "mpc/result": "read the solution",
    "act/command": "command, slack",
    "rl/view": "view of the state for the policy",
    "rl/observation": "observation",
    "rl/predict": "SB3 predict",
    "rl/residual": "clip, scale, add the residual",
    "plan/record": "times and flags of the step",
    "apply": "clip the command, row of the log",
    "plant": "plant: 5 physics steps",
    "finish": "summary, table, metrics",
    "probe": "statistics of the solver (only this benchmark)",
}
DEEP = {  # inside a stage. The same code runs for the delay compensation and for the 20 stages: told apart by the stage around it
    "disc/base": "model at the linearisation point",
    "disc/copy": "copies of state and input for a difference",
    "disc/model": "model at the shifted point, difference, store",
    "disc/affine": "split A, B; affine term c",
    "disc/augment": "augmented matrix",
    "disc/expm": "matrix exponential",
    "disc/slice": "read Phi, Gam, w",
    "dyn/loop": "loop over the stages",
    "dyn/stage": "stage matrices with the held inputs",
    "delay/apply": "apply Phi, Gam, w",
    "osqp/update": "Python wrapper: bounds, limits, bookkeeping",
    "osqp/update_vec": "native: q, l, u",
    "osqp/update_mat": "native: A, scaling, factorisation",
    "osqp/warn": "Python wrapper: warning",
    "osqp/native": "native solve",
    "osqp/copy": "Python wrapper: copy info and solution",
    "obs/preview": "previews",
    "obs/base": "main part",
    "obs/accel": "planned acceleration",
    "obs/wall": "wall gaps",
    "obs/clip": "clip, float32",
    "obs/extra": "MPC acceleration, join",
    "phys/servo": "servo, speed command",
    "phys/buffer": "simulator: command buffers",
    "phys/rk4": "simulator: RK4 with the tire model",
    "phys/lidar": "simulator: lidar scan",
    "phys/collide": "simulator: collisions, poses, time to collision",
    "phys/metric": "push, acceleration metrics",
    "phys/track": "track limits and walls",
    "phys/verdict": "verdict on the step",
    "phys/project": "projection on the line, progress",
    "phys/loop": "loop over the physics steps",
}
NAMES = [*STAGES, *DEEP]
ID = {n: i for i, n in enumerate(NAMES)}
SOLVER = ("iter", "rho_updates", "status_val", "status_polish", "setup_time", "solve_time", "update_time", "polish_time", "run_time")  # of every solve
PROBE = [f"_c(res.info.{k})" for k in SOLVER]

Slip, Fast = mpc.SlipMPC, fastmpc.FastSlipMPC
if Slip is Fast:
    raise RuntimeError("import results/performance/marks.py before pilot.fastmpc.enable()")

# function: [(beginning of the statement, stage from there on)]. "+" puts calls that are no marks in front of a statement
RUN = [("cfg = track.cfg", "setup"), ("push = None if disturb is None", "loop"), ("push = None if disturb is None", "+_p(_cpu())"), ("sim.plan()", "plan/observe"), ("sim.apply()", "apply"),
       ("sim.advance_interval(push)", "plant"), ("sm, log = sim.summary()", "finish")]
TABLE = {
    "stages": {
        (closedloop.LapSim, "_plan_controller"): [("t0 = time.perf_counter()", "act/enter"), ("self.act_times.append(", "plan/record")],
        (control.SlipMPCController, "act"): [("self.steer_prev, self.accel_prev = steer, accel", "act/command")],
        (control.SteeringResidualController, "act"): [("d_res, _ = self.policy(", "rl/view"), ("self.policy.prev_a = 0.0", "rl/residual")],
        (residual_env._LapResidual, "__call__"): [("obs = build_obs(", "rl/observation"), ("a, _ = self.model.predict(", "rl/predict"), ('if self.opts["kind"] == "speed":', "rl/residual")],
        (Slip, "solve"): [
            ("N, Ts, nz, w = ", "mpc/state"), ("if tau > 0:", "mpc/delay"), ("if self.guess is None:", "mpc/warm"), ("pos = s0 + Ts", "mpc/preview"), ("Ads, Bds, cds = [], [], []", "mpc/dynamics"),
            ("z0 = np.r_[x0", "mpc/vectors"), ("A = self._build(Ads", "mpc/matrix"), ("t0 = time.perf_counter()", "mpc/update"), ("res = self.solver.solve()", "mpc/solve"),
            ("dt = time.perf_counter() - t0", "probe"), ("dt = time.perf_counter() - t0", "+" + "; ".join(PROBE)), ("ok = res.info.status_val", "mpc/result")],
        (Fast, "solve"): [
            ("N, Ts, nz, w, p = ", "mpc/state"), ("if tau > 0:", "mpc/delay"), ("if self.guess is None:", "mpc/warm"), ("pos = s0 + Ts", "mpc/preview"), ("Phi, Gam, wv = self._disc_all(", "mpc/dynamics"),
            ("beq[:, :5] = wv", "mpc/vectors"), ("if self._static is None:", "mpc/matrix"), ("t0 = time.perf_counter()", "mpc/update"), ("res = self.solver.solve()", "mpc/solve"),
            ("dt = time.perf_counter() - t0", "probe"), ("dt = time.perf_counter() - t0", "+" + "; ".join(PROBE)), ("if not (res.info.status_val", "mpc/result")],
    },
    "deep": {
        (Slip, "solve"): [("Phi, Gam, wv = self._disc(x_start[k]", "dyn/loop"), ("Ad, Bd, cd = np.zeros((nz, nz))", "dyn/stage")],
        (Slip, "predict"): [("return Phi @ x", "delay/apply")],
        (Slip, "_disc"): [("f0 = self.f(x, u, kappa)", "disc/base"), ("J = np.zeros(", "disc/copy"), ("h = 1e-6", "disc/copy"), ("J[:, i] = (self.f(xp, up", "disc/model"), ("A, B = J[:", "disc/affine"),
                          ("M = np.zeros(", "disc/augment"), ("E = expm(M * T)", "disc/expm"), ("return E[:self.NX", "disc/slice")],
        (Fast, "_disc_all"): [("n, N, h = self.NX", "disc/copy"), ("F = self._f_all(", "disc/model"), ("M = np.zeros(", "disc/affine"), ("E = expm(M * T)", "disc/expm"), ("return E[:, :n, :n]", "disc/slice")],
        (Fast, "solve"): [("Ad, Bd, beq = np.zeros((N, nz, nz))", "dyn/stage")],
        (osqp.OSQP, "update"): [("q, l, u = kwargs.get('q')", "osqp/update"), ("self._solver.update_data_vec(", "osqp/update_vec"), ("if 'Px' in kwargs", "osqp/update"), ("self._solver.update_data_mat(", "osqp/update_mat"),
                                ("if q is not None:", "osqp/update")],
        (osqp.OSQP, "solve"): [("if raise_error is None:", "osqp/warn"), ("self._solver.solve()", "osqp/native"), ("info = self._solver.info", "osqp/copy")],
        (residual_env, "residual_obs"): [("x, y, delta, v, yaw, r, beta = sim.st[:7]", "obs/preview"), ("o = np.r_[$", "obs/base"), ("if ra_max > 0:", "obs/accel"), ("if wall:", "obs/wall"),
                                         ("return np.clip(o, -5.0, 5.0)", "obs/clip")],
        (residual_env, "build_obs"): [("return np.r_[o, extras(sim)]", "obs/extra")],
    },
    "plant": {
        (closedloop.LapSim, "advance_interval"): [("self.push = push", "phys/loop"), ("if self._physics() or self._pre():", "phys/loop")],
        (closedloop.LapSim, "_physics"): [("ref, st = self.ref, self.st", "phys/servo"), ("if self.push is not None:", "phys/metric"), ("off, wall, self.tires_in = ", "phys/track"), ("if off:", "phys/verdict")],
        (closedloop.LapSim, "_pre"): [("ref = self.ref", "phys/project")],
        (base_classes.RaceCar, "update_pose"): [("self.prev_steering_cmd = self.curr_steering_cmd", "phys/buffer"), ("if not skip_integration:", "phys/rk4"), ("current_scan = RaceCar.scan_simulator.scan(", "phys/lidar")],
        (base_classes.Simulator, "step"): [("self.agent_scans[i, :] = current_scan", "phys/collide")],
    },
}
TIERS = {"off": (), "stages": ("stages",), "deep": ("stages", "deep"), "plant": ("stages", "plant")}


# ---------------------------------------------------------------------------------------------------- marks in a function
def calls(what: str) -> list[ast.stmt]:
    """The statements for one entry of ``TABLE``."""
    return ast.parse(what[1:] if what.startswith("+") else f"_m({ID[what]}); _m(_t())").body


def insert(source: str, marks) -> ast.FunctionDef:
    """The function in ``source`` with the marks in it."""
    source = textwrap.dedent(source)
    func = ast.parse(source).body[0]
    found = collections.Counter()

    def walk(body):
        out = []
        for st in body:
            line = ast.get_source_segment(source, st).split("\n")[0]
            for i, (begin, what) in enumerate(marks):
                if line == begin[:-1] if begin.endswith("$") else line.startswith(begin):
                    found[i] += 1
                    out += calls(what)
            for field in ("body", "orelse", "finalbody"):
                if getattr(st, field, None):
                    setattr(st, field, walk(getattr(st, field)))
            out.append(st)
        return out

    func.body = walk(func.body)
    wrong = [f"{marks[i][0]!r}: {found[i]} times" for i in range(len(marks)) if found[i] != 1]
    if wrong:
        raise ValueError(f"{func.name}: every mark has to be found once, but {', '.join(wrong)}. Was the code changed? Then adapt results/performance/marks.py")
    return func


def without(func: ast.FunctionDef) -> ast.FunctionDef:
    """The function with everything taken out again that ``insert`` put in."""
    def ours(st):
        return isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name) and st.value.func.id in ("_m", "_c", "_p")

    for node in ast.walk(func):
        for field in ("body", "orelse", "finalbody"):
            if isinstance(getattr(node, field, None), list):
                setattr(node, field, [st for st in getattr(node, field) if not ours(st)])
    return func


def compiled(fn, func: ast.FunctionDef, cls, **tools):
    """``func`` as a function of the module of ``fn``. ``cls`` is what ``super()`` needs."""
    maker = ast.parse(f"def _maker(__class__, {', '.join(tools)}):\n    return {func.name}").body[0]
    maker.body.insert(0, func)
    space: dict = {}
    code = compile(ast.fix_missing_locations(ast.Module([maker], [])), f"<{fn.__qualname__} with marks>", "exec", __future__.annotations.compiler_flag, True)
    exec(code, fn.__globals__, space)
    return space["_maker"](cls, **tools)


# -------------------------------------------------------------------------------------------------------- a lap with marks
_lib = ctypes.CDLL(None)
_core = ctypes.c_size_t()


def cpu() -> int:
    """The core this thread runs on. On the M4 used here 0 to 5 are efficiency cores and 6 to 9 performance cores (shown with ``taskpolicy -b``)."""
    _lib.pthread_cpu_number_np(ctypes.byref(_core))
    return _core.value


class Marks:
    """The programs with the marks of a tier. ``run`` stands for ``pilot.runner.run``."""

    def __init__(self, tier: str):
        self.tier, self.tables = tier, [TABLE[t] for t in TIERS[tier]]
        self.tape, self.solver, self.cores, self.gc = (collections.deque() for _ in range(4))  # a deque grows without copying what it holds
        self.saved, self.run = [], runner.run
        if not self.tables:
            return
        tools = dict(_m=self.tape.append, _t=time.perf_counter_ns, _c=self.solver.append, _p=self.cores.append, _cpu=cpu)
        self.new = {}
        merged = collections.defaultdict(list)
        for table in self.tables:
            for key, marks in table.items():
                merged[key] += marks
        for (owner, name), marks in merged.items():
            fn = getattr(owner, name)
            self.new[owner, name] = compiled(fn, insert(inspect.getsource(fn), marks), owner, **tools)
        self.marked_run = compiled(runner.run, insert(inspect.getsource(runner.run), RUN), None, **tools)

    def __enter__(self):
        if self.tables:
            self.saved = [(owner, name, getattr(owner, name)) for owner, name in self.new]
            for (owner, name), fn in self.new.items():
                setattr(owner, name, fn)
            self.run = self.marked_run
            gc.callbacks.append(self._collection)
        return self

    def __exit__(self, *_):
        for owner, name, fn in self.saved:
            setattr(owner, name, fn)
        if self.tables:
            gc.callbacks.remove(self._collection)
        self.saved, self.run = [], runner.run

    def _collection(self, phase, info):
        self.gc.append(time.perf_counter_ns())
        if phase == "stop":
            self.gc.append(info["generation"])

    def take(self, end: int) -> Tape:
        """What was recorded since the last call. ``end``: the clock when the lap was over."""
        out = Tape(np.fromiter(self.tape, np.int64, len(self.tape)).reshape(-1, 2), end, np.array(self.solver, float).reshape(-1, len(SOLVER)), np.array(self.cores, int),
                   np.fromiter(self.gc, np.int64, len(self.gc)).reshape(-1, 3))
        for d in (self.tape, self.solver, self.cores, self.gc):
            d.clear()
        return out


class Tape:
    """One lap. ``ns`` and ``n``: time and number of marks per control interval (row) and stage (column, ``NAMES``); row 0 is what comes before the first interval,
    the last row what comes after the last one."""

    def __init__(self, tape, end, solver, cores, collections_):
        ids, t = tape[:, 0], tape[:, 1]
        self.solver, self.cores = solver, cores
        first = (ids == ID["loop"]) | (ids == ID["finish"])  # an interval begins with the mark "loop"
        self.interval = np.cumsum(first)
        self.ids, self.dt = ids, np.diff(np.append(t, end))
        self.begin = t[first]
        shape = (self.interval[-1] + 1, len(NAMES))
        flat = self.interval * shape[1] + ids
        self.ns = np.bincount(flat, self.dt, shape[0] * shape[1]).reshape(shape)
        self.n = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape)
        self.gc = np.array([(np.searchsorted(self.begin, a, "right"), b - a, g) for a, b, g in collections_], float).reshape(-1, 3)  # interval, duration, generation

    def inside(self):
        """Time and number of marks per interval, stage and what is inside it: {(stage, deep name or ""): (ns, n)}."""
        main = self.ids < len(STAGES)
        at = np.maximum.accumulate(np.where(main, np.arange(len(self.ids)), 0))
        outer, inner = self.ids[at], np.where(main, -1, self.ids)
        out, rows = {}, len(self.ns)
        for o, i in {(int(a), int(b)) for a, b in zip(outer, inner)}:
            sel = (outer == o) & (inner == i)
            out[NAMES[o], "" if i < 0 else NAMES[i]] = np.bincount(self.interval[sel], self.dt[sel], rows), np.bincount(self.interval[sel], minlength=rows)
        return out


def cost_of_a_mark(n=200_000) -> float:
    """[ns], in a loop, without the loop."""
    tape = collections.deque()
    m, t = tape.append, time.perf_counter_ns
    a = t()
    for _ in range(n):
        m(1), m(t())
    b = t()
    for _ in range(n):
        pass
    return (b - a - (t() - b)) / n
