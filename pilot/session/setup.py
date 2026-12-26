"""What defines a run, and the track, config and controller that follow from it.

A ``Setup`` is plain data: JSON in, JSON out. Two runs of one setup are the same to the last bit. Lines, speed profiles, starts and policies are the
saved ones of Phase I and Phase II; nothing here makes a new one.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import math
import pathlib
from dataclasses import dataclass

from .. import bench, families, final, room
from ..checkpoints import CheckpointError, find, manifest
from ..closedloop import ROOT, Track
from ..control import CONTROLLERS, SLIP_MPC, SLIP_RL, make_controller
from ..diagnostics import InputRecorder
from ..runner import load_config
from .push import Push

LINES = {"L0": "Phase I line", "L1": "35 cm of room where the car is fast (step 2B-0)", "L2": "35 cm of room at every wall (Phase II)"}
DIRECTIONS = ("forward", "reverse")
MAPS = pathlib.Path.home() / ".gymkhana/maps"


@dataclass(frozen=True)
class Setup:
    """``start``: one of the three standard starts; ``start_s`` [m] is a place of your own instead. ``ey0``, ``epsi0``, ``dv0``: offsets of the start.

    ``goal_m``: distance to drive instead of one lap. ``duration`` [s]: stop then. ``pushes``: what pushes the car on its way (``pilot.session.push``).
    ``until_normal``: with a push, stop earlier once the car has been back in its undisturbed run for 1 s, by the rule of Phase II, step 1.5. In a branch
    the second starts again with the change.
    ``config``: a complete config, from a saved lap, instead of track, direction, line and plan. ``a_lat``: requested level of the speed plan; None is
    that of the benchmark, where the plan's own cap decides."""

    track: str = "SaoPaulo"
    direction: str = "reverse"
    line: str = "L2"
    plan: str = "v12_a4_b4"  # top speed [m/s], largest acceleration and braking [m/s^2]
    mu_scale: float = 0.6  # true friction / nominal friction: only the simulator knows it
    controller: str = SLIP_RL
    seed: int | None = 0  # policy of the learned residual, slip-rl only
    start: int = 0
    start_s: float | None = None
    ey0: float = 0.0
    epsi0: float = 0.0
    dv0: float = 0.0
    goal_m: float | None = None
    duration: float | None = None
    pushes: tuple[Push, ...] = ()
    until_normal: bool = False
    a_lat: float | None = None
    config: dict | None = None

    def __post_init__(self):
        for f in ("mu_scale", "start_s", "ey0", "epsi0", "dv0", "goal_m", "duration", "a_lat"):
            v = getattr(self, f)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"{f} must be a number, got {v!r}")
                object.__setattr__(self, f, float(v))
        if not 0.3 <= self.mu_scale <= 1.5:
            raise ValueError(f"mu_scale must be between 0.3 and 1.5, got {self.mu_scale:g}")
        if self.controller not in CONTROLLERS:
            raise ValueError(f"unknown controller {self.controller!r}; choose from {', '.join(CONTROLLERS)}")
        if self.controller == SLIP_MPC:
            object.__setattr__(self, "seed", None)
        elif self.seed not in seeds():
            raise ValueError(f"{SLIP_RL} needs a policy seed, one of {', '.join(map(str, seeds()))}; got {self.seed!r}")
        if self.goal_m is not None and self.goal_m <= 0:
            raise ValueError("goal_m must be positive")
        if self.duration is not None and self.duration < 0.05:
            raise ValueError(f"duration must be at least 0.05 s, one control interval; got {self.duration:g}")
        if not isinstance(self.pushes, (tuple, list)):
            raise ValueError(f"pushes must be a list, got {self.pushes!r}")
        object.__setattr__(self, "pushes", tuple(p if isinstance(p, Push) else Push.of(p) for p in self.pushes))
        if not isinstance(self.until_normal, bool) or (self.until_normal and not self.pushes):
            raise ValueError("until_normal must be true or false, and it needs a push")
        if self.config is not None:
            return
        if self.track not in tracks():
            raise ValueError(f"unknown track {self.track!r}; choose from {', '.join(tracks())}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be forward or reverse, got {self.direction!r}")
        if self.line not in lines_of(self.track):
            raise ValueError(f"{self.track} has no line {self.line!r}; it has {', '.join(lines_of(self.track))}")
        if self.plan not in bench.plans():
            raise ValueError(f"unknown speed profile {self.plan!r}; choose from {', '.join(bench.plans())}")
        if self.start not in (0, 1, 2):
            raise ValueError(f"start must be 0, 1 or 2, got {self.start!r}")

    @classmethod
    def of(cls, d: dict) -> Setup:
        """From JSON. An unknown key is an error, not something to guess at."""
        if bad := set(d) - {f.name for f in dataclasses.fields(cls)}:
            raise ValueError(f"unknown setting: {', '.join(sorted(bad))}")
        return cls(**d)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    def place(self) -> dict:
        """Track, direction, line and speed profile, also of a setup with its own config."""
        if self.config is None:
            return dict(track=self.track, direction=self.direction, line=self.line, plan=self.plan, top_speed=bench.plans()[self.plan]["v_cap"])
        ref, v = self.config["reference"], self.config["speed_plan"]
        return dict(track=self.config["track"], direction=ref.get("direction", "forward"), line=ref.get("line_file") or "L0", plan=f"v{v['v_cap']:g}_a{v['a_acc']:g}_b{v['a_dec']:g}", top_speed=v["v_cap"])

    def label(self) -> str:
        who, p = "SlipMPC" if self.controller == SLIP_MPC else f"SlipMPC + residual, seed {self.seed}", self.place()
        return f"{p['track']}{' reverse' if p['direction'] == 'reverse' else ''}, {p['top_speed']:g} m/s, friction {self.mu_scale:g}, {who}{', pushed' if self.pushes else ''}"


# ------------------------------------------------------------------------------------------------ what there is
def _new() -> list[str]:
    return final.spec()["groups"]["new"]["tracks"]


@functools.lru_cache(maxsize=1)
def tracks() -> dict[str, str]:
    """{track: what Phase II used it for}. All 22 have been driven: none is unseen."""
    t = families.spec()["tracks"]
    return {**{n: "development" for n in t["dev"]}, **{n: "validation" for n in t["val"]}, **{n: "final, new map" for n in _new()}, **{n: "final, reverse" for n in final.spec()["groups"]["reverse"]["tracks"]}}


@functools.lru_cache(maxsize=1)
def seeds() -> list[int]:
    return [e["seed"] for e in manifest()["checkpoints"]]


def available_seeds() -> list[int]:
    """The policies that are on this computer and intact. They are not in git."""
    out = []
    for s in seeds():
        try:
            find(s)
            out.append(s)
        except CheckpointError:
            pass
    return out


def lines_of(track: str) -> list[str]:
    return ["L0", "L1", "L2"] if any(track in v for v in families.spec()["tracks"].values()) else ["L0", "L2"]


def line_file(track: str, line: str) -> str | None:
    """The saved line, as a path in the repository. None: the racing line that comes with the map, as in Phase I."""
    if line == "L0":
        f = final.DIR / f"{track}_L0.csv" if track in _new() else None
    elif line == "L1":
        f = families.L1_DIRS[families.set_of(track)] / f"{track}.csv"
    else:
        f = final.DIR / f"{track}_L2.csv" if len(lines_of(track)) == 2 else families.DIR / f"{track}.csv"
    return None if f is None else str(f.relative_to(ROOT))


# ------------------------------------------------------------------------------------------------ config, track, start, controller
def config_of(s: Setup) -> dict:
    """The config of the benchmark for this line, direction and plan. Only ``kernel`` differs: the Python loop drives the same lap to the last bit
    (``pilot.kernel_check``), and there the actuator's memory can be read."""
    if s.config is not None:
        return {**copy.deepcopy(s.config), "kernel": "python"}
    (families.frozen if len(lines_of(s.track)) == 3 else _final_tables)()  # refuses lines that are not the saved ones
    cfg = load_config(ROOT / bench.spec()["base"], track=s.track)
    ref = {**cfg["reference"], "direction": s.direction}
    if s.track in _new():
        ref["source"] = "centerline"  # these maps have no racing line of their own
    if f := line_file(s.track, s.line):
        ref["line_file"] = f
    cfg = {**cfg, "reference": ref, "speed_plan": {**cfg["speed_plan"], **bench.plans()[s.plan]}, "kernel": "python"}
    if s.line != "L0":
        cfg["start"] = dict(beyond_grip="nearest")  # as in the benchmark: see pilot.trim.nearest_trim_state
    return cfg


def named(config: dict) -> dict | None:
    """Track, direction, line and speed profile by name, if ``config_of`` makes exactly this config from them. None: it is a config of its own."""
    ref, track = config["reference"], config["track"]
    plan = next((n for n, p in bench.plans().items() if all(config["speed_plan"].get(k) == x for k, x in p.items())), None)
    line = next((n for n in lines_of(track) if line_file(track, n) == ref.get("line_file")), None) if track in tracks() else None
    if plan is None or line is None:
        return None
    d = dict(track=track, direction=ref.get("direction", "forward"), line=line, plan=plan)
    return d if config_of(Setup(**d, controller=SLIP_MPC)) == {**config, "kernel": "python"} else None


@functools.lru_cache(maxsize=1)
def _final_tables() -> dict:
    return final.load(final.DIR)[1]


def has_map(track: str) -> bool:
    """If not, Gym-Khana downloads it when the track is used for the first time (docs/reproducing.md)."""
    return (MAPS / track).is_dir()


def _without_plan(cfg: dict) -> str:
    return json.dumps({k: v for k, v in cfg.items() if k not in ("speed_plan", "start", "residual")}, sort_keys=True)


@functools.lru_cache(maxsize=8)
def _base(text: str, plan: str) -> Track:  # plan: Track wants one, but only its own line and walls are kept
    cfg = {**json.loads(text), "speed_plan": json.loads(plan)}
    try:
        t = Track(cfg)
    except OSError as e:  # no connection, or no such map
        if has_map(cfg["track"]):
            raise
        raise ValueError(f"the map of {cfg['track']} is not on this computer and could not be downloaded: {e}") from e
    t.wall_side_clearance()
    return t


_BASE_PLAN = json.dumps(load_config()["speed_plan"], sort_keys=True)


@functools.lru_cache(maxsize=32)
def _planned(text: str) -> Track:
    """Like ``pilot.bench.with_plan``: the same line, walls and idle simulators, another speed profile."""
    cfg = json.loads(text)
    t = copy.copy(_base(_without_plan(cfg), _BASE_PLAN))
    t.cfg, t._plans = cfg, {}
    return t


def track_of(s: Setup) -> Track:
    """Built once per line and walls (about 0.6 s), shared by all runs on it."""
    return _planned(json.dumps(config_of(s), sort_keys=True))


def starts_of(s: Setup, track: Track) -> list[float]:
    """The three standard starts [m] on this line. They are places on the map, the same for every line and plan. The saved ones of the benchmark
    where it has them, to the last bit; otherwise made by its own rule."""
    old = None
    for d in (_final_tables()["starts"], bench.load_scenarios()["starts"].assign(direction="forward")):
        d = d[(d.track == s.track) & (d.direction == s.direction)]
        if len(d):
            old = d
            break
    if old is None:
        old = bench.make_starts(track_of(dataclasses.replace(s, line="L0", plan=bench.reference_plan(), start_s=None)))
    return [float(x) for x in (old if s.line == "L0" else room.on_line(track, old)).sort_values("start").s]


def start_of(s: Setup, track: Track) -> float:
    if s.start_s is not None:
        return s.start_s % track.ref.length if not 0.0 <= s.start_s < track.ref.length else s.start_s
    if s.config is not None:
        raise ValueError("a setup with its own config needs start_s")
    return starts_of(s, track)[s.start]


def policy_inputs(seed: int):
    """The range of every policy input in training (docs/phase2_benchmark.md)."""
    t = bench.load_scenarios()["policy_inputs"]
    return t[t.seed == seed]


def listen(controller, seed: int | None):
    """Lets ``pilot.diagnostics.InputRecorder`` see what a policy is shown, as in the benchmark. It passes everything through."""
    if seed is not None and hasattr(controller, "policy") and not isinstance(controller.policy.model, InputRecorder):
        controller.policy.model = InputRecorder(controller.policy.model, policy_inputs(seed))
    return controller


def controller_of(s: Setup, cfg: dict):
    return listen(make_controller(s.controller, cfg, find(s.seed) if s.controller == SLIP_RL else None), s.seed)
