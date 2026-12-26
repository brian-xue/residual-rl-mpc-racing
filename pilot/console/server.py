"""The runs of one server, as JSON over HTTP. The page in ``static/`` is one client; a game engine could be another (docs/console.md, "HTTP interface").

``Console`` holds the runs and answers questions about them. It can be used without a server. ``Handler`` only translates HTTP.
Numbers are rounded to 6 digits after the point for the page. Comparisons and saved files are made here, from the full numbers.
"""

from __future__ import annotations

import functools
import json
import math
import mimetypes
import pathlib
import re
import threading
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np
import shapely

from .. import bench
from ..checkpoints import CheckpointError
from ..closedloop import ROOT
from ..session import Change, Session, Setup, branch, cases, compare, experiment, probe
from ..session.branch import RANGES
from ..session.core import FIELDS, FINE, TIRES
from ..session.setup import DIRECTIONS, LINES, available_seeds, has_map, lines_of, policy_inputs, seeds, tracks

STATIC = pathlib.Path(__file__).resolve().parent / "static"
SAVE_TO = ROOT / "runs/console"  # not in git
DIGITS = 6
AT_ONCE = 400  # control intervals per request: longer runs are asked for in pieces, so that the server stays able to answer
FRAMES = 60_000  # control intervals of all runs together, about 13 kB each: more than that, and the oldest runs are dropped
PLAN = ("t", "x", "y", "e_y", "v", "slip", "yaw_rate", "delta", "accel", "alpha_front", "alpha_rear", "slack")
SCALARS = ("t", "s", "progress", "x", "y", "yaw", "v", "v_plan", "slip", "yaw_rate", "kappa", "delta", "e_y", "e_psi", "x_ref", "y_ref", "delta_mpc", "delta_policy", "delta_res", "delta_req", "delta_cmd", "a_mpc", "accel_cmd",
           "accel_applied", "a_lat", "alpha_front", "alpha_rear", "tire_use_front", "tire_use_rear", "slide_front", "slide_rear", "tires_in", "slack_max", "slack_step", "solver_ok", "solver_iterations", "solver_primal", "solver_dual", "solve_ms", "act_ms", "push_force", "push_moment")


def plain(x, digits=DIGITS):
    """For JSON: NumPy to Python, rounded, and None where there is no finite number, because JSON has no NaN."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind != "f":
            return x.tolist()
        y = np.round(x, digits) if digits is not None else x
        return y.tolist() if np.isfinite(y).all() else [plain(v, digits) for v in y.tolist()]
    if isinstance(x, dict):
        return {k: plain(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v, digits) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return (round(x, digits) if digits is not None else x) if math.isfinite(x) else None
    return x


def _short(f: pathlib.Path) -> str:
    """A path as people write it: from the repository on, if it is in there."""
    f = f.resolve()
    return str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f)


@functools.lru_cache(maxsize=8)
def _outline(geo) -> dict:
    """The legal track within 2 mm and the walls as they are checked."""
    rings = lambda g, d: [[np.round(shapely.get_coordinates(r), d).tolist() for r in shapely.get_rings(p)] for p in shapely.get_parts(g)]  # noqa: E731
    return dict(legal=rings(geo.legal.simplify(0.002), 3), walls=rings(shapely.unary_union(geo.wall_boxes).simplify(0.0), 4),
                car=dict(length=geo.length, width=geo.width, tires=geo.tire_offsets.tolist(), tire_length=geo.patch_len, tire_width=geo.patch_w))


@dataclass
class Run:
    id: int
    session: Session
    name: str
    parent: int | None = None  # the run it was branched from
    at: int | None = None  # and the control interval of the branch
    change: str = ""
    same: dict | None = None  # the comparison with the parent before the branch
    source: dict | None = None  # the saved case, lap or experiment it comes from
    lap: object = field(default=None, repr=False)  # the opened telemetry file
    saved: experiment.Saved | None = field(default=None, repr=False)  # the record in the opened experiment
    results: dict = field(default_factory=dict)  # "reproduced": against what was saved (cases.judge); "checked": against a second run (compare). With the number of steps it holds for

    def found(self, name: str, result: dict):
        self.results[name] = dict(result, driven=len(self.session.frames))

    def valid(self, name: str) -> dict | None:
        """A result says something about the steps that had been driven then. Once the run has gone on, it says nothing about the run any more."""
        r = self.results.get(name)
        return r if r and r["driven"] == len(self.session.frames) else None


class Console:
    """One lock for everything that simulates: Gym-Khana and pilot.sim keep settings per process, not per run."""

    def __init__(self, keep=24, save_to=SAVE_TO):
        self.runs: dict[int, Run] = {}
        self.lock, self.keep, self.save_to, self._next = threading.RLock(), keep, pathlib.Path(save_to), 1

    # ---------------------------------------------------------------- what can be chosen
    def options(self) -> dict:
        have = available_seeds()
        c = bench.spec()["mu_scale"]
        return dict(
            tracks=[dict(name=n, used_for=u, lines=lines_of(n), map=has_map(n)) for n, u in sorted(tracks().items())], directions=list(DIRECTIONS), lines=LINES,
            plans=[dict(name=n, **p) for n, p in bench.plans().items()], friction=sorted(c["stress"] + c["main"]), seeds=[dict(seed=s, available=s in have) for s in seeds()], setup=Setup(seed=seeds()[0]).as_dict(),
            demo=[self._case(cases.row_of(c), c) for c in cases.DEMO], kinds=cases.KINDS, why=cases.WHY, changes={k: list(v) for k, v in RANGES.items()},
            flags={k: dict(zip(("lane", "level", "label", "meaning"), v)) for k, v in probe.FLAGS.items()}, lanes=list(probe.LANES), fields={k: dict(zip(("group", "unit", "meaning"), v)) for k, v in FIELDS.items()}, at_once=AT_ONCE,
        )

    @staticmethod
    def _case(row: dict, name=None) -> dict:
        push = row["kind"] == "pushes"
        return dict(id=name or row["case"], title=cases.title(row), place=f"{row['corner']}, {row['place']}" if push else f"start {int(row['scenario'])}", push=cases.push_text(row) if push else None,
                    **{k: row[k] for k in ("line", "kind", "plan", "controller", "track", "direction", "mu_scale", "failure", "time_s", "progress_m", "fail_s", "fail_sector", "max_ey", "beta_max")})

    def cases(self) -> dict:
        t = cases.table()
        return dict(cases=[self._case({k: plain(v, None) for k, v in r.items()}) for r in t.to_dict("records")])

    def _files(self, pattern: str) -> list[pathlib.Path]:
        """Files under runs/, and in the folder for new ones if that is elsewhere, newest first."""
        found = {f.resolve() for d in (ROOT / "runs", self.save_to) for f in d.rglob(pattern)}
        return sorted(found, key=lambda f: (-f.stat().st_mtime, f.name))

    def _file(self, name: str) -> pathlib.Path:
        f = (ROOT / name).resolve()
        if not any(f.is_relative_to(d) for d in (ROOT, self.save_to.resolve())) or not f.is_file():
            raise ValueError(f"no such file in the repository: {name}")
        return f

    def laps(self) -> dict:
        """Saved laps, newest first: a table with a metadata file next to it."""
        return dict(laps=[_short(f) for f in self._files("*.csv.gz") if f.with_name(f.name.removesuffix(".csv.gz") + ".json").is_file()][:500])

    def experiments(self) -> dict:
        """Saved experiments, newest first. One that cannot be read says why."""
        out = []
        for f in self._files(f"*{experiment.SUFFIX}")[:200]:
            try:
                d = experiment.read(f)
                out.append(dict(file=_short(f), name=d["name"], created=d["created"], runs=len(d["runs"]), about=Setup.of(d["setup"]).label()))
            except (ValueError, TypeError) as e:
                out.append(dict(file=_short(f), name=f.name, error=str(e)))
        return dict(experiments=out)

    # ---------------------------------------------------------------- runs
    def _add(self, session, name, parent=None, together=(), **kw) -> Run:
        """The oldest runs make room for a new one, but never those it was branched from, nor those that are opened ``together`` with it."""
        family, p = set(together), parent
        while p in self.runs:
            family.add(p)
            p = self.runs[p].parent
        for old in [i for i in self.runs if i not in family]:
            if len(self.runs) < self.keep and sum(len(r.session.frames) for r in self.runs.values()) < FRAMES:
                break
            self.delete(old)
        r = self.runs[self._next] = Run(self._next, session, name, parent, **kw)
        self._next += 1
        return r

    def run(self, i: int) -> Run:
        if i not in self.runs:
            raise LookupError(f"there is no run {i} (any more)")
        return self.runs[i]

    def start(self, setup: dict | None = None, case: str | None = None, lap: str | None = None) -> dict:
        """A new run: of a setup, of a saved case, or of a saved lap in the repository."""
        if sum(x is not None for x in (setup, case, lap)) != 1:
            raise ValueError("give exactly one of setup, case and lap")
        with self.lock:
            if case is not None:
                row = cases.row_of(case)
                r = self._add(Session(cases.setup_of(row)), cases.title(row), source=dict(kind="case", case=row["case"], row=row, text=f"{cases.KINDS[row['kind']]}, saved as {row['case']}"))
            elif lap is not None:
                f = self._file(lap)
                s, changes, tel = cases.open_lap(f)
                s = Session(s, changes)
                r = self._add(s, ", ".join([s.setup.label(), *(c.label(s.sim.Ts) for c in changes)]), source=dict(kind="lap", text=f"saved lap {_short(f)}"), lap=tel)
            else:
                s = Setup.of(setup)
                r = self._add(Session(s), s.label())
            return self.describe(r)

    def advance(self, i: int, steps: int | None = None, first: int | None = None) -> dict:
        """Drives on by up to ``AT_ONCE`` intervals and returns all frames from ``first`` on (default: the new ones)."""
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 0):
            raise ValueError(f"steps must be a whole number, got {steps!r}")
        with self.lock:
            r = self.run(i)
            n, steps = len(r.session.frames), AT_ONCE if steps is None else min(steps, AT_ONCE)
            if r.saved and not r.saved.record["done"] and n < r.saved.steps:
                steps = min(steps, r.saved.steps - n)  # stop where it was saved, to compare there. One that had ended is compared at its end
            r.session.advance(steps)
            self._against_saved(r)
            return self.frames(i, n if first is None else first)

    def _against_saved(self, r: Run):
        """Is the run what was saved? Asked once, as soon as it can be answered."""
        s = r.session
        if "reproduced" in r.results or not r.source:
            return
        if r.saved and r.saved.arrived:
            r.found("reproduced", r.saved.reproduced())
            if r.parent in self.runs and r.same is None:
                r.same = compare(self.run(r.parent).session, s, r.at)
        elif not r.saved and s.done and s.frames:
            r.found("reproduced", cases.reproduced(r.source["row"], s) if r.source["kind"] == "case" else cases.same_as_lap(r.lap, s))

    def branch(self, i: int, change: dict) -> dict:
        """The run again from its start, with another decision from ``change["at"]`` on. Everything before that is compared with the run."""
        with self.lock:
            r, c = self.run(i), Change.of(change)
            s, same = branch(r.session, c)
            new = self._add(s, c.label(s.sim.Ts), parent=i, at=c.at, change=c.label(s.sim.Ts), same=same)
            return self.describe(new)

    def verify(self, i: int) -> dict:
        """The whole run so far once more, without any change, compared to the last bit."""
        with self.lock:
            r = self.run(i)
            s = r.session.again()
            s.advance(len(r.session.frames))
            r.found("checked", compare(r.session, s))
            s.close()
            return plain(r.results["checked"], None)

    def compare(self, i: int, other: int) -> dict:
        """Two runs, to the last bit: as a whole if both are over, otherwise as far as both have been driven. ``first`` is where they part."""
        with self.lock:
            a, b = self.run(i).session, self.run(other).session
            if a.setup.place() | dict(line=0, plan=0, top_speed=0) != b.setup.place() | dict(line=0, plan=0, top_speed=0):
                raise ValueError("these runs are on different tracks")
            return plain(compare(a, b, None if a.done and b.done else min(len(a.frames), len(b.frames))), None)

    def delete(self, i: int) -> dict:
        with self.lock:
            self.run(i).session.close()
            del self.runs[i]
            return dict(deleted=i)

    def save(self, i: int) -> dict:
        """A telemetry file (docs/telemetry.md) in runs/console/, for pilot.replay, pilot.compare or your own analysis."""
        with self.lock:
            r = self.run(i)
            self.save_to.mkdir(parents=True, exist_ok=True)
            c, name = r.session.cfg, re.sub(r"[^A-Za-z0-9.]+", "-", f"{r.session.cfg['track']}-{r.session.setup.controller}{'' if r.session.setup.seed is None else r.session.setup.seed}{'-branch' if r.session.changes else ''}")
            n = 1
            while (self.save_to / f"{name}-{n}.csv.gz").exists():
                n += 1
            f = r.session.save(self.save_to / f"{name}-{n}")
            return dict(file=_short(f), rows=len(r.session.frames), interval_s=c["mpc"]["Ts"])

    # ---------------------------------------------------------------- experiments: runs with their branches, in one file
    def keep_experiment(self, i: int, name: str = "") -> dict:
        """Saves every run here that has the setup of this one, so itself, what it was branched from and all other branches, to runs/console/.

        Under a name that is taken, the file is written again if these runs hold everything that is in it. Otherwise the new one gets a number."""
        name = name.strip() if isinstance(name, str) else ""
        if not 0 < len(name) <= 80:
            raise ValueError("give the experiment a name, up to 80 characters long")
        with self.lock:
            of, best = self.run(i).session, {}
            for r in self.runs.values():
                s = r.session
                if s.setup == of.setup and (s.changes not in best or len(s.frames) > len(best[s.changes].session.frames)):  # the same run twice: the longer one
                    best[s.changes] = r
            runs, base, n = [r.session for r in best.values()], re.sub(r"[^\w.]+", "-", name).strip("-.") or "experiment", 1
            while (f := self.save_to / f"{base}{'' if n == 1 else f'-{n}'}{experiment.SUFFIX}").exists() and not experiment.contained(f, runs):
                n += 1
            experiment.save(f, runs, name, next((r.source["case"] for r in best.values() if r.source and r.source.get("case")), None))
            return dict(file=_short(f), name=name, runs=[r.id for r in best.values()])

    def open_experiment(self, file: str) -> dict:
        """The runs of a saved experiment, set up again but not driven. ``advance`` each of them, in this order, to its ``saved`` number of steps, or to its
        end if it had ended: there it is compared with what was saved, and with the run it was branched from."""
        with self.lock:
            f = self._file(file)
            x, ids = experiment.load(f), []
            for r in x.runs:
                s, first = r.session, not r.session.changes
                words = r.record["label"] if not first else cases.title(cases.row_of(x.case)) if x.case else x.setup.label()
                new = self._add(s, words, None if r.parent is None else ids[r.parent], ids, at=r.at, change="" if first else words, source=dict(kind="experiment", case=x.case, name=x.name, text=f"experiment “{x.name}”, {_short(f)}"), saved=r)
                ids.append(new.id)
                self._against_saved(new)  # one that was saved before its first step
            return dict(file=_short(f), name=x.name, created=x.created, changed=x.changed, runs=[self.describe(self.runs[i]) for i in ids])

    # ---------------------------------------------------------------- what the page draws
    def describe(self, r: Run) -> dict:
        s, src = r.session, r.source
        setup = {k: v for k, v in s.setup.as_dict().items() if k != "config"} | s.setup.place() | dict(own_config=s.setup.config is not None or s.setup.a_lat is not None)  # with all digits: the same settings have to give the same run
        return dict(setup=setup, **plain(dict(
            id=r.id, name=r.name, parent=r.parent, at=r.at, change=r.change, source=src and {k: v for k, v in src.items() if k != "row"}, saved=r.saved and r.saved.steps, label=s.setup.label(), changes=[c.as_dict() for c in s.changes], pushed=bool(s.pushes),
            start_s=s.start_s, limits=s.limits, dt=s.sim.dt, ts=s.sim.Ts, physics_steps=s.sim.n_sub, length=s.track.ref.length, goal=s.sim.ref.length - s.sim.progress0, t_max=s.sim.t_max if s.setup.duration is None else s.setup.duration, **self._state(r),
        )))

    @staticmethod
    def _state(r: Run) -> dict:
        s = r.session
        return dict(done=s.done, outcome=s.outcome, verdict=s.verdict, steps=len(s.frames), end=s.end, max_ey=float(s.sim.max_ey), max_slip=max((float(np.abs(f["fine"]["slip"]).max()) for f in s.frames), default=0.0),
                    same=r.same, reproduced=r.valid("reproduced"), checked=r.valid("checked"))

    def frames(self, i: int, first: int = 0) -> dict:
        """Frames ``first`` to now, as columns. ``fine``: every physics step, without repeating the end of an interval as the start of the next;
        ``last`` is the end of the last one."""
        with self.lock:
            r = self.run(i)
            fs = r.session.frames[first:]
            num = lambda n: np.array([f.get(n, math.nan) for f in fs], float)  # noqa: E731
            cut = lambda n: np.concatenate([f["fine"][n][:-1] for f in fs]) if fs else np.empty(0)  # noqa: E731
            return dict(
                id=i, first=first, count=len(fs), columns={n: plain(num(n)) for n in SCALARS}, status=[f.get("solver_status", "") for f in fs], flags=[f["flags"] for f in fs], outside=[len(f["policy_outside"]) for f in fs],
                fine={n: plain(cut(n)) for n in (*FINE, *TIRES)}, last={n: plain(float(fs[-1]["fine"][n][-1])) for n in (*FINE, *TIRES)} if fs else None,
                plan=[f["plan"] and {n: plain(f["plan"][n]) for n in PLAN} for f in fs], state=plain(self._state(r)),
            )

    def inside(self, i: int, k: int) -> dict:
        """Everything that is remembered at control instant ``k``, and what the policy was shown there."""
        with self.lock:
            s = self.run(i).session
            if not 0 <= k < len(s.memory):
                raise ValueError(f"the run has control instants 0 to {len(s.memory) - 1}, not {k}")
            out = dict(k=k, t=float(s.memory[k]["lap"][0]), memory=[dict(group=g, whose=probe.MEMORY[g][0] if g in probe.MEMORY else "controller", what=probe.MEMORY[g][1] if g in probe.MEMORY else "", names=probe.MEMORY[g][2] if g in probe.MEMORY else None, size=int(v.size), values=v[:20].tolist())
                                                                    for g, v in s.memory[k].items()], policy=None)
            f = s.frames[k] if k < len(s.frames) else None
            if f is not None and len(f["policy"]):
                t = policy_inputs(s.seed_at(k))
                out["policy"] = [dict(name=n, value=float(v), lo=float(lo), hi=float(hi), outside=n in f["policy_outside"]) for n, v, lo, hi in zip(t.input, f["policy"], t.lo, t.hi)]
            return plain(out, None)

    def track(self, i: int) -> dict:
        with self.lock:
            s = self.run(i).session
            ref = s.track.ref
            return dict(name=s.cfg["track"], **_outline(s.track.geo), line=dict(s=plain(ref.s, 3), x=plain(ref.x, 4), y=plain(ref.y, 4), psi=plain(ref.psi, 5), v=plain(s.sim.vplan_at(ref.s), 4)))


# ------------------------------------------------------------------------------------------------ HTTP
ROUTES = [  # (method, path, Console method, how to call it)
    ("GET", r"/api/options", lambda c, m, q, b: c.options()),
    ("GET", r"/api/cases", lambda c, m, q, b: c.cases()),
    ("GET", r"/api/laps", lambda c, m, q, b: c.laps()),
    ("GET", r"/api/runs", lambda c, m, q, b: dict(runs=[c.describe(r) for r in list(c.runs.values())])),
    ("POST", r"/api/runs", lambda c, m, q, b: c.start(**_only(b, "setup", "case", "lap"))),
    ("GET", r"/api/runs/(\d+)", lambda c, m, q, b: c.describe(c.run(int(m[1])))),
    ("DELETE", r"/api/runs/(\d+)", lambda c, m, q, b: c.delete(int(m[1]))),
    ("GET", r"/api/runs/(\d+)/track", lambda c, m, q, b: c.track(int(m[1]))),
    ("GET", r"/api/runs/(\d+)/frames", lambda c, m, q, b: c.frames(int(m[1]), int(q.get("first", ["0"])[0]))),
    ("GET", r"/api/runs/(\d+)/inside", lambda c, m, q, b: c.inside(int(m[1]), int(q.get("k", ["0"])[0]))),
    ("POST", r"/api/runs/(\d+)/advance", lambda c, m, q, b: c.advance(int(m[1]), **_only(b, "steps", "first"))),
    ("POST", r"/api/runs/(\d+)/branch", lambda c, m, q, b: c.branch(int(m[1]), b)),
    ("POST", r"/api/runs/(\d+)/verify", lambda c, m, q, b: c.verify(int(m[1]))),
    ("GET", r"/api/runs/(\d+)/compare", lambda c, m, q, b: c.compare(int(m[1]), int(q.get("with", ["0"])[0]))),
    ("POST", r"/api/runs/(\d+)/save", lambda c, m, q, b: c.save(int(m[1]))),
    ("POST", r"/api/runs/(\d+)/experiment", lambda c, m, q, b: c.keep_experiment(int(m[1]), **_only(b, "name"))),
    ("GET", r"/api/experiments", lambda c, m, q, b: c.experiments()),
    ("POST", r"/api/experiments", lambda c, m, q, b: c.open_experiment(**_only(b, "file"))),
]


def _only(body: dict, *names) -> dict:
    if bad := set(body) - set(names):
        raise ValueError(f"unknown: {', '.join(sorted(bad))}")
    return body


class Handler(BaseHTTPRequestHandler):
    """Answers this computer only. Other web pages open in the same browser are kept out: the Host has to be local, and a change needs JSON."""

    protocol_version = "HTTP/1.1"
    console: Console

    def _local(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and (origin is None or urlsplit(origin).netloc == self.headers["Host"])

    def _send(self, code: int, body: bytes, kind="application/json; charset=utf-8"):
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")):
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, x):
        self._send(code, json.dumps(x, allow_nan=False, separators=(",", ":")).encode())

    def _file(self, path: str):
        f = (STATIC / (path.lstrip("/") or "index.html")).resolve()
        if not f.is_relative_to(STATIC) or not f.is_file():
            return self._json(404, dict(error=f"no such page: {path}"))
        kind = {".js": "text/javascript", ".svg": "image/svg+xml"}.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        self._send(200, f.read_bytes(), f"{kind}; charset=utf-8" if kind.startswith("text/") else kind)

    def _answer(self):
        url, n = urlsplit(self.path), self.headers.get("Content-Length") or "0"
        if not n.isdecimal() or int(n) > 1_000_000 or self.headers.get("Transfer-Encoding"):
            self.close_connection = True  # what follows is not read, so nothing after it can be understood
            return self._json(413, dict(error="the request is too large, or does not say how large it is"))
        raw = self.rfile.read(int(n))
        if not self._local():
            return self._json(403, dict(error="this server only answers its own page on this computer"))
        if not url.path.startswith("/api/"):
            return self._file(url.path) if self.command in ("GET", "HEAD") else self._json(405, dict(error="not possible"))
        try:
            if self.command in ("POST", "DELETE") and (self.headers.get("Content-Type") or "").split(";")[0] != "application/json":
                return self._json(415, dict(error="send application/json"))
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            for method, pattern, call in ROUTES:
                if method == self.command and (m := re.fullmatch(pattern, url.path)):
                    return self._json(200, call(self.console, m, parse_qs(url.query), body))
            self._json(404, dict(error=f"no such address: {self.command} {url.path}"))
        except LookupError as e:
            self._json(404, dict(error=str(e).strip("'\"")))
        except (ValueError, TypeError, CheckpointError) as e:  # what the user asked for is not possible; the message says why
            self._json(400, dict(error=str(e)))
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:  # a fault of this program: shown in both places
            traceback.print_exc()
            self._json(500, dict(error=f"{type(e).__name__}: {e}"))

    do_GET = do_HEAD = do_POST = do_DELETE = _answer

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, address):
        import sys

        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):  # the page was closed while an answer was on its way
            super().handle_error(request, address)


def serve(port=8230, console: Console | None = None) -> Server:
    """A server on 127.0.0.1, not started: call ``serve_forever``. Port 0 takes a free one."""
    handler = type("ConsoleHandler", (Handler,), dict(console=console or Console()))
    return Server(("127.0.0.1", port), handler)
