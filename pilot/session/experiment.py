"""A run and everything that was branched from it, in one file, and proof that it comes out the same when the file is opened again.

    experiment.save("runs/console/why.experiment.json", [run, other, third], name="why does it spin?")   # branches, and branches of branches
    again = experiment.load("runs/console/why.experiment.json")
    for r in again.drive():                                # every run once more from its start, to where it was when it was saved
        print(r["label"], r["same"], r["text"])
    again.runs[1].session                                  # an ordinary Session: drive on, branch again, compare

The file holds what defines the runs, not what they did: the setup, and for every run its changes, the ones it took over from the run it was branched from
included. A simulator that is asked the same twice gives the same answer. Whether it did is checked with one SHA-256 per control step, over the numbers that
``pilot.session.compare`` compares: car, queues of the actuators, memory of MPC, solver and policy, commands, predictions, every physics step. So a file
stays small, and a difference in the last bit of one number is found, with the control step in which it first appears.

It is JSON, for reading and for other programs. The policies themselves are not in it, only their checksums.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

from .. import telemetry
from ..checkpoints import entry
from .branch import Change
from .cases import CLOSE, apart
from .core import TIMES, Session
from .setup import Setup

FORMAT, VERSION, SUFFIX = "pilot-experiment", 1, ".experiment.json"


# ------------------------------------------------------------------------------------------------ what is compared
def numbers(run: Session) -> dict[str, str]:
    """The names of everything in one control step that has to be the same. They are written into the file, so that numbers which a later version adds to
    the frames do not make old files look different."""
    f = run.frames[0] if run.frames else {}
    plan = next((x["plan"] for x in run.frames if x["plan"]), {})
    names = dict(memory=run.memory[0], frame=sorted(n for n, x in f.items() if isinstance(x, (int, float)) and n not in TIMES), fine=f.get("fine", ()), plan=plan)
    return {where: ", ".join(n) for where, n in names.items()}


def digests(run: Session, names: dict[str, str]) -> list[str]:
    """One for every control instant: what was remembered then and, except for the last one, what the policy saw, what was decided and what the car did."""
    names, out = {where: n.split(", ") if n else [] for where, n in names.items()}, []
    for k, memory in enumerate(run.memory):
        f, h = run.frames[k] if k < len(run.frames) else {}, hashlib.sha256()
        parts = [("memory", n, memory.get(n, ())) for n in names["memory"]]
        if f:
            parts += [("frame", n, f.get(n, math.nan)) for n in names["frame"]] + [("fine", n, f["fine"].get(n, ())) for n in names["fine"]]
            parts += [("plan", n, (f["plan"] or {}).get(n, ())) for n in names["plan"]] + [("policy", "", f["policy"])]
        for where, n, x in parts:
            x = np.asarray(x, float)
            h.update(f"{where} {n} {x.shape}".encode() + x.tobytes())
        out.append(h.hexdigest()[:16])
    return out


# ------------------------------------------------------------------------------------------------ the file
def parent_of(run: Session, runs) -> int | None:
    """Which of ``runs`` this one was branched from: the one with all its changes but the last. None for the first run, or if it is not among them."""
    return next((i for i, r in enumerate(runs) if run.changes and r.changes == run.changes[:-1]), None)


def save(path, runs: list[Session], name="", case: str | None = None) -> pathlib.Path:
    """``runs``: a run and branches of it, driven or not. All have the same setup. ``case``: the saved failure it is about, by its name in ``cases``."""
    path = pathlib.Path(path)
    if not path.name.endswith(SUFFIX):
        path = path.with_name(path.name + SUFFIX)
    if not runs:
        raise ValueError("there is no run to save")
    if any(r.setup != runs[0].setup or r._make is not runs[0]._make for r in runs):
        raise ValueError("the runs of an experiment have to have the same setup and controller: branches of one run")
    runs = sorted(runs, key=lambda r: len(r.changes))  # a run before its branches; otherwise as given
    seeds = sorted({s for r in runs for s in (r.setup.seed, *(c.seed for c in r.changes)) if s is not None})
    names = numbers(max(runs, key=lambda r: len(r.frames)))
    text = json.dumps(dict(
        format=FORMAT, version=VERSION, name=name, created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), case=case, setup=runs[0].setup.as_dict(), own_controller=runs[0]._make is not None,
        policies={str(s): entry(s)["sha256"] for s in seeds}, source=telemetry._git(), versions=telemetry.versions(), numbers=names, runs=[_record(r, parent_of(r, runs), names) for r in runs],
    ), indent=1, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".part")
    new.write_text(text + "\n")
    new.replace(path)  # never half a file
    return path


def label_of(run: Session) -> str:
    return run.changes[-1].label(run.sim.Ts) if run.changes else "as set up"


def _record(r: Session, parent: int | None, names) -> dict:
    v = r.verdict
    return dict(label=label_of(r), parent=parent, changes=[c.as_dict() for c in r.changes], steps=len(r.frames), done=r.done, outcome=r.outcome, verdict={k: v[k] for k in ("completed", "safe", "qualifying", "text")},
                end=r.end, digests=" ".join(digests(r, names)))


def read(path) -> dict:
    """The content of a file, checked for its form only. ``load`` makes runs of it."""
    path = pathlib.Path(path)
    try:
        d = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path.name} cannot be read as an experiment: {e}") from e
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not an experiment")
    if d.get("version") != VERSION:
        raise ValueError(f"{path.name} has version {d.get('version')} of the format, this program reads version {VERSION}")
    if missing := [k for k in ("name", "created", "setup", "own_controller", "policies", "numbers", "runs") if k not in d]:
        raise ValueError(f"{path.name} is incomplete: no {', '.join(missing)}")
    return d


def contained(path, runs: list[Session]) -> bool:
    """Do ``runs`` hold everything that is in the file, every run driven as far and the same to the last bit? Then nothing is lost if it is written again."""
    try:
        d = read(path)
        if Setup.of(d["setup"]) != runs[0].setup:
            return False
        mine = {r.changes: r for r in runs}
        for old in d["runs"]:
            r, n = mine.get(tuple(Change.of(c) for c in old["changes"])), old["steps"]
            if r is None or len(r.frames) < n or digests(r, d["numbers"])[:n] != old["digests"].split()[:n]:
                return False
        return True
    except (ValueError, TypeError, KeyError):
        return False


def load(path, controller=None) -> Experiment:
    """The runs of a file, set up but not driven yet. ``controller``: for runs with a controller of your own, the function that makes it."""
    d = read(path)
    if d["own_controller"] and controller is None:
        raise ValueError("this experiment was driven by a controller of its own, which is not in the file: give load(path, controller=make)")
    for seed, sha in d["policies"].items():
        if entry(int(seed))["sha256"] != sha:
            raise ValueError(f"this experiment was driven with another policy file for seed {seed} than the one that is listed here")
    setup, runs = Setup.of(d["setup"]), []
    for i, r in enumerate(d["runs"]):
        if r["parent"] is not None and not 0 <= r["parent"] < i:
            raise ValueError(f"run {i} of the experiment comes from run {r['parent']}, which is not before it")
        runs.append(Saved(r, Session(setup, [Change.of(c) for c in r["changes"]], controller), d["numbers"]))
    return Experiment(d["name"], setup, runs, d.get("case"), d["created"], changed(d))


def changed(d: dict) -> list[str]:
    """What is different here from where the file was written: packages and the state of this repository. Only for explaining a difference."""
    now, out = telemetry.versions(), []
    out += [f"{k} {v} → {now.get(k)}" for k, v in d.get("versions", {}).items() if now.get(k) != v]
    old, git = d.get("source", {}), telemetry._git()
    if old.get("commit") != git["commit"] or old.get("modified") or git["modified"]:
        out.append(f"code {(old.get('commit') or 'unknown')[:7]}{' with changes' if old.get('modified') else ''} → {(git['commit'] or 'unknown')[:7]}{' with changes' if git['modified'] else ''}")
    return out


@dataclass
class Saved:
    """One run of a file: ``record`` is what the file says, ``session`` drives it again."""

    record: dict
    session: Session
    names: dict = field(repr=False)

    steps = property(lambda self: self.record["steps"])
    parent = property(lambda self: self.record["parent"])
    at = property(lambda self: self.session.changes[-1].at if self.session.changes else None)

    def reproduced(self) -> dict:
        """Is it the same run, up to where it was saved? ``same``: to the last bit. ``close``: not that, but it is where it was saved to be, and in the same
        state, within ``cases.CLOSE``. ``first``: the first control step that is different, or None. ``largest``, ``worst``: the largest difference there."""
        s, r, old = self.session, self.record, self.record["digests"].split()
        if len(s.frames) > r["steps"] or (len(s.frames) < r["steps"] and not s.done):  # one that ends earlier than it did can be compared: it is different
            raise ValueError(f"this run was saved after {r['steps']} control steps and has been driven for {len(s.frames)}")
        new = digests(s, self.names)
        first = next((k for k, (a, b) in enumerate(zip(old, new)) if a != b), None if len(old) == len(new) else min(len(old), len(new)))
        end = {k: apart(r["end"][k] or "", s.end[k] or "") if k == "outcome" else apart(r["end"][k], s.end[k]) for k in r["end"]}
        worst = max(end, key=end.get)
        same = first is None and end[worst] == 0.0
        close = not same and len(s.frames) == r["steps"] and end[worst] <= CLOSE
        since = f"{(first or 0) * s.sim.Ts:.2f} s"
        if same:
            text = f"all {r['steps']} control steps are the same to the last bit"
        elif close:
            text = f"{f'the same to the last bit up to {since}' if first else 'not every digit is the same, from the start on'}, but it ends as saved, with differences of {end[worst]:.0e} at most ({worst})"
        else:
            text = f"different from {since} on: {r['outcome']} at {r['end']['t']:.2f} s → {s.outcome} at {s.end['t']:.2f} s" + ("" if worst in ("outcome", "t") else f", {worst} {r['end'][worst]:.6g} → {s.end[worst]:.6g}")
        return dict(same=same, close=close, limit=CLOSE, largest=end[worst], worst="" if same else worst, first=first, compared=r["steps"], different=[] if same else [f"from {since} on"], text=text, rows=[])


@dataclass
class Experiment:
    name: str
    setup: Setup
    runs: list[Saved]
    case: str | None
    created: str
    changed: list[str]  # packages or code that differ from those with which it was saved

    def drive(self) -> list[dict]:
        """Drives every run again to where it was saved and compares."""
        out = []
        for r in self.runs:
            r.session.advance(r.steps - len(r.session.frames))
            out.append(dict(label=r.record["label"], parent=r.parent, **r.reproduced()))
        return out
