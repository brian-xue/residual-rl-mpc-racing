"""Drives saved failures of Phase II again and checks everything that the console relies on. No window, no server.

    uv run python -m pilot.session                       # the demo cases: same as saved? same when branched without a change? (about 10 s)
    uv run python -m pilot.session --all laps            # every failed single lap of the final evaluation, compared with its saved row
    uv run python -m pilot.session --all p2 --lines L2   # the same for disturbed starts, on one line
    uv run python -m pilot.session --all pushes          # every push while driving that ended badly, 4,802 of them (about 10 min)
    uv run python -m pilot.session --all laps p2 recovery stints pushes --every 50     # every 50th of each kind
    uv run python -m pilot.session --experiment runs/console/NAME.experiment.json   # a saved run with its branches: the same as when it was saved?

Exit code 1 if anything is different. Another computer may round differently: a run that ends in the same way, with every number within 1e-6, is counted as
the same, and it is said that the last digits are not. Two runs on this computer have to be the same to the last bit. Cases that need a policy file are
skipped without it, and that is said too.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from ..checkpoints import CheckpointError
from . import experiment
from .branch import Change, branch, compare
from .cases import DEMO, KINDS, reproduced, row_of, setup_of, table, title
from .core import Session
from .setup import available_seeds


def again(job) -> dict:
    """One case: driven, compared with its row, and, for ``places``, branched there without a change and driven to the end."""
    case, places = job
    row, t0 = row_of(case), time.perf_counter()
    run = Session(setup_of(row))
    run.advance()
    r = reproduced(row, run)
    out = dict(case=case, title=title(row), same=r["same"], close=r["close"], text=r["text"], branches=[])
    for share in places:
        k = round(share * len(run.frames))
        b, before = branch(run, Change(at=k))
        b.advance()
        whole = compare(run, b)
        out["branches"].append(dict(at=k, same=before["identical"] and whole["identical"], steps=whole["steps"], numbers=sum(whole["numbers"].values()), first=before["first"] or whole["first"]))
    return {**out, "seconds": time.perf_counter() - t0}


def opened(path) -> int:
    """A saved experiment, driven again. Returns the exit code."""
    try:
        x = experiment.load(path)
    except (ValueError, CheckpointError) as e:
        sys.exit(f"error: {e}")
    print(f"{x.name}: {x.setup.label()}. Saved {x.created}{''.join(f', {c}' for c in x.changed)}")
    done = x.drive()
    for i, r in enumerate(done):
        came = "" if r["parent"] is None else f"from {r['parent']}: "
        print(f"  {i}. {came}{r['label']}: {r['text']}")
    return int(any(not (r["same"] or r["close"]) for r in done))


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m pilot.session", description="Drive saved failures of Phase II again and compare.")
    ap.add_argument("--all", nargs="+", choices=KINDS, metavar="KIND", help=f"every failed run of these kinds instead of the demo cases: {', '.join(KINDS)}")
    ap.add_argument("--lines", nargs="+", default=["L0", "L2"], choices=["L0", "L2"])
    ap.add_argument("--every", type=int, default=1, metavar="N", help="with --all: only every Nth of each kind")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--experiment", metavar="FILE", help="drive a saved experiment again instead")
    a = ap.parse_args()
    if a.experiment:
        return opened(a.experiment)
    if a.all:
        d = table()
        d = d[d.line.isin(a.lines)]
        rows = [r for kind in dict.fromkeys(a.all) for r in list(zip(d.case[d.kind == kind], d.controller[d.kind == kind]))[::max(a.every, 1)]]
    else:
        rows = [(c, DEMO[c]["controller"]) for c in DEMO]
    have = available_seeds()
    todo = [c for c, who in rows if ":" not in who or int(who.split(":")[1]) in have]
    if skipped := len(rows) - len(todo):
        print(f"skipped: {skipped} of {len(rows)} cases need a policy file that is not on this computer (docs/reproducing.md, 'Get the policy')")
    bad, close, t0 = 0, 0, time.perf_counter()
    with ProcessPoolExecutor(min(a.workers, max(len(todo), 1))) as ex:
        for i, r in enumerate(ex.map(again, [(c, () if a.all else (0.0, 0.5, 0.9)) for c in todo], chunksize=12 if a.every == 1 and "pushes" in (a.all or ()) else 1)):  # the pushes at one place share their undisturbed run
            ok = (r["same"] or r["close"]) and all(b["same"] for b in r["branches"])
            bad, close = bad + (not ok), close + (ok and r["close"])
            if not a.all or not ok:
                print(f"{r['title']}  [{r['case']}]\n    against the saved row: {r['text']}")
                for b in r["branches"]:
                    print(f"    branched at {b['at'] * 0.05:.2f} s without a change: " + (f"the same to the last bit, {b['steps']} control intervals, {b['numbers']} numbers" if b["same"] else f"DIFFERENT, first at {b['first']}"))
            elif (i + 1) % 50 == 0:
                print(f"{i + 1} of {len(todo)}", flush=True)
    print(f"{len(todo) - bad} of {len(todo)} cases are the same{f', {close} of them but for the last digits' if close else ''}, {time.perf_counter() - t0:.0f} s")
    return int(bad > 0)
