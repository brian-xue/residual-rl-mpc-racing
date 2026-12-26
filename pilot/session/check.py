"""Drives saved failures of Phase II again and checks everything that the console relies on. No window, no server.

    uv run python -m pilot.session                       # the demo cases: do they end as saved? same when branched without a change? (about 10 s)
    uv run python -m pilot.session --all laps            # every failed single lap of the final evaluation, compared with its saved row
    uv run python -m pilot.session --all p2 --lines L2   # the same for disturbed starts, on one line
    uv run python -m pilot.session --all pushes          # every push while driving that ended badly, 4,802 of them (about 10 min)
    uv run python -m pilot.session --all laps p2 recovery stints pushes --every 50     # every 50th of each kind
    uv run python -m pilot.session --experiment runs/console/NAME.experiment.json   # a saved run with its branches: the same trajectories?

Exit code 1 if anything is not as it has to be. A saved failure has to end as it did: the same outcome, the same safety verdict, and about thirty saved values
within a thousandth. Its trajectory was not saved, so nothing is said about that. On another computer the last digits differ, because its processor rounds the
policy network in another way; how many do and how large the largest difference is, is said. A branch without a change, and every run of a saved experiment, has
to be the same to the last bit at every control step. Cases that need a policy file are skipped without it, and that is said too.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from ..checkpoints import CheckpointError
from . import experiment
from .branch import Change, branch, compare
from .cases import CLOSE, DEMO, KINDS, LEVELS, reproduced, row_of, setup_of, table, title
from .core import Session
from .setup import available_seeds


def again(job) -> dict:
    """One case: driven, compared with its row, and, for ``places``, branched there without a change and driven to the end."""
    case, places = job
    row, t0 = row_of(case), time.perf_counter()
    run = Session(setup_of(row))
    run.advance()
    r = reproduced(row, run)
    out = dict(case=row["case"], title=title(row), network=":" in row["controller"], **{k: r[k] for k in ("level", "largest", "worst", "text")}, branches=[])
    for share in places:
        k = round(share * len(run.frames))
        b, before = branch(run, Change(at=k))
        b.advance()
        whole = compare(run, b)
        out["branches"].append(dict(at=k, same=before["identical"] and whole["identical"], steps=whole["steps"], numbers=sum(whole["numbers"].values()), first=before["first"] or whole["first"]))
    return {**out, "seconds": time.perf_counter() - t0}


def as_saved(r: dict) -> bool:
    """Did a case pass? It ends as saved, more cannot be asked of a row without a trajectory, and its branches without a change are the same to the last bit."""
    return r["level"] != "failed" and all(b["same"] for b in r["branches"])


def summary(done: list[dict], seconds: float) -> str:
    """What was compared and what came out. ``done``: from ``again``."""
    near, most = sorted((r for r in done if r["level"] != "failed" and r["largest"]), key=lambda r: -r["largest"]), 1e-6
    out = [f"{sum(map(as_saved, done))} of {len(done)} cases end as saved: same outcome, same safety verdict, {f'other values within {CLOSE:g}' if near else 'every other value the same'}. {seconds:.0f} s",
           "    their trajectories were not saved, so they were not compared"]
    if near:
        exact = [f"{sum(r['level'] != 'failed' and not r['largest'] for r in d)} of {len(d)}" for d in ([r for r in done if r["network"] == x] for x in (False, True))]
        out.append(f"    every saved value is the same in {exact[0]} cases without the policy network and in {exact[1]} with it")
        out.append(f"    {sum(r['largest'] <= most for r in near)} of the {len(near)} others are within {most:.0e}. The largest differences: " + ", ".join(f"{r['largest']:.0e} ({r['worst']} in {r['case']})" for r in near[:5]))
    return "\n".join(out)


def opened(path) -> int:
    """A saved experiment, driven again. Returns the exit code: 0 only if every run has exactly the saved trajectory."""
    try:
        x = experiment.load(path)
    except (ValueError, CheckpointError) as e:
        sys.exit(f"error: {e}")
    print(f"{x.name}: {x.setup.label()}. Saved {x.created}{''.join(f', {c}' for c in x.changed)}")
    done = x.drive()
    for i, r in enumerate(done):
        came = "" if r["parent"] is None else f"from {r['parent']}: "
        print(f"  {i}. {came}{r['label']}: {r['text']}")
    print(f"{len(done)} runs. " + ", ".join(f"{words}: {sum(r['level'] == k for r in done)}" for k, words in LEVELS.items()))
    return int(any(r["level"] != "exact" for r in done))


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
    done, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(min(a.workers, max(len(todo), 1))) as ex:
        for i, r in enumerate(ex.map(again, [(c, () if a.all else (0.0, 0.5, 0.9)) for c in todo], chunksize=12 if a.every == 1 and "pushes" in (a.all or ()) else 1)):  # the pushes at one place share their undisturbed run
            done.append(r)
            if not a.all or not as_saved(r):
                print(f"{r['title']}  [{r['case']}]\n    against the saved row: {r['text']}")
                for b in r["branches"]:
                    print(f"    branched at {b['at'] * 0.05:.2f} s without a change: " + (f"the same to the last bit, {b['steps']} control intervals, {b['numbers']} numbers" if b["same"] else f"DIFFERENT, first at {b['first']}"))
            elif (i + 1) % 50 == 0:
                print(f"{i + 1} of {len(todo)}", flush=True)
    print(summary(done, time.perf_counter() - t0))
    return int(not all(map(as_saved, done)))
