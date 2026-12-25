"""Drives saved failures of Phase II again and checks everything that the console relies on. No window, no server.

    uv run python -m pilot.session                       # the demo cases: same as saved? same when branched without a change? (about 10 s)
    uv run python -m pilot.session --all laps            # every failed single lap of the final evaluation, compared with its saved row
    uv run python -m pilot.session --all p2 --lines L2   # the same for disturbed starts, on one line

Exit code 1 if anything is different. Cases that need a policy file are skipped without it, and that is said.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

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
    out = dict(case=case, title=title(row), same=r["same"], numbers=r["compared"], different=r["different"], branches=[])
    for share in places:
        k = round(share * len(run.frames))
        b, before = branch(run, Change(at=k))
        b.advance()
        whole = compare(run, b)
        out["branches"].append(dict(at=k, same=before["identical"] and whole["identical"], steps=whole["steps"], numbers=sum(whole["numbers"].values()), first=before["first"] or whole["first"]))
    return {**out, "seconds": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m pilot.session", description="Drive saved failures of Phase II again and compare.")
    ap.add_argument("--all", choices=KINDS, help="every failed run of this kind instead of the demo cases")
    ap.add_argument("--lines", nargs="+", default=["L0", "L2"], choices=["L0", "L2"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.all:
        d = table()
        d = d[(d.kind == a.all) & d.line.isin(a.lines)]
        rows = list(zip(d.case, d.controller))
    else:
        rows = [(c, DEMO[c]["controller"]) for c in DEMO]
    have = available_seeds()
    todo = [c for c, who in rows if ":" not in who or int(who.split(":")[1]) in have]
    if skipped := len(rows) - len(todo):
        print(f"skipped: {skipped} of {len(rows)} cases need a policy file that is not on this computer (docs/reproducing.md, 'Get the policy')")
    bad, t0 = 0, time.perf_counter()
    with ProcessPoolExecutor(min(a.workers, max(len(todo), 1))) as ex:
        for i, r in enumerate(ex.map(again, [(c, () if a.all else (0.0, 0.5, 0.9)) for c in todo])):
            ok = r["same"] and all(b["same"] for b in r["branches"])
            bad += not ok
            if not a.all or not ok:
                print(f"{r['title']}\n    against the saved row: {r['numbers'] - len(r['different'])} of {r['numbers']} values the same{'' if r['same'] else ', different: ' + ', '.join(r['different'])}")
                for b in r["branches"]:
                    print(f"    branched at {b['at'] * 0.05:.2f} s without a change: " + (f"the same to the last bit, {b['steps']} control intervals, {b['numbers']} numbers" if b["same"] else f"DIFFERENT, first at {b['first']}"))
            elif (i + 1) % 50 == 0:
                print(f"{i + 1} of {len(todo)}", flush=True)
    print(f"{len(todo) - bad} of {len(todo)} cases are the same, {time.perf_counter() - t0:.0f} s")
    return int(bad > 0)
