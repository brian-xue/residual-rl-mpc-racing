"""Smaller corner speed-ups at friction 0.8 and 1.0: cells added to step 2A-0 after its first stage (docs/phase2_step2a0.md, "Added after the
first stage"). The planned shares started at 0.70 and failed there; the Phase I cap is a share of 0.60 and 0.48.

    PYTHONPATH=. uv run python results/phase2/step2a0_fine.py             # cap, then both, then stints, by the rules of the planned stages

Changes nothing in pilot.oracle: same plans, same driving, same rules, own folder (step2a0_fine/).
"""

import json
import pathlib
import sys

import pandas as pd

from pilot import bench, oracle, telemetry
from pilot.checkpoints import sha256

HERE = pathlib.Path(__file__).parent
OUT = HERE / "step2a0_fine"
SHARES = {0.8: (0.65,), 1.0: (0.50, 0.55, 0.60, 0.65)}
STAGES = ("cap", "both", "stints")


def load() -> dict:
    """Step 1, the planned stages and the added ones, in one set of tables."""
    parts = [oracle.load(HERE / "step2a0"), *(bench.load(OUT / s) for s in STAGES if (OUT / s / "run.json").exists())]
    return {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in ("laps", "p2", "stints", "sectors", "profile", "inputs") if any(k in p for p in parts)}


def cells_of(stage: str) -> list[tuple[str, float]]:
    """The rules of ``pilot.oracle.cells_of``, for the added shares only."""
    if stage == "cap":
        return [(f"c{s:.2f}_v8.4", mu) for mu, shares in SHARES.items() for s in shares]
    runs, out = load(), []
    for mu, shares in SHARES.items():
        e = oracle.eligible(oracle.judge(runs, mu))
        good = set(e[e.ok.astype(bool)].plan)
        for s in shares:
            if stage == "both":
                out += [(f"c{s:.2f}_v{v:g}", mu) for v in oracle.spec()["v_cap"][1:] if f"c{s:.2f}_v8.4" in good]
            else:
                out += [(p, mu) for v in oracle.spec()["v_cap"] if (p := f"c{s:.2f}_v{v:g}") in good]
    return out


def main():
    for stage in STAGES:
        if (OUT / stage / "run.json").exists():
            print(stage, "has been driven")
            continue
        cells, kinds = cells_of(stage), ["stints"] if stage == "stints" else ["laps", "p2"]
        print(f"{stage}: {len(cells)} cells: " + " ".join(oracle.tag(*c) for c in cells), flush=True)
        if not cells:
            continue
        info = dict(git=telemetry._git(), settings=oracle.spec(), shares={str(k): v for k, v in SHARES.items()}, scenarios=sha256(bench.DIR / "manifest.json"), tracks="dev", cells=cells,
                    code={f: sha256(oracle.ROOT / f) for f in ("pilot/oracle.py", *bench.FROZEN)})
        res = oracle.drive(cells, kinds, bench.spec()["tracks"]["dev"], workers=int(sys.argv[1]) if len(sys.argv) > 1 else 8)
        (OUT / stage).mkdir(parents=True)
        bench.save(res, OUT / stage)
        (OUT / stage / "run.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    main()
