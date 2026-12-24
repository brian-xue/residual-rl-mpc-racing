"""Cells added to step 2A-0 while it was being driven (docs/phase2_step2a0.md, "Added during the runs"), for four reasons:

1. The planned shares started at 0.70, and at friction 0.8 and 1.0 that is already too fast. The Phase I cap is a share of 0.60 and 0.48.
2. A strategy may have 4 more failed starts of 400 at whichever level it likes, but the planned stages go on only with cells that have at most
   1 more of 100 at their own level. The step 1 plans have flying laps anyway, so the search would have favored them.
3. In step 1, 14 m/s has flying laps for SlipMPC and s2 only. Without those of s0 and s1 no residual strategy could use it.
4. A planner that can only tell low from high grip drives one plan at friction 0.8 and at 1.0. Shares of the grip mean different speeds there,
   so the plans for 0.8 are driven at 1.0 as well (stages twins and twin_stints).

    PYTHONPATH=. uv run python results/phase2/step2a0_added.py [workers]                    # all stages, after those of pilot.oracle
    PYTHONPATH=. uv run python results/phase2/step2a0_added.py val c0.65_v8.4@0.8 ...       # named cells on the validation tracks

Same plans, driving and counting as ``pilot.oracle``; results in step2a0_added/ and step2a0_val/.
"""

import json
import pathlib
import re
import sys

import pandas as pd

from pilot import bench, oracle, score, telemetry
from pilot.checkpoints import sha256

HERE = pathlib.Path(__file__).parent
OUT, VAL = HERE / "step2a0_added", HERE / "step2a0_val"
SHARES = {0.8: (0.65,), 1.0: (0.50, 0.55, 0.60, 0.65)}
TWINS = {0.65: 0.52, 0.70: 0.56, 0.75: 0.60}  # share at friction 0.8: the share at 1.0 with the same cap in m/s^2
STAGES = ("cap", "both", "fixed_cap", "longitudinal", "stints", "twins", "twin_stints")
MUS, SPEEDS = bench.spec()["mu_scale"]["main"], oracle.spec()["v_cap"]
BUDGET = 4 * oracle.spec()["rules"]["overall_points"]  # more failed starts of 400 that a strategy may have


def register():
    """All plans of ``pilot.oracle`` and the added shares, in this process."""
    oracle.register()
    shares = {**SHARES, 1.0: sorted({*SHARES[1.0], *TWINS.values()})}
    more = [(f"c{s:.2f}_v{v:g}{x}", mu) for mu, ss in shares.items() for s in ss for v in SPEEDS for x in ("", "_x")]
    bench.add_plans({oracle.tag(n, mu): oracle.limits(n, mu) for n, mu in more}, start=dict(beyond_grip="nearest"))


def load() -> dict:
    """Step 1, the planned stages and the added ones, in one set of tables."""
    parts = [oracle.load(HERE / "step2a0"), *(bench.load(OUT / s) for s in STAGES if (OUT / s / "laps.csv.gz").exists() or (OUT / s / "stints.csv.gz").exists())]
    r = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in ("laps", "p2", "stints", "sectors", "profile", "inputs") if any(k in p for p in parts)}
    for k, d in r.items():  # at the lowest friction f0.70 is c0.70, and oracle.at_level gives those runs both names; the stage "stints" drove two of them twice
        twice = (d.mu_scale == oracle.LOW) & d.plan.str.startswith("f") & ("c" + d.plan.str[1:]).isin(d.plan[d.mu_scale == oracle.LOW].unique())
        r[k] = d[~twice]
    return r


def within(runs) -> dict:
    """Per friction level, the cells that a strategy could use: laps no worse, at most BUDGET more failures in P2-screened, every seed.
    One row per plan, family and controller."""
    out = {}
    for mu in MUS:
        j = oracle.judge(runs, mu)
        j = j[j.plan.isin(oracle.spec()["top_speed_only"]) | j.plan.map(lambda p: bool(oracle.NAME.fullmatch(p)))]
        j = j.assign(more=j.screened - j.screened_ref, more_raw=j.raw - j.raw_ref)
        ok = (j.laps_ok & (j.more <= BUDGET)).groupby([j.plan, j.family]).transform("all")
        out[mu] = j[ok]
    return out


def driven(runs, kind) -> set:
    """(plan, friction, controller) with runs of this kind."""
    return {(p, mu, c) for mu in MUS for p, c in oracle.at_level({kind: runs[kind]}, mu)[kind][["plan", "controller"]].drop_duplicates().itertuples(index=False)}


def undominated(d) -> list[str]:
    """Plans of one level and family for which no other plan is at least as fast with no more failures in either set, for every seed."""
    gain = d.groupby("plan").lap_gain.min()
    fails = d.set_index(["plan", "controller"])[["more", "more_raw"]].unstack("controller")
    names = sorted(gain.index)
    as_good = lambda a, b: gain[a] >= gain[b] and bool((fails.loc[a] <= fails.loc[b]).all())  # noqa: E731
    return [p for i, p in enumerate(names) if not any(as_good(q, p) and (not as_good(p, q) or k < i) for k, q in enumerate(names) if q != p)]


def cells_of(stage: str) -> list[tuple[str, float]]:
    if stage == "cap":
        return [(f"c{s:.2f}_v{SPEEDS[0]:g}", mu) for mu, shares in SHARES.items() for s in shares]
    runs = load()
    good = within(runs)
    done = driven(runs, "stints" if "stints" in stage else "laps")
    have = lambda p, mu: (p, mu) == ("c0.80_v8.4", oracle.LOW) or all((p, mu, c) in done for c in bench.spec()["controllers"])  # the first is Phase I  # noqa: E731
    of = lambda mu, fam: good[mu][good[mu].family == fam]  # noqa: E731
    fixed = lambda p: p[0] == "f" and float(p[1:5]) < 0.80  # noqa: E731
    if stage == "both":  # higher top speeds for every share that a strategy could use at 8.4 m/s
        want = [(f"{p[:5]}_v{v:g}", mu) for mu in MUS for p in good[mu].plan.unique() if re.fullmatch(r"c\d\.\d\d_v8\.4", p) for v in SPEEDS[1:]]
    elif stage == "fixed_cap":  # fixed plans that could be used at 0.6: at the other levels
        want = [(p, mu) for p in good[oracle.LOW].plan.unique() if fixed(p) for mu in MUS[1:]]
    elif stage == "longitudinal":  # harder braking and accelerating for the fastest cell of every level and family
        c = lambda mu, fam: of(mu, fam)[of(mu, fam).plan.str.fullmatch(r"c\d\.\d\d_v[\d.]+")]  # noqa: E731
        want = [(c(mu, fam).groupby("plan").lap_gain.min().idxmax() + "_x", mu) for mu in MUS[1:] for fam in score.FAMILIES if len(c(mu, fam))]
    elif stage.startswith("twin"):  # the plans for 0.8 at 1.0; flying laps if one family could use the same plan at both
        twin = lambda p: f"c{TWINS[float(p[1:5])]:.2f}{p[5:]}"  # noqa: E731
        pairs = [(p, twin(p), fam) for fam in score.FAMILIES for p in of(0.8, fam).plan.unique() if re.fullmatch(r"c0\.(65|70|75)_v[\d.]+", p)]
        if stage == "twins":
            want = [(q, 1.0) for _, q, _ in pairs]
        else:
            more = lambda mu, fam, p: of(mu, fam)[of(mu, fam).plan == p].set_index("controller").more  # noqa: E731
            want = [c for p, q, fam in pairs if len(b := more(1.0, fam, q)) and (more(0.8, fam, p) + b <= BUDGET).all() for c in ((p, 0.8), (q, 1.0))]
    else:  # flying laps: cells chosen per level unless another one is as good or better, and fixed plans that could pass as a whole
        want = [(p, mu) for mu in MUS for fam in score.FAMILIES for p in undominated(of(mu, fam)[~of(mu, fam).plan.str.startswith("f")])]
        for fam in score.FAMILIES:
            for p in filter(fixed, of(oracle.LOW, fam).plan.unique()):
                d = [of(mu, fam)[of(mu, fam).plan == p].set_index("controller").more for mu in MUS]
                want += [(p, mu) for mu in MUS] if all(len(x) for x in d) and (sum(d) <= BUDGET).all() else []
    return [c for c in dict.fromkeys(want) if not have(*c)]


def parse(cell: str) -> tuple[str, float, str]:
    """c0.70_v14@0.8 or c0.70_v14@0.8:residual -> plan, friction, family ("" for both)."""
    p, _, rest = cell.partition("@")
    mu, _, fam = rest.partition(":")
    if fam not in ("", *score.FAMILIES):
        sys.exit(f"error: no family {fam!r}, there are {', '.join(score.FAMILIES)}")
    return p, float(mu), fam


def family(controller: str) -> str:
    return "SlipMPC" if controller == "slip-mpc" else "residual"


def drive(cells, kinds, tracks: str, out: pathlib.Path, workers=8):
    """``cells``: (plan, friction) or (plan, friction, family)."""
    if out.exists():
        sys.exit(f"error: {out} exists")
    print(f"{out.parent.name}/{out.name}: {len(cells)} cells: " + " ".join(oracle.tag(*c[:2]) for c in cells), flush=True)
    info = dict(git=telemetry._git(), settings=oracle.spec(), added_shares={str(k): v for k, v in SHARES.items()}, scenarios=sha256(bench.DIR / "manifest.json"), tracks=tracks, cells=cells,
                code={f: sha256(oracle.ROOT / f) for f in ("results/phase2/step2a0_added.py", "pilot/oracle.py", *bench.FROZEN)})
    want = {oracle.tag(n, mu): mu for n, mu, *_ in cells}
    only = {(oracle.tag(n, mu), f) for n, mu, *fam in cells for f in ([fam[0]] if fam and fam[0] else score.FAMILIES)}
    jobs = [j for j in bench.make_jobs(kinds, list(want), bench.available(bench.spec()["controllers"]), bench.spec()["tracks"][tracks]) if j["mu_scale"] == want[j["plan"]] and (j["plan"], family(j["controller"])) in only]
    if tracks == "dev":  # some controllers may have been driven before
        done = {k: driven(load(), k) for k in kinds}
        jobs = [j for j in jobs if (j["plan"].split("@")[0], j["mu_scale"], j["controller"]) not in done[j["kind"]]]
    res = bench.drive(jobs, workers, setup=register) if jobs else {}
    out.mkdir(parents=True)
    bench.save({k: d.assign(plan=d.plan.str.split("@").str[0]) for k, d in res.items()}, out)
    (out / "run.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "val":
        w = int(a[a.index("-w") + 1]) if "-w" in a else 8
        drive([parse(c) for c in a[1:] if "@" in c], ["laps", "p2", "stints"], "val", VAL, w)
    else:
        for s in STAGES:
            if (OUT / s).exists():
                print(s, "has been driven")
            else:
                drive(cells_of(s), ["stints"] if "stints" in s else ["laps", "p2"], "dev", OUT / s, int(a[0]) if a else 8)
