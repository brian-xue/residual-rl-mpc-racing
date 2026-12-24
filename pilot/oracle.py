"""Speed plans that know the friction: Phase II, step 2A-0 (docs/phase2_step2a0.md, configs/phase2_step2a0.yaml).

    uv run python -m pilot.oracle plans                                         # planned lap times; nothing is driven
    uv run python -m pilot.oracle run cap --out results/phase2/step2a0          # one stage; the later ones read the earlier ones
    uv run python -m pilot.oracle run both --out results/phase2/step2a0         # then fixed_cap, longitudinal, stints
    uv run python -m pilot.oracle drive c0.80_v8.4@0.8 c0.80_v8.4@1 --tracks val --out results/phase2/step2a0_val   # named cells

PRIVILEGED: ``limits`` turns the TRUE friction into speed-plan limits. That is the only place where it goes. SlipMPC, the policy, their
inputs, the plant and the actuators are those of Phase I. The friction is constant within a run, so a strategy that picks a plan per
friction level is put together afterwards from single cells (one plan at one friction level).
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import bench, score, telemetry  # noqa: E402
from .checkpoints import sha256  # noqa: E402
from .closedloop import ROOT  # noqa: E402
from .sim import NOMINAL_PARAMS  # noqa: E402

CONFIG = ROOT / "configs/phase2_step2a0.yaml"
STEP1 = [ROOT / "results/phase2" / f for f in ("step1_dev", "step1_dev_stints", "step1_dev_stints_v10", "step1_dev_stints_v14")]
GRIP = NOMINAL_PARAMS["mu"] * 9.81  # [m/s^2] at friction 1.0
LOW = 0.6  # the friction the Phase I plan is made for
NAME = re.compile(r"(?P<kind>[cf])(?P<share>\d\.\d\d)_v(?P<v>[\d.]+)(?P<x>_x)?")
STAGES = ("cap", "both", "fixed_cap", "longitudinal", "stints")
_C: dict = {}


def spec() -> dict:
    if "spec" not in _C:
        _C["spec"] = yaml.safe_load(CONFIG.read_text())
    return _C["spec"]


# ------------------------------------------------------------------------------------------------ plans
def limits(name: str, mu: float) -> dict:
    """Speed-plan limits of a plan at the TRUE friction ``mu`` (names: configs/phase2_step2a0.yaml). c0.80_v8.4 at 0.6 is Phase I."""
    if name in bench.plans():
        return dict(bench.plans()[name])
    m = NAME.fullmatch(name)
    if not m:
        raise ValueError(f"unknown plan {name!r}")
    ax = 4.0 * (mu / LOW if m["x"] else 1.0)
    return dict(a_lat_cap=round(float(m["share"]) * (mu if m["kind"] == "c" else LOW) * GRIP, 5), v_cap=float(m["v"]), a_acc=ax, a_dec=ax)


def tag(name: str, mu: float) -> str:
    return f"{name}@{mu:g}"


def names() -> list[str]:
    c = spec()
    return [f"{k}{s:.2f}_v{v:g}{x}" for k, xs in (("c", ("", "_x")), ("f", ("",))) for x in xs for s in c["cap_share"] for v in c["v_cap"]]


def register():
    """Makes ``pilot.bench`` and ``pilot.disturb`` know every plan here, in this process. A plan is made for one friction level, so its
    name carries it (c0.80_v10@0.8) until the tables are saved."""
    bench.add_plans({tag(n, mu): limits(n, mu) for n in (*spec()["top_speed_only"], *names()) for mu in bench.spec()["mu_scale"]["main"]}, start=dict(beyond_grip="nearest"))


def plan_times(tracks=None) -> pd.DataFrame:
    """Planned gain in percent against the Phase I plan, mean over the tracks. No car involved."""
    tks = [bench.bench_track(t) for t in tracks or bench.spec()["tracks"]["dev"]]
    time = lambda tk, z: float(np.sum(tk.ref.ds / bench.speeds(bench.with_plan(tk, z))[0]))  # noqa: E731
    ref = [time(tk, bench.plans()[bench.reference_plan()]) for tk in tks]
    out = []
    for mu in bench.spec()["mu_scale"]["main"]:
        for n in (*spec()["top_speed_only"], *names()):
            out.append(dict(plan=n, mu_scale=mu, cap=limits(n, mu).get("a_lat_cap"), gain=100 * float(np.mean([1 - time(tk, limits(n, mu)) / r for tk, r in zip(tks, ref)]))))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ runs
def drive(cells: list[tuple[str, float]], kinds, tracks=None, controllers=None, workers=8) -> dict:
    """``cells``: (plan, friction). The tables of ``pilot.bench`` with the plain plan names."""
    ctl, tracks = bench.available(controllers or bench.spec()["controllers"]), tracks or bench.spec()["tracks"]["dev"]
    want = {tag(n, mu): mu for n, mu in cells}
    jobs = [j for j in bench.make_jobs(kinds, list(want), ctl, tracks) if j["mu_scale"] == want[j["plan"]]]
    res = bench.drive(jobs, workers, setup=register)
    return {k: d.assign(plan=d.plan.str.split("@").str[0]) for k, d in res.items()}


def load(folder) -> dict:
    """Step 1 on the development tracks and every stage driven so far, in one set of tables."""
    parts = [*map(bench.load, STEP1), *(bench.load(f) for f in (pathlib.Path(folder) / s for s in STAGES) if f.exists())]
    out = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in ("laps", "p2", "stints", "sectors", "profile", "inputs") if any(k in p for p in parts)}
    return out


def at_level(runs: dict, mu: float) -> dict:
    """The tables at one friction level. At 0.6 some plans are the same under two names and are only driven once: a fixed plan f… is c…,
    and c0.80 is the cap of step 1."""
    out = {}
    for k, d in runs.items():
        d = d[d.mu_scale == mu]
        if mu == LOW:
            step1 = {f"v{v:g}_a4_b4": f"c0.80_v{v:g}" for v in spec()["v_cap"][1:]}
            d = pd.concat([d, d[d.plan.isin(list(step1))].assign(plan=lambda x: x.plan.map(step1))], ignore_index=True)
            d = pd.concat([d, d[d.plan.str.fullmatch(r"c\d\.\d\d_v[\d.]+")].assign(plan=lambda x: "f" + x.plan.str[1:])], ignore_index=True)
        out[k] = d
    return out


def judge(runs: dict, mu: float, plans=None) -> pd.DataFrame:
    """Every plan driven at one friction level against Phase I at the same level: one row per plan and controller (``pilot.score.gates``)."""
    ref, lv = bench.reference_plan(), at_level(runs, mu)
    have = set(lv["stints"].plan) if "stints" in lv else set()
    rows = []
    for p in plans or lv["laps"].plan.unique():
        r = lv if p in have else {k: lv[k] for k in ("laps", "p2")}
        rows += [dict(mu_scale=mu, **score.gates(r, p, c, ref)) for c in bench.spec()["controllers"]]
    return pd.DataFrame(rows).assign(family=lambda d: np.where(d.controller == "slip-mpc", "SlipMPC", "residual"))


def eligible(j: pd.DataFrame, rules=("laps_ok", "screened_ok")) -> pd.DataFrame:
    """(plan, family) pairs of one friction level that pass ``rules`` for every member of the family; ``gain`` is that of the worst seed."""
    g = j.groupby(["mu_scale", "plan", "family"])
    ok = g[list(rules)].all().all(axis=1)
    return pd.DataFrame(dict(ok=ok, gain=g.gain.min().where(g.gain.count() == g.size()), lap_gain=g.lap_gain.min())).reset_index()


def cells_of(stage: str, runs: dict) -> list[tuple[str, float]]:
    """What a stage drives, from the results of the stages before it (rules: configs/phase2_step2a0.yaml, stages)."""
    c, mus = spec(), bench.spec()["mu_scale"]["main"]
    name = lambda k, s, v, x="": f"{k}{s:.2f}_v{v:g}{x}"  # noqa: E731
    slow, fast = c["v_cap"][0], c["v_cap"][1:]
    if stage == "cap":
        return [(name("c", s, slow), mu) for mu in mus for s in c["cap_share"]]
    good = {mu: (e := eligible(judge(runs, mu)))[e.ok.astype(bool)] for mu in mus}
    if stage == "both":
        phase1 = (LOW, 0.8)  # driven in step 1 under its own name
        return [(name("c", s, v), mu) for mu in mus for s in c["cap_share"] if name("c", s, slow) in set(good[mu].plan) and (mu, s) != phase1 for v in fast]
    if stage == "fixed_cap":
        return [(name("f", s, v), mu) for s in c["cap_share"] if s < 0.8 for v in c["v_cap"] if name("f", s, v) in set(good[LOW].plan) for mu in mus if mu != LOW]
    if stage == "longitudinal":
        out = []
        for mu in mus:
            if mu == LOW:
                continue
            for fam in score.FAMILIES:
                g = good[mu][(good[mu].family == fam) & good[mu].plan.str.fullmatch(r"c\d\.\d\d_v[\d.]+")].sort_values("lap_gain", ascending=False)
                out += [(g.plan.iloc[0] + "_x", mu)] if len(g) else []
        return list(dict.fromkeys(out))
    if stage == "stints":  # flying laps for every new cell that passes laps and P2-screened for one family at least
        done = {(p, mu) for mu in mus for p in at_level({"stints": runs["stints"]}, mu)["stints"].plan.unique()} if "stints" in runs else set()
        new = lambda p: p not in bench.plans() or p in c["top_speed_only"]  # noqa: E731
        return [(p, mu) for mu in mus for p in good[mu].plan.unique() if new(p) and (p, mu) not in done and not (mu == LOW and p[0] == "f")]
    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.oracle", description="Phase II, step 2A-0: speed plans that know the true friction (privileged).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plans", help="planned gain of every plan at every friction level; nothing is driven")
    r = sub.add_parser("run", help="drive one stage on the development tracks")
    r.add_argument("stage", choices=STAGES)
    r.add_argument("--out", required=True, help="folder of all stages")
    r.add_argument("--workers", type=int, default=8)
    d = sub.add_parser("drive", help="drive named cells, plan@friction")
    d.add_argument("cells", nargs="+")
    d.add_argument("--tracks", choices=("dev", "val"), default="dev")
    d.add_argument("--kinds", nargs="+", default=["laps", "p2", "stints"])
    d.add_argument("--out", required=True)
    d.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "plans":
        t = plan_times()
        return print(t.pivot(index="plan", columns="mu_scale", values="gain").reindex([*spec()["top_speed_only"], *names()]).round(1).to_string())
    out = pathlib.Path(a.out) / a.stage if a.cmd == "run" else pathlib.Path(a.out)
    if out.exists():
        sys.exit(f"error: {out} exists")
    if a.cmd == "run":
        cells, kinds, tracks = cells_of(a.stage, load(a.out) if a.stage != "cap" else {}), ["stints"] if a.stage == "stints" else ["laps", "p2"], "dev"
    else:
        cells, kinds, tracks = [(p, float(mu)) for p, _, mu in (c.partition("@") for c in a.cells)], a.kinds, a.tracks
    print(f"{a.cmd} {getattr(a, 'stage', '')}: {len(cells)} cells: " + " ".join(tag(*c) for c in cells), flush=True)
    info = dict(git=telemetry._git(), settings=spec(), scenarios=sha256(bench.DIR / "manifest.json"), tracks=tracks, cells=cells, code={f: sha256(ROOT / f) for f in ("pilot/oracle.py", *bench.FROZEN)})
    res = drive(cells, kinds, bench.spec()["tracks"][tracks], workers=a.workers)
    out.mkdir(parents=True)
    bench.save(res, out)
    (out / "run.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    main()
