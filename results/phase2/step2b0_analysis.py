"""Tables and figures of docs/phase2_step2b0.md, from the saved runs of the line test and of steps 1 and 1.5. Drives nothing.

    PYTHONPATH=. uv run python results/phase2/step2b0_analysis.py

"Today's Phase I" is the Phase I plan on the Phase I line, same controller. Rule and expectations: configs/phase2_step2b0.yaml.
step2b0_val_analysis.py uses the same functions for the validation tracks, where fewer plans, places and references were driven.
"""

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE)]
from step15_analysis import CASE, CTL, GRID, INK, MUTED, interval, main_set  # noqa: E402

from pilot import bench, oracle, room, score  # noqa: E402

FIG = HERE.parents[1] / "docs/assets/phase2"
REF, TEN = room.spec()["plans"][:2]
NEW_REF, NEW_TEN = room.on_new_line(REF), room.on_new_line(TEN)
ORDER = [*room.spec()["plans"], *map(room.on_new_line, room.spec()["plans"])]
MUS = bench.spec()["mu_scale"]["main"]
FAMS = {"SlipMPC": [c for c in CTL if c == "slip-mpc"], "residual": [c for c in CTL if c != "slip-mpc"]}
COMPARE = {  # name: (reference, candidate)
    "10 m/s on the new line, against Phase I": (REF, NEW_TEN),
    "10 m/s on the Phase I line, against Phase I": (REF, TEN),
    "8.4 m/s on the new line, against Phase I": (REF, NEW_REF),
    "new line instead of the Phase I line, at 10 m/s": (TEN, NEW_TEN),
    "10 instead of 8.4 m/s, on the new line": (NEW_REF, NEW_TEN),
}
OLD_LINE, NEW_LINE = "#8a8a84", "#4a3aa7"  # orange and blue are SlipMPC and the residual in this repository
family = lambda c: "SlipMPC" if c == "slip-mpc" else "residual"  # noqa: E731
there = lambda d: [p for p in ORDER if p in set(d.plan)]  # noqa: E731  (the plans that were driven, Phase I first)
compare = lambda d: {n: (a, b) for n, (a, b) in COMPARE.items() if {a, b} <= set(d.plan)}  # noqa: E731


def load(new=HERE / "step2b0", old=oracle.STEP1) -> dict:
    """The plans on both lines, main friction levels."""
    parts, out = [*map(bench.load, old), bench.load(new)], {}
    for k in ("laps", "p2", "stints", "sectors", "inputs"):
        d = pd.concat([p[k] for p in parts if k in p], ignore_index=True)
        out[k] = d[d.plan.isin(ORDER) & d.mu_scale.isin(MUS)]
    return out


# ------------------------------------------------------------------------------------------------ the rule
def verdict(runs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per plan and family, one per controller), each against today's Phase I."""
    d = pd.DataFrame([dict(family=family(c), **score.gates(runs, p, c, REF)) for p in there(runs["p2"])[1:] for c in CTL])
    least, out = room.spec()["min_gain_percent"], []
    for (p, f), g in d.groupby(["plan", "family"], sort=False):
        checks = {"laps": g.laps_ok.all(), "P2-screened": g.screened_ok.all(), "P2-raw": g.raw_ok.all(), "flying-lap runs": g.stints_ok.all()}
        if p != NEW_REF:  # the rule asks the 10 m/s plan for a gain, not the 8.4 m/s one
            checks["gain"] = g.gain.min() >= least
        fails = [n for n, ok in checks.items() if not ok]
        out.append(dict(plan=p, family=f, passes=not fails, fails=", ".join(fails), worst_gain=g.gain.min(), more_screened=int((g.screened - g.screened_ref).max()), more_raw=int((g.raw - g.raw_ref).max())))
    return pd.DataFrame(out), d


def changes(runs) -> pd.DataFrame:
    """Runs that fail only on one side, start by start."""
    rows = []
    for name, (a, b) in compare(runs["p2"]).items():
        for kind, d in (("laps", runs["laps"]), *((f"P2-{k}", d) for k, d in score.p2_sets(runs["p2"]).items()), ("flying-lap runs", runs["stints"])):
            for c in CTL:
                m = score.paired(score.pick(d, a, c), score.pick(d, b, c))
                rows.append(dict(comparison=name, kind=kind, controller=c, runs=len(m), failed_ref=int((~m.safe_ref).sum()), failed=int((~m.safe).sum()), new=int((m.safe_ref & ~m.safe).sum()), saved=int((~m.safe_ref & m.safe).sum())))
    return pd.DataFrame(rows)


def by_friction(runs) -> pd.DataFrame:
    d = pd.concat([x.assign(set=k) for k, x in score.p2_sets(runs["p2"]).items()]).assign(family=lambda x: x.controller.map(family))
    t = d.groupby(["set", "family", "mu_scale", "plan"]).safe.agg(runs="size", failed=lambda x: int((~x).sum())).reset_index()
    return t.pivot(index=["set", "family", "mu_scale", "runs"], columns="plan", values="failed")[there(d)].reset_index()


# ------------------------------------------------------------------------------------------------ is it the room?
def kinds_of_starts() -> pd.DataFrame:
    """Every raw start by what the PHASE I line is like there: is the 10 m/s plan faster than 8.4 m/s, and does the line come within 35 cm of
    a wall in the next 10 m? Also the room towards which the new line gives on the same stretch."""
    c, out = room.spec()["line"], []
    for t in room.spec()["tracks"]:
        old, new = bench.bench_track(t), room.new_track(t)
        near = {k: np.minimum(*room.room(tk)) for k, tk in (("old", old), ("new", new))}
        d = bench.load_scenarios()["p2_draws"]
        d = d[(d.track == t) & d.raw]
        v = bench.speeds(bench.with_plan(old, bench.plans()[TEN]))[0]
        n, moved = int(round(c["ahead_m"] / old.ref.ds)), room.on_line(new, d)
        ahead = lambda tk, z, s: float(z[(int(tk.ref.idx(s)) + np.arange(n + 1)) % tk.ref.n].min())  # noqa: E731
        out.append(pd.DataFrame(dict(track=t, scenario=d.draw, fast=v[old.ref.idx(d.s.to_numpy())] > bench.plans()[REF]["v_cap"] + 1e-3, room_old=[ahead(old, near["old"], s) for s in d.s], room_new=[ahead(new, near["new"], s) for s in moved.s])))
    d = pd.concat(out, ignore_index=True)
    wall = d.room_old < c["room_m"] - 1e-9
    return d.assign(kind=np.select([d.fast & wall, d.fast], ["fast, wall near", "fast, no wall near"], "not faster"))


def by_place(runs, starts) -> pd.DataFrame:
    """Failed raw starts by kind of start, all controllers of a family together."""
    d = score.p2_sets(runs["p2"])["raw"].merge(starts[["track", "scenario", "kind"]].rename(columns=dict(kind="where")), on=["track", "scenario"], validate="many_to_one").assign(family=lambda x: x.controller.map(family))
    t = d.groupby(["family", "where", "plan"]).safe.agg(runs="size", failed=lambda x: int((~x).sum())).reset_index()
    t = t.pivot(index=["family", "where", "runs"], columns="plan", values="failed")[there(d)].reset_index()
    drop = t[TEN] - t[NEW_TEN]
    return t.assign(starts=t.runs / t.family.map({f: len(c) for f, c in FAMS.items()}), drop_at_10=drop, share_of_drop=100 * drop / drop.groupby(t.family).transform("sum"))


def still_failing(runs, starts) -> pd.DataFrame:
    """Every start that fails at 10 m/s on the new line, with the controllers it fails for and what today's Phase I does there."""
    d = runs["p2"]
    a = d[d.plan == REF].set_index(["track", "controller", "scenario"]).safe
    f = d[(d.plan == NEW_TEN) & ~d.safe]
    f = f.assign(fails_phase1=[not a[k] for k in zip(f.track, f.controller, f.scenario)])
    g = f.groupby(["track", "scenario", "mu_scale", "raw", "screened"]).agg(controllers=("controller", lambda x: " ".join(sorted(x))), where_failed=("fail_sector", lambda x: "/".join(sorted(set(x)))), failure=("failure", lambda x: "/".join(sorted(set(x)))),
                                                                          new_for=("fails_phase1", lambda x: int((~x).sum()))).reset_index()
    return g.merge(starts, on=["track", "scenario"], how="left").sort_values(["track", "scenario"])


# ------------------------------------------------------------------------------------------------ pace
def pace(runs) -> pd.DataFrame:
    """Flying laps per track against today's Phase I, and what the plans alone promise."""
    g = {x["track"]: x for x in room.frozen()["geometry"]}
    t0, side = {t: x["phase1"][f"plan_time_{REF}"] for t, x in g.items()}, {**{p: ("phase1", p) for p in room.spec()["plans"]}, **{room.on_new_line(p): ("new", p) for p in room.spec()["plans"]}}
    planned = {q: {t: x[side[q][0]][f"plan_time_{side[q][1]}"] for t, x in g.items()} for q in there(runs["stints"])[1:]}
    rows = []
    for p, times in planned.items():
        for t in (*g, "mean"):
            z = dict(plan=p, track=t, planned=np.mean([100 * (1 - times[k] / t0[k]) for k in g]) if t == "mean" else 100 * (1 - times[t] / t0[t]))
            for c in CTL:
                a, b = (score.pick(runs["stints"], q, c) for q in (REF, p))
                x = score.pace(a if t == "mean" else a[a.track == t], b if t == "mean" else b[b.track == t])
                z.update({c: x["percent"], f"{c} cells": f"{x['cells']} of {x['cells_total']}"})
            rows.append(z)
    return pd.DataFrame(rows)


def inputs(runs) -> pd.DataFrame:
    """Policy inputs outside the range seen in training: the largest share of steps of any single input."""
    d = runs["inputs"]
    g = d.groupby(["plan", "controller", "input"])[["steps", "below", "above"]].sum()
    s = (100 * (g.below + g.above) / g.steps).reset_index(name="percent").sort_values("percent", ascending=False)
    return s.drop_duplicates(["plan", "controller"]).sort_values(["controller", "plan"])


def car_and_line(runs) -> pd.DataFrame:
    """How well the car keeps to each line on safe undisturbed laps."""
    d = runs["laps"][runs["laps"].safe]
    return d.assign(family=d.controller.map(family)).groupby(["family", "plan"]).agg(laps=("safe", "size"), max_ey=("max_ey", "max"), rms_ey=("rms_ey", "mean"), dsteer_rms=("dsteer_rms", "mean")).reset_index()


def more_starts(new=HERE / "step2b0/laps_more_starts.csv.gz", old=(HERE / "step1_dev_starts",)) -> pd.DataFrame:
    """Undisturbed laps at friction 0.6 from 16 more places per track."""
    d = pd.concat([*(bench.load(f)["laps"] for f in old), pd.read_csv(new)], ignore_index=True)
    d = d[d.plan.isin(ORDER)]
    return d.groupby(["plan", "controller"], sort=False).agg(laps=("safe", "size"), unsafe=("safe", lambda x: int((~x.astype(bool)).sum()))).reset_index().assign(
        where=lambda t: [", ".join(f"{a} {b} ({n})" for (a, b), n in d[(d.plan == p) & (d.controller == c) & ~d.safe.astype(bool)].groupby(["track", "fail_sector"]).size().items()) for p, c in zip(t.plan, t.controller)])


def screened(new=HERE / "step2b0/screen.csv.gz") -> pd.DataFrame:
    """Raw starts on which all six constant commands end at a wall. No controller is involved."""
    d = pd.read_csv(new)
    t = d.pivot_table(index="track", columns="plan", values="failed_screen", aggfunc="sum")[there(d)].astype(int)
    t.loc["all"] = t.sum()
    return t.reset_index()


# ------------------------------------------------------------------------------------------------ pushes
PLACES = {"all five places": ("straight", "approach", "entry", "apex", "exit"), "straight and approach": ("straight", "approach"), "corner": ("entry", "apex", "exit")}
read = lambda f: pd.read_csv(f, low_memory=False).fillna({"failure": "", "twin_failure": "", "corner": "", "place": ""})  # noqa: E731


def push_runs(new=HERE / "step2b0/pushes.csv.gz", old=HERE / "step15/pushes.csv.gz") -> pd.DataFrame:
    old = read(old)
    d = main_set(pd.concat([old[old.plan.isin([REF, TEN])], read(new)], ignore_index=True))
    return d.assign(safe=d.safe.astype(bool), family=d.controller.map(family))


def push_table(d) -> pd.DataFrame:
    """Every comparison on the same pushes, where both runs have a safe reference. 95% interval: bootstrap over the corners."""
    rows = []
    for where, places in PLACES.items():
        if not set(places) <= set(d.place):
            continue
        for name, (a, b) in compare(d).items():
            q = d[d.place.isin(places)]
            m = q[q.plan == a].merge(q[q.plan == b], on=[*CASE, "controller"], suffixes=("_a", "_b"), validate="one_to_one")
            m = m[(m.twin_failure_a == "") & (m.twin_failure_b == "")].assign(net=lambda z: z.safe_a.astype(int) - z.safe_b.astype(int), n=1)
            for c, z in [*((c, m[m.controller == c]) for c in CTL), ("residual", m[m.controller != "slip-mpc"])]:
                lo, hi = interval(z, "net", "n")
                rows.append(dict(where=where, comparison=name, controller=c, pairs=len(z), failed_ref=100 * (~z.safe_a).mean(), failed=100 * (~z.safe_b).mean(), points=100 * z.net.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def push_kinds(d) -> pd.DataFrame:
    """Failed pushes in percent by kind and size, straight and approach only, and how often a run had no usable reference."""
    q = d[d.place.isin(PLACES["straight and approach"])]
    u = q[q.twin_failure == ""]
    t = 100 * (~u.safe).groupby([u.family, u.kind, u.level, u.plan]).mean().unstack("plan")[there(d)]
    return t.reset_index()


# On the development tracks these two were added after the verdict was known. They describe where the limits of the new line are and decide nothing.
def push_endings(d) -> pd.DataFrame:
    """How the pushes on the straight and the approach end, in percent of the runs with a safe reference."""
    q = d[d.place.isin(PLACES["straight and approach"]) & (d.twin_failure == "")]
    how = q.failure.map({"": "safe", "wall_collision": "wall", "spin": "spin"}).fillna("off the line or track")
    t = 100 * how.groupby([q.family, q.kind, q.plan]).value_counts(normalize=True).unstack().fillna(0)
    return t[["wall", "spin", "off the line or track", "safe"]].assign(runs=q.groupby(["family", "kind", "plan"]).size()).reset_index()


def push_room(d) -> pd.DataFrame:
    """The same pushes by the room the PHASE I line has there: less than 35 cm somewhere in the next 10 m, or not."""
    c, near = room.spec()["line"], {}
    for t in room.spec()["tracks"]:
        tk = bench.bench_track(t)
        z, n = np.minimum(*room.room(tk)), int(round(c["ahead_m"] / tk.ref.ds))
        for co, pl, s in d[(d.track == t) & (d.plan == REF)][["corner", "place", "s"]].drop_duplicates().itertuples(index=False):
            near[t, co, pl] = z[(int(tk.ref.idx(s)) + np.arange(n + 1)) % tk.ref.n].min() < c["room_m"] - 1e-9
    d = d.assign(near=[near[k] for k in zip(d.track, d.corner, d.place)])
    d, rows = d[d.place.isin(PLACES["straight and approach"])], []
    for wall in (True, False):
        for kind in ("side", "yaw"):
            for fam in FAMS:
                q = d[(d.near == wall) & (d.kind == kind) & (d.family == fam)]
                ok = q.assign(ok=q.twin_failure == "").pivot(index=[*CASE, "controller"], columns="plan", values="ok").all(axis=1)
                m = q.pivot(index=[*CASE, "controller"], columns="plan", values="safe")[ok].astype(int)
                net = m.reset_index().assign(net=(m[REF] - m[NEW_TEN]).to_numpy(), n=1)
                lo, hi = interval(net, "net", "n")
                rows.append(dict(wall_near=wall, kind=kind, family=fam, places=q[["track", "corner", "place"]].drop_duplicates().shape[0], pairs=len(m), **{p: 100 * (1 - m[p].mean()) for p in there(d)}, points=100 * net.net.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ expectations
def expectations(v, each, p, place, push=None) -> pd.DataFrame:
    e = room.spec()["expectations"]
    slow = -min(p[(p.plan == NEW_REF) & (p.track == "mean")][c].iloc[0] for c in CTL)
    r = place[(place.family == "residual")].set_index("where")
    share = r.share_of_drop["fast, wall near"] if r.drop_at_10.sum() > 0 else np.nan
    yes = bool(v[(v.plan == NEW_TEN) & (v.family == "residual")].passes.iloc[0])
    rows = [dict(expectation="R1", value=slow, shown=slow <= e["max_slower_percent"], text="slowest controller at 8.4 m/s on the new line, % slower"), dict(expectation="R2", value=np.nan, shown=yes, text="the residual passes at 10 m/s on the new line"),
            dict(expectation="R3", value=share, shown=share >= e["min_share_percent"], text="% of the net drop in failed raw starts where the Phase I line is fast and near a wall")]
    if push is not None:
        z = push[(push["where"] == "straight and approach") & (push.comparison == "new line instead of the Phase I line, at 10 m/s") & push.controller.isin(CTL)]
        rows.append(dict(expectation="R4", value=z.points.max(), shown=bool(((z.points <= -e["material_points"]) & (z.hi < 0)).all()), text="smallest improvement of any controller, points"))
    return pd.DataFrame(rows)


def confirmed(v, each, place, push) -> pd.DataFrame:
    """V1 to V4 of docs/phase2_step2b0_val.md. Confirmed on validation: V1 and V2 are both shown."""
    e = room.spec()["expectations"]
    n = each.pivot(index="controller", columns="plan", values="raw").drop("slip-mpc")
    fewer, r = n[TEN] - n[NEW_TEN], place[place.family == "residual"].set_index("where").drop_at_10
    share = 100 * r["fast, wall near"] / r.sum() if r.sum() > 0 else np.nan
    z = push[(push["where"] == "straight and approach") & (push.comparison == "new line instead of the Phase I line, at 10 m/s") & push.controller.isin(CTL)]
    mpc = each[(each.plan == NEW_TEN) & (each.controller == "slip-mpc")].iloc[0]
    return pd.DataFrame([
        dict(expectation="V1", value=np.nan, shown=bool(v[(v.plan == NEW_TEN) & (v.family == "residual")].passes.iloc[0]), text="the residual meets the rule at 10 m/s on the new line"),
        dict(expectation="V2", value=share, shown=bool((fewer > 0).all() and share >= e["min_share_percent"]), text=f"% of the net drop in failed raw starts where the Phase I line is fast and near a wall; fewer per seed: {'/'.join(map(str, fewer))}"),
        dict(expectation="V3", value=z.points.max(), shown=bool(len(z) == len(CTL) and ((z.points <= -e["material_points"]) & (z.hi < 0)).all()), text="smallest improvement of any controller, points"),
        dict(expectation="V4", value=mpc.unsafe - mpc.unsafe_ref, shown=not mpc.laps_ok, text="more unsafe laps with SlipMPC than today, all friction levels together")])


# ------------------------------------------------------------------------------------------------ figures
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def fig_line(path, name="Spielberg", at=99.0, half=4.0):
    """One corner exit from above with a car on each line, and the room along the whole lap."""
    old, new = bench.bench_track(name), room.new_track(name)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(width_ratios=[1, 1.9]))
    i = int(old.ref.idx(at))
    cx, cy, w = old.ref.x[i], old.ref.y[i], shapely.bounds(old.geo.wall_boxes)
    for x0, y0, x1, y1 in w[(np.abs(w[:, 0] - cx) < half + 1) & (np.abs(w[:, 1] - cy) < half + 1)]:
        a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc=INK, ec=INK, lw=0.4))
    for tk, col, lab in ((old, OLD_LINE, "Phase I line"), (new, NEW_LINE, "new line")):
        a.plot(tk.ref.x, tk.ref.y, color=col, lw=2, zorder=3)
        j = tk.ref.project(cx, cy)[2]
        a.add_patch(plt.Polygon(np.array(tk.geo.body(tk.ref.x[j], tk.ref.y[j], tk.ref.psi[j]).exterior.coords), closed=True, fc=col, ec="white", lw=1.0, zorder=4))
        z = 100 * np.minimum(*room.room(tk))
        b.plot(tk.ref.s / tk.ref.length * 100, np.where(z < 100, z, np.nan), color=col, lw=2, label=lab, solid_capstyle="round")
    a.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), aspect="equal", xticks=[], yticks=[])
    a.spines[:].set_visible(False)
    a.set_title(f"{name}, 99 m: a car on each line", loc="left", fontsize=10.5, color=INK)
    b.fill_between(new.ref.s / new.ref.length * 100, 0, 100, where=room.fast_part(new), color="#f1effa", lw=0, zorder=0)
    b.axhline(35, color=MUTED, lw=1, ls=":")
    b.set(xlim=(0, 100), ylim=(0, 100), yticks=[0, 20, 35, 60, 80, 100])
    b.set_xlabel("share of the lap, %", color=INK, fontsize=9)
    b.set_ylabel("room to the closer wall, cm", color=INK, fontsize=9)
    b.set_title("Room along the lap. Shaded: 35 cm required. Gaps: no wall within 1 m", loc="left", fontsize=10.5, color=INK)
    style(b)
    h, n = b.get_legend_handles_labels()
    fig.legend(h, n, loc="lower center", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_failures(each, path, limit=4, of=400):
    """Failed disturbed starts per controller: today's Phase I, what the rule allows, and 10 m/s on both lines."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    names = {"slip-mpc": "SlipMPC", "slip-rl:0": "Residual s0", "slip-rl:1": "Residual s1", "slip-rl:2": "Residual s2"}
    for ax, k, title in zip(axes, ("raw", "screened"), ("P2-raw", "P2-screened")):
        for y, c in enumerate(CTL):
            z = each[each.controller == c].set_index("plan")
            r = int(z[f"{k}_ref"].iloc[0])
            ax.plot([r, r + limit], [y, y], color="#dcdcd6", lw=11, solid_capstyle="butt", zorder=1)
            ax.scatter(r, y, s=110, color=INK, marker="|", lw=2.4, zorder=2)
            for p, col, mk in ((TEN, OLD_LINE, "o"), (NEW_TEN, NEW_LINE, "D")):
                ax.scatter(z.loc[p, k], y, s=80, color=col, marker=mk, ec="white", lw=1.2, zorder=3)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel(f"failed starts, of {of}", color=INK, fontsize=9)
        style(ax)
        ax.set_xlim(left=0)
    axes[0].set_yticks(range(len(CTL)), [names[c] for c in CTL])
    axes[0].set_ylim(len(CTL) - 0.5, -0.5)  # shared axis: SlipMPC on top
    for ax in axes:
        ax.tick_params(axis="y", labelcolor=INK, labelsize=10, length=0)
    h = [plt.Line2D([], [], color=INK, marker="|", ls="", ms=10, mew=2.4), plt.Line2D([], [], color="#dcdcd6", lw=10), plt.Line2D([], [], color=OLD_LINE, marker="o", ls="", ms=9, mec="white"), plt.Line2D([], [], color=NEW_LINE, marker="D", ls="", ms=8, mec="white")]
    fig.legend(h, ["today's Phase I", f"allowed: {limit} more", "10 m/s, Phase I line", "10 m/s, new line"], loc="lower center", ncol=4, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "step2b0"))
    ap.add_argument("--out", default=str(HERE / "step2b0_tables"))
    ap.add_argument("--figures", default=str(FIG))
    a = ap.parse_args()
    new, out, fig = pathlib.Path(a.runs), pathlib.Path(a.out), pathlib.Path(a.figures)
    runs, starts = load(new), kinds_of_starts()
    v, each = verdict(runs)
    r = dict(verdict=v, controllers=each, changes=changes(runs), by_friction=by_friction(runs), by_place=by_place(runs, starts), starts=starts, still_failing=still_failing(runs, starts), pace=pace(runs), inputs=inputs(runs), tracking=car_and_line(runs))
    for k, name, f in (("more_starts", "laps_more_starts", more_starts), ("screen", "screen", screened)):
        if (new / f"{name}.csv.gz").exists():
            r[k] = f(new / f"{name}.csv.gz")
    if (new / "pushes.csv.gz").exists():
        d = push_runs(new / "pushes.csv.gz")
        r.update(pushes=push_table(d), push_kinds=push_kinds(d), push_endings=push_endings(d), push_room=push_room(d))
    r["expectations"] = expectations(v, each, r["pace"], r["by_place"], r.get("pushes"))
    out.mkdir(exist_ok=True)
    for k, d in r.items():
        d.to_csv(out / f"{k}.csv", index=False, float_format="%.4g")
        print(f"\n== {k}\n{d.round(2).to_string(index=False)}" if len(d) <= 80 else f"\n== {k}: {len(d)} rows")
    fig.mkdir(parents=True, exist_ok=True)
    fig_line(fig / "step2b0_line.png")
    fig_failures(each, fig / "step2b0_failures.png")


if __name__ == "__main__":
    main()
