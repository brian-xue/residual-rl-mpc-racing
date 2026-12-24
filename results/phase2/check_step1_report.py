"""Does docs/phase2_step1.md say what the generated tables say? Rebuilds the rows of its result tables from step1_tables/ and looks each one up.

    uv run python results/phase2/check_step1_report.py
"""

import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).parent
TEXT = (HERE.parents[1] / "docs/phase2_step1.md").read_text().replace("**", "")
P1, TEN, FOURTEEN = "v8.4_a4_b4", "v10_a4_b4", "v14_a4_b4"
MPC, RL = "slip-mpc", ["slip-rl:0", "slip-rl:1", "slip-rl:2"]
rd = lambda n, **k: pd.read_csv(HERE / f"step1_tables/{n}.csv", **k)  # noqa: E731
row = lambda *cells: "|" + "".join(f" {c} |" if c != "" else " |" for c in cells)  # noqa: E731
seeds = lambda d, col: " / ".join(f"{d.set_index('controller')[col][c]:g}" for c in RL)  # noqa: E731
out = {}


def add(table, *rows):
    out.setdefault(table, []).extend(rows)


# contributions of each limit
d = rd("dev_contributions").set_index(["family", "change"])
for v in (10, 12, 14):
    m, r = (d.loc[f, f"top speed 8.4 to {v} m/s"] for f in ("SlipMPC", "residual"))
    add("top speed", row(f"Top speed 8.4 → {v} m/s", f"{r.gain:.1f}%", f"{m.screened + 1e-9:.1f} / {r.screened + 1e-9:.1f}", f"{m.raw + 1e-9:.1f} / {r.raw + 1e-9:.1f}", f"{m.unsafe_laps * .48:.0f} / {r.unsafe_laps * 1.44:.0f}"))
for name, key in (("Acceleration", "acceleration"), ("Braking", "braking")):
    x = [[d.loc[f, f"{key} 4 to 4.94 m/s² at {v} m/s"] for v in ("8.4", "10", "12", "14")] for f in ("SlipMPC", "residual")]
    s = lambda f, col, k=1.0, n=1: " / ".join(f"{z[col] * k + 1e-9:.{n}f}" for z in x[f])  # noqa: E731
    add("harder limits", f"SlipMPC {s(0, 'screened')}, residual {s(1, 'screened')} |", f"SlipMPC {s(0, 'unsafe_laps', .48, 0)}, residual {s(1, 'unsafe_laps', 1.44, 0)} |")

# failed disturbed starts, per plan and split
C = {sp: rd(f"{sp}_changes") for sp in ("dev", "val")}
cell = lambda sp, k, p, c, mu="all": C[sp][(C[sp].set == k) & (C[sp].plan == p) & (C[sp].controller == c) & (C[sp].mu_scale == mu)].iloc[0]  # noqa: E731
for name, p in (("Phase I", P1), ("10 m/s", TEN), ("14 m/s", FOURTEEN)):
    add("same plan", row(name, *[f"{cell(sp, k, p, MPC).failed} against " + " / ".join(str(cell(sp, k, p, c).failed) for c in RL) if p != FOURTEEN or sp == "dev" else "" for sp in ("dev", "val") for k in ("P2-screened", "P2-raw")]))
for sp, label in (("dev", "Development"), ("val", "Validation")):
    for k in ("P2-screened", "P2-raw"):
        x = [cell(sp, k, TEN, c) for c in (MPC, *RL)]
        add("changed runs", row(f"{label}, {k} (of {x[0].runs})", *[f"{z.new_failures} / {z.newly_safe}" for z in x]))
x = [cell("val", "laps", TEN, c) for c in (MPC, *RL)]
add("changed runs", row(f"Validation, normal laps (of {x[0].runs})", *[f"{z.new_failures} / {z.newly_safe}" for z in x]))

# all 16 plans
v, short = rd("dev_verdicts"), {"reference": "reference", "fails laps": "laps", "fails P2-screened": "P2-screened", "gain too small": "gain below 1%"}
for p in v.plan.unique():
    m, r = (v[(v.plan == p) & (v.family == f)].iloc[0] for f in ("SlipMPC", "residual"))
    add("all plans", row(f"`{p}`", "–" if p == P1 else f"{m.lap_gain:.1f} / {r.lap_gain:.1f}%", f"{m.unsafe} · {r.unsafe}", f"{m.screened} · {r.screened}", f"{m.raw} · {r.raw}", short[m.status], short[r.status]))

# validation against development
rise = lambda sp, k: " / ".join(f"+{cell(sp, k, TEN, c).failed - cell(sp, k, P1, c).failed}" for c in RL)  # noqa: E731
A = rd("all_tracks").set_index(["set", "controller"])
both = lambda k: " / ".join(f"+{A.loc[(k, c), 'rise_points']:.1f}" for c in RL)  # noqa: E731
for k in ("P2-screened", "P2-raw"):
    add("validation", row(f"{k}, more failures", f"{rise('dev', k)} (limit 4)", f"{rise('val', k)} (limit 6)", f"{both(k)} points"))

# friction, tracks
mus = ("0.6", "0.65", "0.8", "1.0")
signed = lambda n: f"+{n}" if n > 0 else str(n).replace("-", "−")  # noqa: E731
for k in ("P2-screened", "P2-raw"):
    for fam, cs, label in (("SlipMPC", [MPC], "SlipMPC"), ("residual", RL, "residual, three seeds together")):
        add("friction", row(f"{k}, {label}", *[signed(sum(cell(sp, k, TEN, c, m).failed - cell(sp, k, P1, c, m).failed for sp in ("dev", "val") for c in cs)) for m in mus]))
for sp in ("dev", "val"):
    t = rd(f"{sp}_rates_track", header=[0, 1, 2], index_col=0)
    for name in sorted({c[2] for c in t.columns}):
        n = lambda k, fam, p: round(t.loc[p, (k, fam, name)] * (1 if fam == "SlipMPC" else 3))  # noqa: E731  (percent of 100 or 300 runs)
        add("tracks", row(name, *[f"{n(k, fam, P1)} → {n(k, fam, TEN)}" for k in ("screened", "raw") for fam in ("SlipMPC", "residual")]))

# normal laps at friction 0.6
g = rd("normal_laps").assign(fam=lambda z: z.controller.eq(MPC)).groupby(["split", "plan", "fam"])[["unsafe", "laps"]].sum()
for sp, label in (("dev", "Development"), ("val", "Validation")):
    for p, name in ((P1, "Phase I plan"), (TEN, "10 m/s"), (FOURTEEN, "14 m/s")):
        if (sp, p, True) in g.index:
            add("normal laps", row(f"{label}, {name}", *[f"{g.loc[(sp, p, f)].unsafe} of {g.loc[(sp, p, f)].laps}" for f in (True, False)]))

# wall distance, recovery, replaced draws
w = {sp: rd(f"{sp}_by_clearance").query("set == 'screened' and family == 'residual'").set_index(["line", "plan"]) for sp in C}
lines = sorted({i[0] for i in w["dev"].index}, key=lambda z: not z.startswith("at least"))
for text, ln in zip(("Line stays at least 0.3 m from the walls for the next 10 m", "Line comes closer than that"), lines):
    add("walls", row(text, *[f"{w[sp].loc[(ln, P1)].failed} → {w[sp].loc[(ln, TEN)].failed} of {w[sp].loc[(ln, P1)].runs}" for sp in C]))
r = pd.concat([rd(f"{sp}_recovery") for sp in C]).query("set == 'screened'").groupby(["plan", "controller"])[["failed", "no_reference"]].sum()
for text, col in (("Failed, Phase I → 10 m/s", "failed"), ("No reference, because the undisturbed lap failed", "no_reference")):
    add("recovery", row(text, *[f"{r.loc[(P1, c), col]} → {r.loc[(TEN, c), col]}" for c in (MPC, *RL)]))
s = pd.concat([rd(f"{sp}_screened_out") for sp in C]).groupby(["plan", "controller"]).survived.sum()
for text, p in (("Phase I plan", P1), ("10 m/s", TEN)):
    add("replaced draws", row(text, *[s[(p, c)] for c in (MPC, *RL)]))

# policy inputs, friction-switched plan
i = {sp: rd(f"{sp}_inputs_outside").set_index("plan").laps for sp in C}
for text, p in (("Phase I", P1), ("10 m/s", TEN), ("14 m/s", FOURTEEN), ("14 m/s, both limits 4.94 m/s²", "v14_a4.94_b4.94")):
    add("policy inputs", row(text, f"{100 * i['dev'][p]:.0f}%", f"{100 * i['val'][p]:.0f}%" if p in i["val"] else ""))
for sp, label, p, limit in (("dev", "Development, 10 m/s", TEN, True), ("dev", "Development, 14 m/s", FOURTEEN, False), ("val", "Validation, 10 m/s", TEN, True)):
    z = rd(f"{sp}_switched").query("family == 'residual'").set_index("fast_plan").loc[p]
    diff = lambda a, b: " / ".join(signed(int(x) - int(y)) for x, y in zip(a.split("/"), b.split("/")))  # noqa: E731
    lim = f" (limit {4 if sp == 'dev' else 6})" if limit else ""
    add("switched plan", row(label, f"{z.gain:.1f}%", diff(z.screened, z.screened_ref) + lim, diff(z.raw, z.raw_ref) + lim))

bad = 0
for table, rows in out.items():
    missing = [x for x in rows if x not in TEXT]
    bad += len(missing)
    print(f"{'ok  ' if not missing else 'DIFF'} {table}: {len(rows) - len(missing)} of {len(rows)}" + "".join(f"\n       not in the report: {x}" for x in missing))
sys.exit(bool(bad))
