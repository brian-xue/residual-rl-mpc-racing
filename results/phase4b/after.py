"""Looked at after the results of Phase IV-B were known, so exploratory: no rule uses it (docs/phase4b.md, "Looked at afterwards").

    PYTHONPATH=. uv run python results/phase4b/after.py            # writes results/phase4b/tables/after_*.csv, about 20 s

Why do small nudges save most cars at 0 ms and few at 50 ms? What would a nudge do whose direction follows from the rotation that is measured? And what exactly is
compared with the branches of Phase IV-A?
"""

import importlib.util
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
_s = importlib.util.spec_from_file_location("phase4b_analysis", HERE / "analysis.py")
an = importlib.util.module_from_spec(_s)
_s.loader.exec_module(an)
study, cf = an.study, an.cf
NAMES = an.CHANGES + an.NUDGES


def directed(d: pd.DataFrame, ok: np.ndarray) -> pd.DataFrame:
    """Every nudge by its direction: against the push or with it. The direction of a push is known from 50 ms on (it is the sign of the rotation or of the sideslip),
    so from there on these are rules that need no future."""
    left, rows = (d.side > 0).to_numpy(), []
    for n in (3, 6):
        a, b = ok[:, :, NAMES.index(f"right{n}")], ok[:, :, NAMES.index(f"left{n}")]
        for name, x in (("against the push", np.where(left[:, None], a, b)), ("with the push", np.where(left[:, None], b, a))):
            for where in d.set.unique():
                for g in ("all pushes", "yaw", "side", "yaw, moderate", "yaw, strong"):
                    inside, w = an.groups(d)[g]
                    m = inside & (d.set == where).to_numpy()
                    was = d.was.to_numpy()[m]
                    bad, fine = an.Shares(d.cluster[m], w[m], ~was, 4000), an.Shares(d.cluster[m], w[m], was, 4000)
                    for j, ms in enumerate(study.DELAYS):
                        s = x[m, j]
                        p, q, r = bad(~was & s), fine(was & ~s), bad((~was & s).astype(int) - (was & ~s).astype(int))
                        rows.append(dict(set=where, pushes=g, nudge=f"{n / 100:g} rad {name}", delay_ms=ms, saved=int((~was & s).sum()), failed=int((~was).sum()), saved_share=p[0], saved_lo=p[1], saved_hi=p[2], lost_share=q[0], net_share=r[0], net_lo=r[1], net_hi=r[2]))
    return pd.DataFrame(rows)


def effect(d: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Yaw pushes: what 0.06 rad more against the push, asked for at each delay, does to the wheels and the rotation within 0.1 s, in failed runs (medians)."""
    left = d.set_index("case").side > 0
    q = runs[(runs.delay_ms >= 0) & runs.variant.isin(["left6", "right6"])].merge(d, on="case", suffixes=("", "_case"))
    q = q[(q.push == "yaw") & (q.weight > 0) & (q.failure_case.fillna("") != "")]
    q = q.assign(nudge=np.where((q.variant == "right6") == left.reindex(q.case).to_numpy(), "against the push", "with the push"))
    med = lambda g, n: an.median(g[n], g.weight)  # noqa: E731
    return pd.DataFrame([dict(set=a, nudge=b, delay_ms=c, runs=len(g), **{n: med(g, n) for n in ("command_gap", "wheels_ms", "wheels_seen_ms", "wheels_100", "turn_100")}) for (a, b, c), g in q.groupby(["set", "nudge", "delay_ms"])])


def servo(d: pd.DataFrame, course: pd.DataFrame) -> pd.DataFrame:
    """Share of the pushes in which the steering turns at full speed at some time of the control interval that begins at each delay, in the runs as they were."""
    x = course[(course.run == "original") & (course.after >= 0)].merge(d[["case", "set", "push", "weight", "was"]], on="case")
    x = x[x.weight > 0].assign(full=lambda q: q["flags"].fillna("").str.contains("steer_rate"), outcome=lambda q: np.where(q.was, "safe", "failed"))
    return pd.DataFrame([dict(set=a, push=b, outcome=c, interval_begins_ms=int(k) * 50, pushes=len(g), at_full_speed=100 * (g.weight * g.full).sum() / g.weight.sum()) for (a, b, c, k), g in x.groupby(["set", "push", "outcome", "after"])])


def against_phase_4a(runs: pd.DataFrame) -> pd.DataFrame:
    """Column by column. analysis.py flags some runs "as they were": there Phase IV-A looked for the largest deviation in the whole run, this study from the push on."""
    names, rows, ids = {"off": "off", "half": "half", "seed0": "seed0", "seed1": "seed1", "nudge_left": "left3", "nudge_right": "right3", "original": "original"}, [], cf.cases_table().set_index("id")["case"]
    for where in ("dev", "val"):
        a = pd.read_csv(HERE.parent / f"phase4a/{where}_runs.csv.gz", low_memory=False, keep_default_na=False, na_values=[""])
        a = a.assign(case=a.id.map(ids), variant=a.variant.map(names), delay_ms=a.instant.map({"onset": 0, "after": 100}).fillna(-1).astype(int))
        x = runs.merge(a[a.variant.notna()], on=["case", "variant", "delay_ms"], suffixes=("", "_4a"))
        far = ~np.isclose(x.max_ey, x.max_ey_4a, rtol=1e-5) | ~np.isclose(x.beta_max, x.beta_max_4a, rtol=1e-5)
        old = x.variant == "original"
        rows.append(dict(set=where, compared=len(x), **{f"different_{c}": int((x[c].fillna("") != x[f"{c}_4a"].fillna("")).sum()) for c in ("safe", "steps", "failure", "rule", "outcome", "t_violation")}, different_largest_deviation_in_branches=int((far & ~old).sum()), different_largest_deviation_as_it_was=int((far & old).sum())))
    return pd.DataFrame(rows)


def main():
    d, runs, course, _ = an.load(HERE, ["dev", "val", "final"])
    d, ok = an.grid(d, runs)
    for n, t in dict(directed=directed(d, ok), effect=effect(d, runs), servo=servo(d, course), against_phase4a=against_phase_4a(runs)).items():
        t.to_csv(HERE / "tables" / f"after_{n}.csv", index=False, float_format="%.6g")
        print(f"\n{n}\n{t[t.pushes.isin(['all pushes', 'yaw', 'yaw, strong'])].round(1).to_string(index=False) if n == 'directed' else t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
