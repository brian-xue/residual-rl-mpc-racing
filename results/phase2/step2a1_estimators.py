"""Friction estimators on recorded laps, step 2A-1 (docs/phase2_step2a1.md). Nothing here drives a car.

    PYTHONPATH=. uv run python results/phase2/step2a1_estimators.py dev     # leave one track out, development tracks
    PYTHONPATH=. uv run python results/phase2/step2a1_estimators.py val     # fitted on all development tracks, driven once on the validation tracks

An estimator sees the rows of ``step2a1_data.VISIBLE`` up to the present step. The first second of a lap is never used: a lap starts in a
steady state that the simulator computes with the true friction.

    constant      the mean of the training laps. What an estimator is worth has to be measured against this
    innovation    ridge regression on one second of the prediction errors of SlipMPC's own model (nominal, linear tires)
    window        physics: the friction whose tire curve explains the last second best. Nothing is learned
    lap           physics: the same, but all evidence since the start of the lap is added up (the friction is constant)
    lap, tires    the same, but the tire stiffness is not trusted either: front and rear may be off (5%, one sigma) and are estimated too
    classifier    logistic regression on the same second: high grip, low grip, or uncertain
    network       2 x 32 network on the same second

``mean`` is the estimate for objective A, ``low`` a lower bound for objective C, ``high`` the probability of high grip for objective B.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [str(pathlib.Path(__file__).parent)]
from step2a1_data import MAIN, OUT, PLANS, load  # noqa: E402
from step2a1_observability import NOISE, TS, params, step, whitener  # noqa: E402

from pilot.runner import load_config  # noqa: E402
from pilot.sim import set_plant  # noqa: E402

SKIP, WINDOW = 20, 20  # [steps] left out at the start of a lap; length of the window (1 s)
GRID = np.round(np.arange(0.4125, 1.15, 0.025), 4)  # friction levels the physics-based estimators choose from. No tested level is on it
TIRES = 0.05  # how well "lap, tires" believes to know the stiffness of the front and of the rear tires (relative, one sigma)
CASES = {  # what the estimators see: (measurement noise, true tire stiffness relative to the assumed one, how far they trust their model)
    "exact": (None, 1.0, 1),
    "noise low": ("low", 1.0, 1),
    "noise medium": ("medium", 1.0, 1),
    "tires 5% softer": ("low", 0.95, 1),
    "tires 5% stiffer": ("low", 1.05, 1),
    "exact, model trusted 4x": (None, 1.0, 4),  # descriptive: how fast it could be in this simulator, where the model happens to be right
}
TRAIN = ("low", 0.10)  # what the learned estimators are fitted on: this noise, and tires up to this much softer or stiffer than assumed.
#                        Fitted on exact laps they would rely on details that only hold in this simulator
QUANTILE = 0.01


def set_up():
    c = load_config()
    set_plant(c["model"], c["tire"])


# ------------------------------------------------------------------------------------------------ what is computed from a lap
def features(d, col, stiffness=1.0):
    """One second of motion, summarised at every step. Forces come from the motion (mass, inertia), slip angles from the measured state."""
    p = params(1.0, stiffness)
    L, m = p["lf"] + p["lr"], p["m"]
    v, r, b, de = (d[:, col[k]] for k in ("v", "yaw_rate", "slip", "delta"))
    v = np.maximum(v, 0.5)
    dif = lambda z: np.r_[0.0, np.diff(z)] / TS  # backward difference: only the past  # noqa: E731
    mid = lambda z: np.r_[z[0], (z[1:] + z[:-1]) / 2]  # noqa: E731
    a = dif(v)
    fzf, fzr = m * (9.81 * p["lr"] - a * p["h"]) / L, m * (9.81 * p["lf"] + a * p["h"]) / L
    y, n = m * mid(v) * (dif(b) + mid(r)), p["I"] * dif(r)
    ff, fr = (p["lr"] * y + n) / L / fzf, (p["lf"] * y - n) / L / fzr  # axle side force per load
    lf, lr = p["mu0"] * p["C_Sf"] * mid(de - b - p["lf"] * r / v), p["mu0"] * p["C_Sr"] * mid(-b + p["lr"] * r / v)  # the same with linear tires
    s = lambda z: (c := np.cumsum(np.r_[np.zeros(WINDOW), z]))[WINDOW:] - c[:-WINDOW]  # sum over the window  # noqa: E731
    top = lambda z: np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(WINDOW - 1), np.abs(z)], WINDOW).max(axis=1)  # noqa: E731
    e = 0.05  # [-] keeps the ratios at 1 where there is no side force
    x = [(s(ff * lf) + e) / (s(lf**2) + e), (s(fr * lr) + e) / (s(lr**2) + e), (s(np.abs(ff) * lf**2) + e) / (s(np.abs(lf) ** 3) + e), (s(np.abs(fr) * lr**2) + e) / (s(np.abs(lr) ** 3) + e)]
    x += [np.sqrt(s(z**2) / WINDOW) for z in (lf, lr, ff, fr, ff - lf, fr - lr)] + [top(z) for z in (lf, lr, ff, fr)] + [s(np.abs(a)) / WINDOW, s(v) / WINDOW]
    return np.stack(x, axis=1)


def evidence(d, col, noise, stiffness=1.0, trust=1, h=0.03):
    """How badly every friction level of GRID explains each control interval: squared error in units of the noise, (steps, levels), and what
    is needed to see how it changes with the stiffness of the front and rear tires: gradient (steps, levels, 2), curvature (…, 3)."""
    w = whitener(d, col, NOISE.get(noise), trust=trust)
    c, b, a = (np.zeros((len(d), len(GRID), *k)) for k in ((), (2,), (3,)))
    real = d[1:][:, [col["yaw_rate"], col["slip"]]]
    for j, mu in enumerate(GRID):
        e = w(real - step(d, col, mu, stiffness))
        f, r = (w(step(d, col, mu, stiffness * (1 + h * k)) - step(d, col, mu, stiffness * (1 - h * k))) / (2 * h) for k in np.eye(2))
        c[1:, j] = (e**2).sum(axis=1)
        b[1:, j] = np.c_[(e * f).sum(axis=1), (e * r).sum(axis=1)]
        a[1:, j] = np.c_[(f * f).sum(axis=1), (f * r).sum(axis=1), (r * r).sum(axis=1)]
    return c, b, a


def unknown_tires(c, b, a):
    """Log-likelihood of the friction levels when the tire stiffness may be off: averaged over all errors, large ones being unlikely."""
    p = 1 / TIRES**2
    u, w = a[..., 0] + p, a[..., 2] + p
    det = u * w - a[..., 1] ** 2
    return -0.5 * c + 0.5 * (b[..., 0] ** 2 * w - 2 * b[..., 0] * b[..., 1] * a[..., 1] + b[..., 1] ** 2 * u) / det - 0.5 * np.log(det / p**2)


def posterior(ll):
    """(mean, lower quantile, standard deviation, probability of high grip) for log-likelihoods, flat prior over GRID."""
    w = np.exp(ll - ll.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    mean = w @ GRID
    cdf = np.cumsum(w, axis=1)
    low = GRID[(cdf >= QUANTILE).argmax(axis=1)]
    return mean, low, np.sqrt(np.maximum(w @ GRID**2 - mean**2, 0)), w[:, GRID >= 0.75].sum(axis=1)


def measured(d, col, noise, rng):
    if noise is None:
        return d
    d = d.copy()
    for k, sd in zip(("yaw_rate", "slip", "v"), NOISE[noise]):
        d[:, col[k]] += rng.normal(0, sd, len(d))
    return d


def inputs(d, col, noise, stiffness, trust):
    """Everything the estimators get from one lap, for steps SKIP.. : features and the three posteriors. Uses nothing from before the
    state at SKIP - 1, and at every step nothing later (``check_leaks``)."""
    d = d[SKIP - 1:]
    c, b, a = (np.cumsum(z[1:], axis=0) for z in evidence(d, col, noise, stiffness, trust))
    win = c - np.r_[np.zeros((WINDOW, len(GRID))), c[:-WINDOW]] if len(c) > WINDOW else c
    return (features(d, col, stiffness)[1:], *(np.stack(posterior(z), axis=1) for z in (-0.5 * win, -0.5 * c, unknown_tires(c, b, a))))


def check_leaks(which="dev", laps_checked=(0, 7)):
    """Garbage in the first second must change nothing, garbage after a step must change nothing up to that step."""
    laps, rows, col = load(which)
    for i in laps_checked:
        d = rows[laps["first"][i]:laps["last"][i]]
        want, k = inputs(d, col, "low", 1.05, 1), 200
        early, late = d.copy(), d.copy()
        early[: SKIP - 1] = 7.0
        late[SKIP + k:] = 7.0
        for a, b, c in zip(want, inputs(early, col, "low", 1.05, 1), inputs(late, col, "low", 1.05, 1)):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(a[:k], c[:k], rtol=0, atol=1e-9)
    return f"no leak from the first second or from later steps ({len(laps_checked)} laps)"


def prepare(job):
    """Everything that is computed lap by lap. Returns (features, window posterior, lap posterior, the same with unknown tires) for steps
    SKIP.. of each lap; features only for ``case`` = "train"."""
    which, case, idx = job
    set_up()
    laps, rows, col = load(which)
    out = []
    for i in idx:
        x, rng = laps.iloc[i], np.random.default_rng(1000 + i)
        noise, true_stiffness, trust = CASES[case] if case != "train" else (TRAIN[0], rng.uniform(1 - TRAIN[1], 1 + TRAIN[1]), 1)
        d = measured(rows[x["first"]:x["last"]], col, noise, rng)
        s = 1 / true_stiffness  # the recorded car has the nominal stiffness; the estimator assumes one that is off by this factor
        out.append((features(d[SKIP - 1:], col, s)[1:],) if case == "train" else inputs(d, col, noise, s, trust))
    return out


# ------------------------------------------------------------------------------------------------ learned estimators
class Scale:
    def __init__(self, x):
        self.m, self.s = x.mean(axis=0), x.std(axis=0) + 1e-9

    def __call__(self, x):
        z = np.clip((x - self.m) / self.s, -8, 8)
        i, j = np.triu_indices(z.shape[1])
        return np.c_[np.ones(len(z)), z, z[:, i] * z[:, j]]


def ridge(x, y, lam=10.0):
    a = x.T @ x + lam * np.eye(x.shape[1])
    return np.linalg.solve(a, x.T @ y)


def logistic(x, y, lam=10.0, steps=12):
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        g, h = x.T @ (p - y) + lam * w, (x * (p * (1 - p) + 1e-6)[:, None]).T @ x + lam * np.eye(len(w))
        w -= np.linalg.solve(h, g)
    return w


def network(x, y, seed=0, epochs=15):
    """Outputs (mean, lower quantile): squared error for the first, pinball loss for the second."""
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2))
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y - 0.75, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
    for e in range(epochs):
        for g in opt.param_groups:
            g["lr"] = 3e-3 * (1 - e / epochs)
        for b in torch.randperm(len(X)).split(2048):
            z = net(X[b])
            u = Y[b] - z[:, 1]
            loss = ((z[:, 0] - Y[b]) ** 2).mean() + 0.5 * torch.maximum(QUANTILE * u, (QUANTILE - 1) * u).mean()
            opt.zero_grad(), loss.backward(), opt.step()
    return [(net[i].weight.detach().numpy().astype(float), net[i].bias.detach().numpy().astype(float)) for i in (0, 2, 4)]


def net_out(w, x):
    for a, b in w[:-1]:
        x = np.tanh(x @ a.T + b)
    return x @ w[-1][0].T + w[-1][1] + 0.75


# ------------------------------------------------------------------------------------------------ fit and apply
LOW_GRIP, HIGH_GRIP = 0.65, 0.8  # objective B; anything between is neither
EVERY = 5  # training uses every 5th step


def stack(laps, prep, pick, every=1):
    """Features and friction of the picked laps, plus the lap each row belongs to."""
    idx = np.flatnonzero(pick)
    x = np.concatenate([prep[i][0][::every] for i in idx])
    who = np.concatenate([np.full(len(prep[i][0][::every]), i) for i in idx])
    return x, laps.mu.to_numpy()[who], who


def fit(laps, prep, train, inner=True):
    """All learned estimators from the training laps. The lower bounds and the classifier's threshold come from training tracks that the
    fitted model has not seen (``inner``: leave one training track out), never from the track that is evaluated."""
    x, y, _ = stack(laps, prep, train, EVERY)
    sc = Scale(x)
    z, n = sc(x), (x - sc.m) / sc.s
    n = np.clip(n, -8, 8)
    sure = (y <= LOW_GRIP) | (y >= HIGH_GRIP)
    m = dict(scale=sc, mean=float(y.mean()), ridge=ridge(z, y), logit=logistic(z[sure], (y[sure] >= HIGH_GRIP).astype(float)), net=network(n, y))
    if inner:
        over, over_net, false_high = [], [], []
        for t in laps.track[train].unique():
            q = fit(laps, prep, train & (laps.track != t).to_numpy(), inner=False)
            xo, yo, _ = stack(laps, prep, train & (laps.track == t).to_numpy(), EVERY)
            e = apply_rows(q, xo)
            lowmu = yo <= LOW_GRIP
            over.append((e["innovation"] - yo)[lowmu]), over_net.append((e["network_low"] - yo)[lowmu]), false_high.append(e["classifier"][lowmu])
        # half of the 1% that the screening rule allows, because the evaluated track is a new one
        m.update(margin=max(0.0, float(np.quantile(np.concatenate(over), 1 - 0.005)) - 0.05), margin_net=max(0.0, float(np.quantile(np.concatenate(over_net), 1 - 0.005)) - 0.05),
                 threshold=max(0.9, float(np.quantile(np.concatenate(false_high), 1 - 0.005))))
    return m


def apply_rows(m, x):
    z = m["scale"](x)
    n = np.clip((x - m["scale"].m) / m["scale"].s, -8, 8)
    net = net_out(m["net"], n)
    return dict(innovation=z @ m["ridge"], classifier=1 / (1 + np.exp(-np.clip(z @ m["logit"], -30, 30))), network=net[:, 0], network_low=net[:, 1])


def estimates(m, lap_prep):
    """{estimator: (estimate, value for the planner, high grip?)} for one lap, one value per step from SKIP on. No estimate (NaN) = abstains.
    The planner gets the lower bound, but at least what Phase I assumes and at most the nominal friction of SlipMPC's model."""
    x, *physics = lap_prep
    e = apply_rows(m, x)
    out = {"constant": (np.full(len(x), m["mean"]), np.full(len(x), 0.6), np.zeros(len(x), bool)),
           "innovation": (e["innovation"], e["innovation"] - m["margin"], e["innovation"] - m["margin"] >= 0.75),
           "network": (e["network"], e["network_low"] - m["margin_net"], e["network_low"] - m["margin_net"] >= 0.75),
           "classifier": (np.full(len(x), np.nan), np.where(e["classifier"] >= m["threshold"], HIGH_GRIP, 0.6), e["classifier"] >= m["threshold"])}
    for name, p in zip(("window", "lap", "lap, tires"), physics):
        out[name] = (np.where(p[:, 2] <= SURE, p[:, 0], np.nan), p[:, 1], p[:, 1] >= 0.75)
    return {k: (mean, np.clip(low, 0.6, 1.0), high) for k, (mean, low, high) in out.items()}


SURE = 0.05  # the physics-based estimators abstain while their standard deviation is larger than this


# ------------------------------------------------------------------------------------------------ scores
def runs_of(flag):
    """Length of the longest run of True."""
    if not flag.any():
        return 0
    e = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    return int((e[1::2] - e[::2]).max())


def score_lap(est, x, d, col) -> list[dict]:
    """One row per estimator for one lap. ``x``: the lap's line in the table; ``d``: its rows."""
    mu, braking, prog, out = x["mu"], d[SKIP:, col["a_plan"]] <= -1.0, d[SKIP:, col["progress"]], []
    for name, (mean, used, high) in est.items():
        n = len(used)
        has = np.isfinite(mean)
        err = mean[has] - mu
        bad = used - mu > 0.05 + 1e-9
        raised = used > 0.6 + 1e-9
        first = lambda f: int(np.flatnonzero(f)[0]) if f.any() else None  # noqa: E731
        k, h = first(used >= 0.75), first(high)
        out.append(dict(track=x["track"], controller=x["controller"], plan=x["plan"], start=x["start"], mu=mu, failure=x["failure"], estimator=name, steps=n, available=int(has.sum()),
                        abs_err=float(np.abs(err).sum()), sq_err=float((err**2).sum()), err=float(err.sum()), over=int((err > 0.05).sum()), under=int((err < -0.05).sum()),
                        bad=int(bad.sum()), raised=int(raised.sum()), bad_braking=int((bad & braking).sum()), braking=int(braking.sum()), longest_bad_s=runs_of(bad) * TS,
                        high=int(high.sum()), useful=int((used >= 0.75).sum()), reserve=float(np.clip((used - 0.6) / (mu - 0.6), 0, 1).sum()) if mu > 0.6 else np.nan,
                        first_useful_s=(k + SKIP) * TS if k is not None else np.nan, first_useful_m=float(prog[k]) if k is not None else np.nan,
                        first_high_s=(h + SKIP) * TS if h is not None else np.nan))
    return out


def evaluate(which, workers=8):
    """Out-of-track estimates for every case. dev: leave one track out. val: fitted on all development tracks. Returns the scores of every
    lap, what was fitted, and the estimates themselves for the laps with the Phase I plan."""
    set_up()
    t0, parts, series = time.time(), [], {}
    dev, (laps, rows, col) = load("dev")[0], load(which)
    with ProcessPoolExecutor(workers) as ex:
        def prep(w, case, idx):
            out = {}
            for part, r in zip(chunks := np.array_split(idx, workers * 4), ex.map(prepare, [(w, case, list(i)) for i in chunks])):
                out.update(zip(part, r))
            return out

        ok = dev.mu.isin(MAIN).to_numpy() & (dev.failure == "").to_numpy()
        p = prep("dev", "train", np.flatnonzero(ok))
        held = list(dev.track.unique()) if which == "dev" else [None]
        models = dict(zip(held, ex.map(fit, [dev] * len(held), [p] * len(held), [ok & (dev.track != t).to_numpy() for t in held])))
        print(f"  fitted, {time.time() - t0:.0f} s", flush=True)
        for case in CASES:
            q = prep(which, case, np.arange(len(laps)))
            for i in range(len(laps)):
                x = laps.iloc[i]
                est = estimates(models[x["track"] if which == "dev" else None], q[i])
                parts += [dict(case=case, **r) for r in score_lap(est, x, rows[x["first"]:x["last"]], col)]
                if x["plan"] == PLANS[0]:
                    for k, (mean, used, _) in est.items():
                        series.setdefault(f"{case}|{k}", []).append(np.stack([mean, used], axis=1).astype(np.float32))
            print(f"  scored {case}, {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(parts), {str(t): {k: float(m[k]) for k in ("margin", "margin_net", "threshold", "mean")} for t, m in models.items()}, {k: np.concatenate(v) for k, v in series.items()}


if __name__ == "__main__":
    import json

    which = sys.argv[1]
    set_up()
    print(check_leaks(which))
    d, info, series = evaluate(which, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    np.savez_compressed(OUT / f"estimates_{which}.npz", **series)  # not in git, like the laps
    out = pathlib.Path(__file__).parent / "step2a1_tables"
    out.mkdir(exist_ok=True)
    d.to_csv(out / f"laps_{which}.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
    (out / f"fitted_{which}.json").write_text(json.dumps(info, indent=1) + "\n")
