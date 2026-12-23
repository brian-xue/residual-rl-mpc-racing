"""Checks before training on the capped plan (docs/fixed_cap_retrain_plan.md).

    uv run python results/analysis/cap_retrain/check_env.py env       # does every plan-dependent term use the cap?
    uv run python results/analysis/cap_retrain/check_env.py init      # fine-tuning at step 0 = the frozen policy
    uv run python results/analysis/cap_retrain/check_env.py zero      # S-E's crash rate on the capped training distribution
    uv run python results/analysis/cap_retrain/check_env.py screen    # held-out start screen

env: three envs, same seed and random actions. A = capped config at a_lat 8. B = uncapped config ASKED for the cap level.
C = uncapped config at a_lat 8. If any observation or reward term still read the requested plan, A would differ from B;
C shows the test can see a difference. The plan-dependent observation entries are also recomputed from the capped plan.
"""

from __future__ import annotations

import copy
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pilot.closedloop import LapSim, Scenario, Track  # noqa: E402
from pilot.protocol import TRACKS  # noqa: E402
from pilot.residual_env import PREVIEW_T, ResidualRacingEnv  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
CAPPED = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res_cap.yaml"))
UNCAPPED = yaml.safe_load(open(ROOT / "configs/pilot_st_pacejka_slip_res.yaml"))
CAP = CAPPED["speed_plan"]["a_lat_cap"]
STARTS = [25.0, 125.0, 225.0, 325.0]


def diff_configs(a, b, path=""):
    for k in sorted(set(a) | set(b)):
        if isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            yield from diff_configs(a[k], b[k], f"{path}{k}.")
        elif a.get(k) != b.get(k):
            yield f"{path}{k}"


def rollout(cfg, a_lat, mu, s0, seed, n=400, probe=False):
    env = ResidualRacingEnv(cfg, seed=seed)
    o, _ = env.reset(seed=seed, options=dict(a_lat=a_lat, mu_scale=mu, start_s=s0))
    rng = np.random.default_rng(seed + 99)
    act, obs, rew, err = np.zeros(2), [o], [], 0.0
    for _ in range(n):
        act = np.clip(0.9 * act + 0.1 * rng.normal(size=2), -1, 1)  # smooth random actions keep the car on track
        sim = env.sim
        if probe:  # recompute every plan-dependent term from the capped plan, independently of the env
            pl = env.track.plan(CAP, None, True)
            s_ext, v_ext = np.r_[sim.ref.s, sim.ref.length], np.r_[pl, pl[0]]
            ap = pl * np.gradient(pl, sim.ref.ds)
            at = lambda s, y: np.interp(np.mod(s, sim.ref.length), s_ext, y)  # noqa: E731
            sa = sim.s + max(sim.v, 0.5) * np.asarray(PREVIEW_T)
            want = np.r_[(sim.v - at(sim.s, v_ext)) / 2, at(sa, v_ext) ** 2 * sim.ref.kappa_at(sa) / 8,
                         at(sa, np.r_[ap, ap[0]]) / 4]
            err = max(err, np.abs(np.clip(want, -5, 5) - np.r_[o[3], o[16:22], o[23:29]]).max())
            p0, vp0 = sim.progress, None
        o, r, term, trunc, _ = env.step(act)
        if probe and not (term or trunc):
            w, vp0 = CAPPED["residual"]["reward"], at(sim.s, v_ext)
            res, ares = act[0] * env.r_max, act[1] * env.ra_max
            want = (w["progress"] * (sim.progress - p0) / (vp0 * sim.Ts) - w["e_y"] * sim.e_y**2 - w["res"] * res**2
                    - w["dres"] * (res - pr) ** 2 - w["off_track"] * (sim.off_in_interval > 0) - w["ares"] * ares**2
                    - w["dares"] * (ares - pa) ** 2 - w["beta"] * max(abs(sim.st[6]) - w["beta_soft_rad"], 0) ** 2) \
                if len(rew) else r
            err = max(err, abs(want - r))
        pr, pa = act[0] * env.r_max, act[1] * env.ra_max
        obs.append(o), rew.append(r)
        if term or trunc:
            break
    return np.array(obs), np.array(rew), err


def _env_case(case):
    i, mu, s0 = case
    A, B, C = (rollout(c, a, mu, s0, i, probe=c is CAPPED) for c, a in ((CAPPED, 8.0), (UNCAPPED, CAP), (UNCAPPED, 8.0)))
    n = min(len(A[0]), len(C[0]))
    same = A[0].shape == B[0].shape and np.array_equal(A[0], B[0]) and np.array_equal(A[1], B[1])
    dc = float(np.abs(A[0][:n] - C[0][:n]).max())
    lo = [rollout(c, 4.0, mu, s0, i)[:2] for c in (CAPPED, UNCAPPED)]
    low = np.array_equal(lo[0][0], lo[1][0]) and np.array_equal(lo[0][1], lo[1][1])
    # do the two plans differ anywhere the shorter rollout could see (visited stretch + 1 s preview)?
    tk = Track(CAPPED)
    dist = 0.05 * n * 8.0 * A[0][:n, 2].mean() + 8.0 * A[0][:n, 2].max()
    seen = np.mod(tk.ref.s - s0, tk.ref.length) <= dist
    gap = float((tk.plan(8.0, None, True) - tk.plan(CAP, None, True))[seen].max())
    return dict(mu=mu, s0=s0, steps=len(A[1]), cap8_equals_uncapped_at_cap=same, recomputed_max_err=A[2],
                plan_gap_seen=gap, differs_from_uncapped8=dc, a_lat4_unchanged=low,
                ok=same and low and A[2] < 1e-5 and ((dc > 0.05) == (gap > 0.1)))


def cmd_env():
    keys = list(diff_configs(CAPPED, UNCAPPED))
    print("config keys that differ from arm R's:", keys)
    with ProcessPoolExecutor(5) as ex:
        d = pd.DataFrame(ex.map(_env_case, [(0, 1.0, 0.0), (1, 0.8, 120.0), (2, 0.6, 210.0), (3, 0.7, 330.0), (4, 0.6, 60.0)]))
    print(d.to_string(index=False, float_format=lambda x: f"{x:.2g}"))
    good = d.ok.all() and (d.plan_gap_seen > 0.1).sum() >= 3 and keys == ["residual.out", "speed_plan.a_lat_cap"]
    print("ENV CHECK", "PASS" if good else "FAIL")
    if not good:
        sys.exit(1)


def cmd_init():
    import torch
    from stable_baselines3 import PPO
    env = ResidualRacingEnv(CAPPED, seed=0)
    for k in (0, 2):
        rd = ROOT / f"results_st_pacejka/slip_rl/R/s{k}"
        src = PPO.load(rd / rd.joinpath("protocol_selected.txt").read_text().strip(), device="cpu")
        pc = CAPPED["residual"]["ppo"]
        new = PPO("MlpPolicy", env, device="cpu", seed=k, policy_kwargs=dict(
            log_std_init=pc["log_std_init"], net_arch=list(pc["net_arch"]), activation_fn=torch.nn.Tanh))
        x = np.random.default_rng(0).normal(size=(500, env.obs_dim)).astype(np.float32)
        d0 = np.abs(new.predict(x, deterministic=True)[0] - src.predict(x, deterministic=True)[0]).max()
        new.policy.load_state_dict(src.policy.state_dict())
        d1 = np.abs(new.predict(x, deterministic=True)[0] - src.predict(x, deterministic=True)[0]).max()
        print(f"seed {k}: max |action difference| before loading {d0:.3f}, after {d1:.1e}; "
              f"std {new.policy.log_std.exp().detach().numpy().round(3)}")


def _zero(seed):
    env, rows = ResidualRacingEnv(CAPPED, seed=seed), []
    for _ in range(30):
        env.reset()
        ret, done = 0.0, False
        while not done:
            _, r, term, trunc, info = env.step(np.zeros(2))
            ret, done = ret + r, term or trunc
        rows.append(dict(ret=ret, len=env.n, outcome=info["outcome"], crash=term))
    return rows


def cmd_zero():
    with ProcessPoolExecutor(8) as ex:
        d = pd.DataFrame([r for rs in ex.map(_zero, range(9000, 9008)) for r in rs])
    d.to_csv(OUT / "zero_action.csv", index=False, float_format="%.4f")
    print(f"zero action, capped training distribution, {len(d)} episodes: crash rate {d.crash.mean():.3f}, "
          f"return {d.ret.mean():.1f}, length {d.len.mean():.0f}\n{d.outcome.value_counts().to_string()}")


def cmd_screen():
    rows = []
    for t in TRACKS:
        cfg = {**copy.deepcopy(CAPPED), "track": t}
        tk = Track(cfg)
        for s0 in STARTS:
            for a in (4.0, 8.0):
                sim = LapSim(tk, Scenario(a, 1.0, s0), 0.0, cfg, log=False)
                while not sim.done and sim.t < 2.0:
                    sim.plan(), sim.apply(0.0, 0.0), sim.advance_interval()
                sim.kernel and sim._sync_kernel_metrics()
                rows.append(dict(track=t, start_s=s0, a_lat=a, length=round(tk.ref.length, 1), outcome_2s=sim.outcome or "running",
                                 off_steps=sim.n_off, max_ey=round(sim.max_ey, 3), bad=bool(sim.outcome or sim.n_off)))
                sim.close()
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "start_screen.csv", index=False)
    print(d.to_string(index=False))
    print("dropped starts:", d[d.bad][["track", "start_s"]].drop_duplicates().to_numpy().tolist())


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(f"== {c}", flush=True)
        globals()[f"cmd_{c}"]()
