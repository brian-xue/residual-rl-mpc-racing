# Reproducing and running things

What a fresh clone can run, what is missing from it, and how to get the rest.

## Install

Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --no-group rust
```

This is enough for everything here. The optional Rust core makes kinematic-MPC laps about 6× faster with identical results; it needs a Rust toolchain and `cmake`:

```bash
uv sync
```

With Homebrew's rustup, put it on the path first: `export PATH="/opt/homebrew/opt/rustup/bin:$PATH"`. If you installed without Rust, add `--no-group rust` to every `uv run` as well, or `uv` will try to build it. A config with `kernel: rust` then prints a warning and uses the Python loop.

Gym-Khana downloads a track map the first time it is used, into `~/.gymkhana/maps/`.

## What is in the repository and what is not

| Artifact | In a fresh clone? | How to get it |
| --- | --- | --- |
| Source, configs, result tables, reports | yes | – |
| Checkpoints of the early policies (`results/residual`, `results/ff_residual`, `results_st_pacejka/{residual,residual_dual,residual_dual_wall}`) | yes, one each | – |
| **Arm R checkpoints: the recommended steering residual** | **no** (git-ignored, not in a release) | retrain, see below |
| Checkpoints of the multi-seed, multi-track, history and capped-plan runs | no | retrain with the script named in each report |
| Lap GIFs | no | release [`results-v1`](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/results-v1); early controllers only |
| Track maps | no | downloaded by Gym-Khana. The unseen-track study used 16 maps from [F1TENTH_Racetracks](https://github.com/TeoIlie/F1TENTH_Racetracks) v1.4.0; hashes in [maps_sha256.txt](../results/analysis/generalization/maps_sha256.txt) |
| Some raw traces and rollouts (for example slip_rl stage 5, the friction-probe rollouts) | no, too large | rerun the script named in the report |

## Drive the current controller

**There is no config file or command for the recommended controller.** Its three deviations from the arm R config are set in the evaluation code, [common.py](../results/analysis/generalization/common.py):

| Setting | Where it is set |
| --- | --- |
| Corner cap 4.94 m/s² | [pilot_st_pacejka_slip_res_cap.yaml](../configs/pilot_st_pacejka_slip_res_cap.yaml), `speed_plan.a_lat_cap` |
| Top speed 8.4 m/s | `common.py`, overrides the config's 8.0 |
| Acceleration output forced to 0 | `common.py`, class `Steer` |

From the repository root:

```bash
PYTHONPATH=results/analysis/generalization uv run python -c "
from common import drive, job, starts
r = drive(job('SE', 'Austin', 8, 1.0, starts('Austin')[0]))   # controller, track, a_lat, mu/mu0, start
print(r['outcome'], r['lap_time'], r['max_ey'])"
```

- `'SE'` is SlipMPC alone on the recommended plan. It works in a fresh clone and completes this lap in about 60.3 s.
- `'R/s2'` adds the steering residual (also `'R/s0'`, `'R/s1'`). It needs the arm R checkpoint and otherwise stops with `FileNotFoundError`.
- At μ/μ₀ 0.6, `'SE'` hits the wall in turn 1 and `'R/s2'` completes the lap. That pair is drawn in [austin_turn1.png](assets/austin_turn1.png) by [austin_turn1.py](assets/austin_turn1.py).

## Retrain arm R

About 40 minutes per seed on an Apple M4. This writes into the folder where the evaluation code looks for the policy. **It overwrites that seed's committed `train_log.csv`**, so work on a branch:

```bash
uv run python -m pilot.train_residual --config configs/pilot_st_pacejka_slip_res.yaml --seed 2 --out results_st_pacejka/slip_rl/R/s2
```

Then select the checkpoint with the published rule. This also overwrites that seed's `protocol_*` tables:

```bash
uv run python -m pilot.protocol run --config configs/pilot_st_pacejka_slip_res.yaml --run-dir results_st_pacejka/slip_rl/R/s2
```

Exact equality with the published weights was not checked, across machines or on the same one. Expect similar behaviour, not identical laps.

## Other entry points

| Command | What it does |
| --- | --- |
| `uv run python -m pilot.sim_checks --config configs/pilot_st_pacejka.yaml` | step, grip and regression checks of the plant (about 20 s) |
| `uv run python -m pilot.kernel_check` | checks that Rust and Python laps are identical (needs the Rust core) |
| `uv run python -m pilot.longitudinal --config configs/pilot_st_pacejka.yaml` | the 12 model-based controllers on Austin (about 15 min) |
| `uv run python -m pilot.eval_residual --config <config> --track <track> --model <ckpt.zip> --out <folder>` | sweep, fastest-lap search and GIF for an early residual policy (the kinematic-MPC ones) |
| `uv run python -m pilot.train_residual --config <config> --seed <n> --out <folder>` | trains a residual policy |

Give `--out` a new folder when you experiment. The default folders hold the published tables.

The exact commands of each study are at the end of its report. Those for the unseen-track study are in [generalization_plan.md](generalization_plan.md).

## Verified in December 2026

On an Apple M4 under macOS: install without Rust in a fresh clone, `pilot.sim_checks`, the `'SE'` lap above in that clone, `pilot.kernel_check`, `pilot.eval_residual` with a committed checkpoint, and the `'R/s2'` lap with the original local checkpoint. The training commands were **not** rerun.
