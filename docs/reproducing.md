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

**Only driving, no training:** `uv sync --no-group train` leaves out PyTorch and Stable-Baselines3. The policy is then evaluated in NumPy: [Driving without PyTorch](inference.md).

Gym-Khana downloads a track map the first time it is used, into `~/.gymkhana/maps/`.

## What is in the repository and what is not

| Artifact | In a fresh clone? | How to get it |
| --- | --- | --- |
| Source, configs, result tables, reports | yes | – |
| Checkpoints of the early policies (`results/residual`, `results/ff_residual`, `results_st_pacejka/{residual,residual_dual,residual_dual_wall}`) | yes, one each | – |
| The same three policies as NumPy files, `policies/` | yes | [Driving without PyTorch](inference.md) |
| **Arm R checkpoints: the recommended steering residual** | no | release [`v1.0.0`](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0); see [get the policy](#get-the-policy) |
| Checkpoints of the multi-seed, multi-track, history and capped-plan runs | no | retrain with the script named in each report |
| Lap GIFs | no | release [`results-v1`](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/results-v1); early controllers only. [`v1.0.0`](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0) has the current one |
| Track maps | no | downloaded by Gym-Khana. The unseen-track study used 16 maps from [F1TENTH_Racetracks](https://github.com/TeoIlie/F1TENTH_Racetracks) v1.4.0; hashes in [maps_sha256.txt](../results/analysis/generalization/maps_sha256.txt). The final test of Phase II added Montreal and Shanghai from the same release; hashes in [phase2_step5.yaml](../configs/phase2_step5.yaml) |
| Some raw traces and rollouts (for example slip_rl stage 5, the friction-probe rollouts) | no, too large | rerun the script named in the report |

## Drive a lap

SlipMPC alone works in a fresh clone:

```bash
uv run python -m pilot.demo --track Austin --controller slip-mpc --mu-scale 0.6
```

SlipMPC with the steering residual needs [the policy](#get-the-policy):

```bash
uv run python -m pilot.demo --track Austin --controller slip-rl --seed 2 --mu-scale 0.6
```

Several controllers on the same lap, with the same plan, friction and start state:

```bash
uv run python -m pilot.compare --track Austin --controllers slip-mpc slip-rl --mu-scale 0.6
```

| Option | Meaning |
| --- | --- |
| `--track` | any Gym-Khana map |
| `--mu-scale` | true friction / nominal friction. The controllers are not told |
| `--a-lat` | requested cornering level of the speed plan [m/s²], default 8. The config caps it at 4.94, so only lower values change the lap |
| `--start 1`, `2`, `3` or `--start-s METERS` | one of the standard start positions, or any other |
| `--seed` or `--checkpoint FILE` | Phase I policy 0, 1 or 2 (default 2), or any compatible policy file |
| `--policy-backend sb3` or `numpy` | [who evaluates the policy](architecture.md#backends). `numpy` uses the exported files in [policies/](../policies/), which need no download |
| `--config` | default [configs/phase1.yaml](../configs/phase1.yaml). Copy it to try other settings |
| `--mpc-backend fast` or `reference` | [which code computes the MPC](architecture.md#backends). The lap is the same to the last bit, `reference` takes longer |
| `--telemetry`, `--replay`, `--out` | save the lap, save an animation, and where (default `runs/`, git-ignored) |

With the default `--a-lat 8` a finished lap is reported as **not qualifying**. That is the rule of the experiments: a qualifying lap may be at most 5% slower than the *requested* plan, and the cap makes the driven plan about 11% slower than that on Austin. *Safe* is the relevant line then.

## Step through a run

The [debugging console](console.md) shows a run on a page in the browser: track, commands, telemetry, and what the controller remembers. It drives the saved failures of Phase II again, those after a push included. It can branch a run at any moment, for example to switch the residual off or to push the car, and it keeps a run with its branches in a file.

```bash
uv run python -m pilot.console
```

This checks on your computer that the demo cases end as they were saved, and that branches without a change are the same to the last bit (about 10 s). Cases whose policy file is missing are skipped, and it says so:

```bash
uv run python -m pilot.session
```

With `--all laps p2 recovery stints pushes` it drives all 5,684 failed runs of the final evaluation again and compares them with the saved rows (about 13 min on 6 cores). `--every 50` takes every 50th of each kind.

## Get the policy

The three policy files (about 0.5 MB each) are listed with their SHA-256 in [checkpoints.json](../baselines/phase1/checkpoints.json). They are files of the [v1.0.0 release](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0). To download them into `checkpoints/`:

```bash
uv run python -m pilot.checkpoints --download https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/v1.0.0
```

Only files that match their checksum are kept. To see which ones you have, and whether they are intact:

```bash
uv run python -m pilot.checkpoints
```

- **You already have the files:** put them in `checkpoints/` as `arm-r-seed0.zip`, `arm-r-seed1.zip`, `arm-r-seed2.zip`, or point to them with `--checkpoint-dir` or `--checkpoint`. Policies chosen by seed must match their checksum.
- **You only want to drive:** the same three policies are in the repository as [NumPy files](inference.md). Add `--policy-backend numpy`.
- **You want your own:** [retrain](#retrain-arm-r). A retrained policy will not match the checksums; pass it with `--checkpoint`.

If a policy is missing or does not fit, the commands stop with an error. They never fall back to another controller. Policy files contain pickled Python objects, so load only files you trust.

## Record and replay a lap

```bash
uv run python -m pilot.compare --mu-scale 0.6 --telemetry --out runs
```

This writes two files per lap: `.csv.gz` with one row per 50 ms, and `.json` with the settings, result, versions and a description of every column. [telemetry.md](telemetry.md) describes the format. A replay needs only these files and the track map, not the policy:

```bash
uv run python -m pilot.replay runs/Austin_mu0.6_alat8_s0_slip-mpc.csv.gz runs/Austin_mu0.6_alat8_s0_slip-rl_seed2.csv.gz --out runs/replay.gif
```

Use `--t0`, `--t1`, `--rate` and `--window` for a slow close-up, or `--still 7.95 --out frame.png` for one frame. Laps are synchronized by simulation time. `.mp4` works if `ffmpeg` is installed.

## Check the baseline

The [Phase I baseline](../baselines/phase1/manifest.json) records the commit, config, policies, maps, versions and 352 reference laps. Three checks, from quick to thorough:

```bash
uv run python tests/run.py
```

```bash
uv run python -m pilot.baseline check
```

```bash
uv run python -m pilot.baseline check --full
```

| Check | What it covers | Time |
| --- | --- | --- |
| unit tests (also in CI) | equality with the original experiment on a few Austin laps, resets, zero acceleration residual, equal starts, bad checkpoints, telemetry. For Phase II: starts, lines, pushes, the rules, and that the reports say what their tables say. For Phase III: that a session is an ordinary run, that branches, pushes and saved experiments are what they say, and what may be called safe. For Phases IV-A and IV-B: that nothing frozen has changed, that the cases are drawn again, and that the tables come out of the recorded runs. For Phase V-A: that both MPC backends drive the same lap, that a policy file which was replaced is noticed and one that does not fit is refused, that a comparison with noise can be repeated, and that driving needs no PyTorch. For Phase V-B: that nobody gets an experimental solver without asking, and that what it accepts is the exact solution | about 8 min |
| `check` | 8 laps on Austin, driven by the packaged code and by the original [common.py](../results/analysis/generalization/common.py) | about 25 s |
| `check --full` | 352 laps: four tracks, seven conditions, three starts, all policies, plus disturbed starts | about 5 min on 8 cores |

The packaged code computes the MPC with the backend `fast`, the original with the frozen code. `--mpc-backend reference` gives both the frozen code.

The two programs must agree **exactly**: start state, speed plan, policy inputs, commands, every logged state, outcome and errors. The checks also compare with saved laps. Those were made on one Mac; on other hardware or library versions small differences are likely there, and `--tolerance` sets what is accepted. Without the policy files, `check` skips those controllers and says so, and the unit tests use an untrained stand-in.

**Skipped is not passed.** 24 unit tests need the real policy files. Without them they are skipped, and `tests/run.py` lists each of them with the reason at the end. `--no-skips` makes a skipped test a failure. With the files in place, this drives the [failures and branches of Phase III](console.md#a-first-tour) with the real policies (about 3.5 min):

```bash
uv run python tests/run.py --no-skips -k test_phase1. -k test_phase3_policies -k test_phase4a -k test_phase4b -k test_performance -k test_phase5a -k test_phase5b -k test_phase5c
```

CI does both, and a third job tests the installation without PyTorch. The first runs all tests as in a fresh clone, the second downloads the three policy files of the [release](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0), compares their SHA-256 and accepts no skipped test.

## Drive the Phase II configuration

Phase II selected a faster setting for the same car, MPC and policy: 12 m/s top speed, on a line with at least 35 cm of room at every wall. **It is an experiment and not the default:** it did not pass its final test, and it copes much worse with a push that turns the car ([summary](phase2_summary.md)). The line is a saved file per track, and there is one for 22 tracks. This writes the settings for one of them:

```bash
uv run python -m pilot.final config --track Austin --out runs/phase2_austin.yaml
```

```bash
uv run python -m pilot.demo --config runs/phase2_austin.yaml --track Austin --controller slip-rl --mu-scale 0.6
```

It finishes in about 56.0 s, against 60.3 s with [configs/phase1.yaml](../configs/phase1.yaml). `pilot.compare` takes the same file. `--reverse` drives the track the other way. For a track without a saved line the command stops and lists those that have one.

## Repeat the final evaluation of Phase II

The [protocol](phase2_step5.md#protocol), the lines, the starts and the disturbances are saved with checksums, and the program refuses to run if one of the frozen files has changed. That is the case since [Phase V-A](phase5a.md), which changed how controllers are made. So take the code that the study ran, in a folder of its own. The same goes for the other steps of Phase II and for Phase IV:

```bash
git worktree add ../racing-phase2 06e2e68
```

The commands below belong into that folder. They need [the policy](#get-the-policy) and the maps of twelve tracks.

```bash
uv run python -m pilot.final check
```

```bash
uv run python -m pilot.final run --out runs/step5_again
```

```bash
PYTHONPATH=. uv run python results/phase2/step5_analysis.py --runs runs/step5_again --out runs/step5_again/tables
```

The first command measures the saved lines again (about 15 s). The second drives everything (about 80 minutes with 8 workers on an Apple M4). The third applies the frozen rules and prints the verdict. Without `--runs` and `--out` it does so for the published runs. [step5_causes.py](../results/phase2/step5_causes.py) and [step5_figures.py](../results/phase2/step5_figures.py) make the later analysis and the figures of the report in the same way, in about a minute. The commands of the earlier steps are in their scripts under [results/phase2/](../results/phase2/).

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

On an Apple M4 under macOS, with the original local policies: every command above except the training commands and a download from a real address. CI does that one, from the release. `pilot.sim_checks`, `pilot.kernel_check` and `pilot.eval_residual` with a committed checkpoint were run as well. The training commands were **not** rerun.

The commands for the Phase II configuration and the analysis of its final evaluation were run on 25 December. From the published runs, the analysis gives the same 18 tables again. The evaluation itself was driven once and not repeated as a whole. 14 of its laps were, with the same results. For the debugging console, all 5,684 failed runs of the evaluation were driven again on the same computer, 4,802 of them after a push. Each ended as it was saved, with the same outcome, safety verdict and other values. Their trajectories had not been saved and could not be compared. On GitHub's Mac a sample ended in the same way, with [small differences](phase3_summary.md#on-another-computer).
