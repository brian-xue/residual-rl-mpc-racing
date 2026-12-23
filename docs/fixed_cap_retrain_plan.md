# Plan: retrain arm R on the fixed-cap SlipMPC planner

Branch `explore/fixed-cap-retrain`. **Everything down to "Pilot results" was written before any training run and before any lap of the new held-out-start grid.**

## Question

The fixed cautious plan (`speed_plan.a_lat_cap: 4.93906`, [`plant_reward_audit.md`](plant_reward_audit.md) section 7) makes arm R safe without knowing μ. Arm R was trained without it. Does training on the capped plan help, and what happens to the acceleration residual: is it **less necessary**, or does it learn to **counteract** the cap?

## What changes and what does not

Only the speed plan the car is given changes. Plant, observations, actions, reward terms and weights, network, PPO settings, domain randomization, checkpoint selection and the qualifying rule are those of arm R (`configs/pilot_st_pacejka_slip_res_cap.yaml` differs from `..._slip_res.yaml` only in `a_lat_cap` and `out`).

- The capped plan must feed every plan-dependent term: the speed error, the planned lateral- and longitudinal-acceleration previews, SlipMPC's reference (so also the observed `a_mpc`), the initial speed, and the progress reward's denominator. `results/analysis/cap_retrain/check_env.py` tests this.
- Lap time is still judged against the **requested** (uncapped) plan.

## Arms

| Arm | Plan | Policy |
| --- | --- | --- |
| 1. S-E | capped | none |
| 2. Frozen R | capped | the published R/s0–s2 selected checkpoints |
| 3. Scratch | capped | new, random initialization |
| 4. Fine-tuned | capped | starts from R/s*k*'s selected checkpoint: policy, value network and exploration std are loaded; the optimizer and reward normalization start fresh; same PPO settings |

References, not arms: frozen R **without** the cap (how big the acceleration residual was before), and frozen R's own checkpoint at the pilot's step count, on the cap (separates "trained on the cap" from "trained for less time").

## Evaluation grids

- **Protocol grid:** the 144 laps of `pilot.protocol`, unchanged.
- **Held-out starts:** 4 tracks × a_lat {4, 8} × μ/μ₀ {0.6, 0.7, 0.8, 0.9, 1.0} × start {25, 125, 225, 325} m = 160 laps. No selection, reporting or earlier analysis lap starts there. Training on Austin starts anywhere on the lap, so on Austin these are new to selection and reporting only; on the other three tracks they are new altogether.
- **Start screen, before training:** a (track, start) is dropped for every arm if S-E with the cap leaves the track, hits a wall or spins within the first 2 s at μ/μ₀ 1.0. Evaluation laps start with zero yaw rate, so a start in mid-corner next to a wall tests the start pose, not the controller (seen before at Austin 150 m).
- **Distinct laps:** with the cap, a_lat 6 and 8 are the same plan, so they are the same lap judged against two reference times. Safety is counted on distinct laps (a_lat 4 and 8). Qualifying laps are counted on the full 144 to stay comparable.

## Metrics

- **Safety:** unsafe laps = not (completed, on track, |e_y| ≤ 0.5 m, no solver failure); crashes = spin or wall. By μ and by grid.
- **Lap time:** ratio to the requested plan, on cells that are safe for every arm compared.
- **Qualifying:** laps of 144 (5 % rule).
- **Residual actions:** mean and mean absolute value of both channels, and the share of steps with |a_res| ≥ 1.9 of 2.0 m/s².
- **Steering smoothness:** RMS change per control step of the steering command and of the steering residual [rad].
- **Where the cap binds** (B): control steps where the requested plan is more than 0.1 m/s faster than the capped plan.
- **Speed give-back** G = Σ_B (v − v_cap) / Σ_B (v_requested − v_cap). 0 = drives the capped plan, 1 = the cap is fully undone.
- **Necessity of the acceleration residual:** the same policy with a_res forced to 0 (the policy observes 0 as its previous value), steering residual kept.

## Verdicts on the acceleration residual (each arm against its frozen seed)

- **Less necessary** if both hold: mean |a_res| ≤ 0.75 × the *uncapped* frozen R's on the same cells; and forcing a_res = 0 adds at most 2 unsafe distinct laps per seed and costs at most 1 % lap time.
- **Counteracts the cap** if both hold: G is at least 0.10 above the frozen seed's; and mean a_res on B is at least 0.1 m/s² above it. It is **harmful** if unsafe laps also rise by more than 2 per seed.
- Both can be false. Both are computed at a_lat 8, where the cap binds.

## Pilot (now)

- Arms 3 and 4, seeds **0 and 2**, 500k steps each (4 runs, ≈ 7 min each). Seed 2 is included because frozen R/s2 has all 4 remaining capped crashes; seed 0 has none, so it cannot show a safety gain.
- Checkpoint chosen by the unchanged selection rule (24 Austin laps per checkpoint).
- **The pilot decides whether full training is worth it. It is not evidence for a winner.**

**Go to full training** if all hold:
1. *Plumbing:* `check_env.py` passes, no solver failures in any pilot lap, and the fine-tuned policy at step 0 acts exactly like the frozen one.
2. *Learning:* in the last 100k steps, each scratch seed's training crash rate is no higher than S-E's on the same capped training distribution (zero action), or is at most 0.10.
3. *Not simply undoing the cap:* for at least one retrained arm, unsafe distinct laps summed over the two seeds are ≤ frozen + 4.
4. *Room to gain:* for an arm that passes 3, either lap time is ≥ 1 point better than the frozen seeds (mean of two), or unsafe laps are fewer than frozen's.

If 3 fails for both arms, stop: the reward pays for undoing the cap, and more steps would only do it better. If only 4 fails, report "no signal"; full training is then a judgement call, not a default.

## Full training (only after the pilot, not started here)

Arms 3 and 4, seeds 0–2, 3M steps. A retrained arm **beats frozen R** if all hold:
1. unsafe distinct laps summed over 3 seeds ≤ frozen + 2;
2. median qualifying laps ≥ frozen + 10, or median lap-time ratio ≥ 1 point lower;
3. at least 2 of 3 paired seeds improve on whichever part of 2 is met;
4. median steering-command RMS change ≤ 1.2 × frozen's.

If 2 holds and 1 fails, the verdict is "buys speed by undoing the cap", not a win. Otherwise "no gain", and frozen R stays.

## Pilot results (2026-12-22; 2 seeds, 500k steps, not evidence for a winner)

Tables: `results/analysis/cap_retrain/report.txt` and `gate.txt`. The text above was not edited after training started (SHA-256 `9125d29a…` before and after). All 432 re-driven S-E, R/s0 and R/s2 laps have the status of the earlier fixed-0.8 laps. No start was dropped by the screen.

| Capped plan | Unsafe laps of 256 distinct (s0 / s2) | Qualifying of 144 (s0 / s2) | Lap time / requested plan, a_lat 8 * | Mean \|a_res\| * | Speed give-back * | RMS steering change [rad] * |
| --- | --- | --- | --- | --- | --- | --- |
| 1. S-E | 3 | 94 | 1.080 | – | 0.01 | 0.010 |
| 2. Frozen R | 0 / 6 | 106 / 118 | 1.060 / 1.047 | 0.56 / 0.71 | 0.07 / 0.23 | 0.012 / 0.012 |
| 3. Scratch | 0 / 6 | 120 / 118 | 1.046 / 1.046 | 0.52 / 0.54 | 0.22 / 0.22 | 0.011 / 0.011 |
| 4. Fine-tuned | **6 / 18** | 140 / 132 | 1.019 / 1.016 | **1.06 / 1.12** | **0.36 / 0.40** | 0.011 / 0.011 |

\* a_lat 8, on the 104 cells safe for every arm. None of these is at μ/μ₀ 0.6, because on every track some arm fails there.

### Go/no-go

| Condition | Result |
| --- | --- |
| 1. Plumbing | pass |
| 2. Learning (crash rate ≤ 0.10 in the last 100k steps) | pass: 0.027 and 0.033 |
| 3. Unsafe laps ≤ frozen (6) + 4 | scratch **pass** (6); fine-tuned **fail** (24) |
| 4. For scratch: ≥ 1 point faster, or fewer unsafe laps | **fail**: 0.7 points faster at a_lat 8, 0.4 slower at a_lat 4, 0.1 overall; unsafe laps equal |

**Full training is not triggered.** Fine-tuning stops here. Scratch is "no signal", which the plan calls a judgement call.

**Decided (2026-12-22): stop at the pilot.** No full training. Frozen arm R stays the policy for the capped plan.

### The acceleration residual

| Verdict (rules above) | Scratch s0 / s2 | Fine-tuned s0 / s2 |
| --- | --- | --- |
| Less necessary | no / no (\|a_res\| is 0.78 × the uncapped frozen policy's on both, limit 0.75; removing it costs 2.9 % / 2.8 % lap time) | no / no (1.60 × / 1.64 ×; costs 5.6 % / 5.9 %) |
| Counteracts the cap | yes / no | yes / yes |
| … harmfully | no / – | **yes / yes** |

- **Fine-tuning learns to push past the plan.** a_res is almost all one sign (mean +1.06 / +1.12 against mean size 1.06 / 1.12). Where the cap binds SlipMPC answers with −0.89 / −1.02 m/s², so most of the residual is cancelled and the rest is extra speed.
- **It is general overspeeding, not a response to the cap.** At a_lat 4, where the cap is inactive, the fine-tuned a_res is just as large (+1.13 / +1.26). The progress reward pays for exceeding whatever plan it is given.
- **Frozen R already does some of this** (give-back 0.07 / 0.23).
- **The acceleration residual buys speed, not safety.** With a_res forced to 0, all six policies have **0 unsafe laps of 128** at a_lat 8, against 36 in total with it (S-E: 3). They then lap at 1.077, close to S-E's 1.080. So on the capped plan the steering residual is enough for safety, and a_res acts like a higher speed cap that nobody chose.

### Friction and start positions

- **Every unsafe lap, S-E's included, is at μ/μ₀ 0.6 and a_lat 8.** From 0.7 up there is none for any arm.
- **Lap time hardly depends on friction** for any arm (≤ 0.6 points across μ on the same cells), so no arm uses extra grip when it is there.
- **Held-out starts change nothing:** same lap times within 0.1 points, and the same policies fail on the same tracks. The flip side is that a lap from any start meets the same corners, so the counts are not independent. By (policy, track), the failures are: frozen 1, scratch 1, fine-tuned 4.
- Several of these are not crashes but |e_y| just over 0.5 m: all 6 of scratch/s2's (0.51–0.55 m) and all 6 of fine-tuned/s0's (0.55–0.58 m), at Catalunya. Fine-tuned/s2 has 13 real crashes, frozen/s2 has 6.

### Limits

- Two seeds, 500k steps. Scratch matches frozen R's lap time and safety with a sixth of the 3M-step training run; more steps could help it or push it the way fine-tuning went. On the selection laps scratch was still getting faster (1.03 at 250k, 1.01–1.02 at 500k).
- There is no control that fine-tunes for 500k steps *without* the cap, so the drift cannot be blamed on the cap itself.
- At equal steps (frozen R's own 500k checkpoint on the capped plan, protocol grid only): 96 / 96 qualifying and 0 / 0 unsafe, against scratch's 120 / 118 and 0 / 2. Those two checkpoints were not chosen by the selection rule.

### Reproduce

```bash
.venv/bin/python results/analysis/cap_retrain/check_env.py env init screen zero
results/analysis/cap_retrain/run_pilot.sh                               # ≈ 20 min
.venv/bin/python results/analysis/cap_retrain/evaluate.py select        # ≈ 3 min
.venv/bin/python results/analysis/cap_retrain/evaluate.py lap           # 2,752 laps, resumable
.venv/bin/python results/analysis/cap_retrain/evaluate.py report && .venv/bin/python results/analysis/cap_retrain/gate.py
```
