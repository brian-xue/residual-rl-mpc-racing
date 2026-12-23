# Unseen tracks, standard starts and a retuned SlipMPC: does the frozen steering residual hold up?

Branch `explore/generalization-slipmpc`. **Everything down to "Results" was written before any lap of this study, and before any controller drove any of the 16 new tracks.** Only geometry (`geometry.csv`) was looked at.

## What is fixed

The configuration confirmed in [`accel_limiter_plan.md`](accel_limiter_plan.md) (v84+steer):

- **Planner:** a_lat_cap 4.939 m/s², acceleration and braking 4 m/s² with the friction ellipse, top speed 8.4 m/s. The same for every arm.
- **Policy:** the published arm R checkpoints s0–s2, trained on Austin only. The steering residual is applied and a_res = 0. Nothing is retrained in Experiments 1–3.
- **Limits, plant, delay compensation, horizon (N 20, Ts 0.05 s), validity checks:** the same for every arm. No controller sees μ.

No architecture changes. The only code change is the start state.

## Tracks

All 16 road circuits of the pinned map release (v1.4.0) that have a raceline and were never used here. All load, and their reference lines touch no wall. Split by `numpy.random.default_rng(20261223).permutation(16)`, first 6 = validation:

| Set | Tracks | Used for |
| --- | --- | --- |
| Seen (4) | Austin (policy training), Catalunya, Silverstone, Spielberg | start check, SlipMPC tuning, seen/unseen gap |
| Validation (6) | BrandsHatch, Monza, Oschersleben, Sakhir, Spa, Zandvoort | start check, zero-shot validation, choice of the SlipMPC finalist, decision on retraining |
| **Test (10)** | Budapest, Hockenheim, Melbourne, MexicoCity, MoscowRaceway, Nuerburgring, SaoPaulo, Sepang, Sochi, YasMarina | driven **once**, after every choice is frozen in `freeze.json` |

The runner refuses a test track unless `freeze.json` exists.

## Cells

Per track and arm, from the standard start at 0, 1/3 and 2/3 of the lap:

- **Main (15 laps):** a_lat 8 at μ/μ₀ {0.6, 0.65, 0.8, 1.0}, and a_lat 4 at 0.6.
- **Stress (3 laps):** a_lat 8 at μ/μ₀ 0.55, below the training range. Reported separately.

**Unsafe** = not (completed, on track, |e_y| ≤ 0.5 m, no solver failure). Laps from different starts share corners, so failures are also counted by track. **Lap time** is compared in pairs, on cells safe for both arms. **Cap use:** share of control steps with v²|κ| > 1.05 × cap, and mean lap peak, as before.

## Experiment 1: standard starts

**Now:** evaluation laps start at the planned speed with zero steering and zero yaw rate, which in a corner is not a state the car can be in. Training used kinematic steering and yaw rate, with zero sideslip and an MPC that believes its last command was 0.

**Standard start ("trim"):** the steady cornering state of the plant at the planned speed, curvature and planned acceleration (β and δ from the plant's own tires at the lap's μ, r = vκ, course along the line). The MPC's previous commands are set to the same steering and acceleration. Opt-in; defaults stay bit-identical.

**Check:** starts every 10 m on the seen and validation tracks, μ/μ₀ 0.6 and 1.0, a_lat 8, 2 s each: S-E with the zero, kinematic and trim starts; each R seed with trim. The reference is the *flying pass*: S-E through the same place on a lap started elsewhere.

Accepted if all hold:
1. **Consistent:** |r'| ≤ 1e-3 rad/s² and |β'| ≤ 1e-3 rad/s at every start, and each axle uses ≤ 95 % of its grip.
2. **No start-caused failure:** no trim start fails within 2 s where S-E's flying pass does not fail. For all arms.
3. **Small transient:** peak |e_y| in the first 2 s minus the flying pass's over the same stretch: 95th percentile ≤ 0.03 m, maximum ≤ 0.10 m (S-E).
4. **Nothing else changed:** earlier laps are reproduced exactly with the default start.

Starts are fixed fractions of the lap. None is dropped for its outcome.

### Perturbed starts (separate robustness test)

Trim start plus an offset, 3 s each. Uniform draws, the same for every arm:

| Level | e_y [m] | heading [rad] | speed [m/s] |
| --- | --- | --- | --- |
| P1 (training range for e_y and heading) | ±0.10 | ±0.05 | ±0.25 |
| P2 | ±0.20 | ±0.10 | ±0.50 |
| P3 | ±0.30 | ±0.15 | ±1.00 |

40 draws per track and level, anywhere on the lap, μ/μ₀ cycling through 0.6, 0.8, 1.0. A draw is rejected and redrawn, before any arm drives it, if the body is within 0.05 m of a wall, the car is off track, or v²|κ| exceeds 0.9 of the grip. **Failure:** wall, spin, off track, |e_y| > 0.5 m or a solver failure. Also reported: |e_y| > 0.15 m after 3 s.

The residual is **as robust as S-E** if its median-seed failure rate is at most S-E's + 2 points at every level, and ≤ 1 % at P1. It is **more robust** if at some level it is lower by at least 2 points for at least 2 of 3 seeds, with a two-sided sign test on discordant draws at p < 0.05, and higher by 2 points at none.

## Experiment 2: zero-shot generalization

Arms: S-E (published SlipMPC weights) and R/s0–s2 + steer. The verdict comes from the **test** tracks; validation is reported and may only influence Experiments 3 and 4.

The frozen residual **generalizes** if all hold on the main cells:
1. **Safe:** median-seed unsafe laps ≤ S-E's, and no seed exceeds S-E's by more than 2 % of the laps (3 of 150).
2. **No unseen gap:** the unsafe rate (three seeds pooled) is at most 3 points above the seen tracks' on the same cells.
3. **Not slower:** median-seed paired lap time at most 0.2 % slower than S-E, and no (seed, track) more than 1 % slower.
4. **Respects the cap:** each seed's share of steps over the cap ≤ S-E's + 1 point and mean peak ≤ S-E's + 0.05.

It **helps** if it also has at least 2 % of the laps fewer unsafe than S-E for at least 2 of 3 seeds, or is at least 0.5 % faster for at least 2 of 3 seeds.

## Experiment 3: retuned SlipMPC

**Free:** q_y, q_psi, r_du, q_terminal, q_v, q_a, r_da, and the soft slip limits alpha_f_max and alpha_r_max. **Not free:** everything under "What is fixed", and da_max.

| Stage | Candidates | Cells |
| --- | --- | --- |
| A | published + 63 Sobol points (log-uniform: weights × [1/5, 5], slip limits × [0.6, 1.6]) | 4 seen tracks, a_lat 8, μ/μ₀ {0.55, 0.6, 1.0}, start 0 (12 laps) |
| B | best 12 + published | 4 seen tracks, all cells (72 laps) |
| C | best 4 + published | 6 validation tracks, all cells (108 laps) |

**Rule at each stage:** only candidates that respect the cap (published's share + 1 point, peak + 0.05) → fewest unsafe main laps → fewest unsafe stress laps → lowest mean lap time relative to the driven plan, rounded to 0.1 % → lowest RMS e_y. At C the unsafe counts of B and C are added. The winner may be the published setting.

This favours the MPC: it is tuned on 10 tracks, the policy was trained on one.

**Verdict, test tracks, main cells, retuned S-E against the frozen residual on the published S-E:**
- **Residual better:** for at least 2 of 3 seeds, unsafe laps fewer by ≥ 2 % of the laps (3) and lap time not more than 0.2 % slower; or unsafe laps no more and lap time ≥ 0.5 % faster.
- **Retuned SlipMPC better:** the mirror image.
- **Otherwise: no meaningful difference.**

Secondary, not deciding: the frozen residual on top of the retuned SlipMPC (it was not trained on it), stress laps, perturbed starts.

## Experiment 4: small steering-only retraining pilot, only if warranted

Decided on **validation** results, before the test tracks are driven. An opportunity is meaningful if **(a)** at least one holds:
- the frozen residual's median seed has ≥ 3 unsafe of the 90 main laps;
- its median-seed failure rate at P1 and P2 together is ≥ 5 %;
- the retuned SlipMPC is ≥ 0.5 % faster or has ≥ 3 fewer unsafe laps;

**and (b)** steering can plausibly fix it: in at least half of the cells or draws concerned, some other arm on the same plan succeeds.

If yes: 2 seeds, 500k steps, steering only, existing observation, network, reward and PPO settings; its criteria are added here before training, and the pilot joins the single test run. If no: no training.

## Results

### Amendment 1 (after the first start check, before any validation-cell, tuning or test lap)

The trim start failed criteria 2 and 3 of Experiment 1: 3 of 804 S-E runs fail within 2 s (Monza 70 m and 210 m, Oschersleben 210 m, all at μ/μ₀ 0.6), and the largest excess is 0.116 m. They start in or at the entry of a corner beside a wall, where curvature and speed change within a car length, so a *steady* state is not the flying state there.

**Added rule, geometry only:** a nominal start is allowed where v²|κ| ≤ 0.25 × cap and |a_plan| ≤ 2 m/s² from the start to 5 m after it. Each nominal start (0, 1/3, 2/3 of the lap) moves forward to the first allowed point. The trim state is still used.

**Fresh check,** same four criteria, on start positions not run before: s = 5, 15, 25 … m, those that the rule allows, S-E and the three R seeds. The flying passes are the same. If it fails again, it is reported as failed and the rule is kept without further tuning.

Perturbed starts stay anywhere on the lap, as planned: they are the stress test. Their unperturbed failure rate is known from the first check (S-E 3 of 402 at μ/μ₀ 0.6, 0 of 402 at 1.0).

### Choices frozen before the test tracks

- **SlipMPC:** the tuning rule keeps the **published weights** (stages B + C: 3 unsafe main laps; the best other finalist, c54, has 5). So "retuned SlipMPC" and S-E are the same arm in the verdicts. c54 is driven as a secondary, non-deciding arm, so that a different tuning is also seen on the test tracks.
- **Retraining (Experiment 4): not triggered.** On validation: median-seed unsafe laps 0 of 90 (threshold 3); median-seed failure rate at P1 and P2 together 2.1 % (threshold 5 %); the retuned SlipMPC is neither faster nor safer. No condition of (a) holds.
- **Test arms:** S-E, R/s0–s2 + steer, c54. Laps and perturbed starts, once.

### Outcome (2026-12-23)

The text above was not edited after the freeze (SHA-256 in `freeze.json`). Tables: `report_test.txt`, `report_val.txt`, `starts_report.txt`, `starts_fresh_report.txt`, `tune_A/B/C.txt` in `results/analysis/generalization/`. No solver failures on the main cells.

**Answer.** On ten tracks nobody had driven, the frozen steering residual had no unsafe main lap for any seed, was 0.2–0.3 % faster than SlipMPC, and recovered from perturbed starts more often. Retuning SlipMPC did not beat its published weights. **Further training is not justified** by these results.

#### Test tracks

| | S-E = retuned SlipMPC | c54 (other tuning, secondary) | R/s0 | R/s1 | R/s2 |
| --- | --- | --- | --- | --- | --- |
| Unsafe main laps, of 145 | 5 | 6 | 0 | 0 | 0 |
| Unsafe stress laps (μ/μ₀ 0.55), of 29 | 29 | 27 | 17 | 2 | 5 |
| Lap-time gain over S-E [%] | – | −0.03 | 0.28 | 0.20 | 0.29 |
| Perturbed failures P1 / P2 / P3 [%] | 1.5 / 6.8 / 11.3 | 1.0 / 6.5 / 12.6 | 0.3 / 3.5 / 6.8 | 0.3 / 3.8 / 6.5 | 0.0 / 3.5 / 6.3 |
| RMS e_y [m] | 0.020 | 0.017 | 0.044 | 0.063 | 0.024 |
| RMS steering change per step [rad] | 0.0095 | 0.0118 | 0.0120 | 0.0111 | 0.0115 |
| Steps > 5 % over the cap [%] / mean peak | 0.12 / 1.05 | 0.07 / 1.04 | 0.13 / 1.05 | 0.13 / 1.05 | 0.13 / 1.05 |

| Experiment | Criteria | Verdict |
| --- | --- | --- |
| 1. Standard starts | first design failed 2 of 4; with Amendment 1 all 4 pass on fresh starts | **accepted** |
| 1. Perturbed starts | ≤ S-E + 2 points at every level, P1 ≤ 1 %; at P2 and P3 all three seeds ≥ 3 points lower, p ≤ 0.002 | **as robust, and more robust** |
| 2. Zero-shot | 1 safe, 2 no unseen gap (0 % on both), 3 not slower, 4 cap | **generalizes, and helps** (through safety; the speed gain is below the 0.5 % bar) |
| 3. Against retuned SlipMPC | all three seeds: 5 fewer unsafe laps, not slower | **residual better** |
| 4. Retraining | no trigger holds | **not run** |

#### Reading

- **The safety margin is real but narrow in scope.** S-E's 5 unsafe laps are all at μ/μ₀ 0.6 and come from 3 places on 2 of 10 tracks (Sochi 439 m, YasMarina 104 m and 200 m). From 0.65 up S-E is as safe as the residual. On the six validation tracks both had none, so 16 new tracks give 3 independent failures.
- **The perturbed starts are the stronger evidence:** S-E fails 78 of 1,197 draws, the seeds 39–42, with at most 3 draws per seed where the residual fails and S-E does not. The residual fails no more often than S-E on any test track.
- **Retuning has little to offer.** All finalists drive the plan to within 0.2 %, and the best two on the seen tracks were worse on validation. c54 fails at the same corners on the test tracks. The tuning differences (1–3 laps) are within noise; "published is best" really means "nothing found is clearly better".
- **The residual costs accuracy.** RMS e_y is 2.4–6.3 cm (s1 worst) against 2.0 cm for S-E, and the seeds steer 17–26 % less smoothly.
- **Below the training range (0.55) seeds differ a lot:** 17, 2 and 5 of 29. The plan asks for 87 % of the grip there, before braking.

#### Is further training justified?

No. The frozen residual leaves nothing to fix on the main cells, its perturbed failure rate at P1 and P2 together is 1.9 % (validation: 2.1 %, threshold 5 %), and no tuning is ahead of it. More lap time at this cap is not available to a steering-only policy in any large amount: every arm is already within 0.2 % of the driven plan. Training would be worth reopening for a *different* requirement: friction below 0.6, or less seed spread and steady offset.

If one seed has to be chosen, **R/s2**, on validation evidence alone: smallest offset, fewest perturbed failures, and joint fewest stress failures.

#### Deviations and faults

1. **Amendment 1** changed the start rule after the first check failed. It uses geometry only and was tested on start positions not run before.
2. **First test launch was wrong:** the shell passed all arm names as one string, so 180 laps with c54's weights were driven under a bad label. Nobody looked at the outcomes; the file was set aside and the run repeated.
3. **145 test laps, not 150:** two of YasMarina's nominal starts move to the same point. The duplicate was dropped for every arm (`laps.py`, changed after the freeze).
4. **3 of 1,200 perturbed draws dropped** for every arm, all P3 at μ/μ₀ 0.6: no steady state exists there, so the start is not feasible (`perturb.py`, changed after the freeze). None on validation.
5. **A bug in the report** printed "no meaningful difference" for Experiment 3 although all three seeds met "residual better" (a sum over booleans). Fixed after the test; the criterion was not touched.

#### Limits

- One simulator, one tire law, no noise, no model error besides μ and tire saturation. Same car as in training.
- Laps from different starts share corners, and draws share tracks, so p-values on draws are optimistic.
- The benefit rests on μ/μ₀ 0.6. The main cells are nearly saturated and cannot rank the seeds.
- All tracks come from one map family with the same width and the same wall rule.
- SlipMPC's horizon, model and delay compensation were not tuned.
- **The ten test tracks are now used.** They cannot serve as a held-out set again.

#### Reproduce

```bash
cd results/analysis/generalization && PY=../../../.venv/bin/python
$PY geometry.py; $PY starts.py; $PY starts.py fresh
$PY perturb.py val; $PY laps.py val SE R/s0 R/s1 R/s2; $PY laps.py seen SE R/s0 R/s1 R/s2
$PY tune.py A; $PY tune.py B; $PY tune.py C; $PY report.py val
./run_test.sh
```

Runs are resumable: remove a CSV to drive its laps again. The R checkpoints are not in git (see `.gitignore`); retrain them with `configs/pilot_st_pacejka_slip_res.yaml`.
