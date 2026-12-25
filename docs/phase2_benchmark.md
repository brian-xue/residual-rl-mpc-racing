# Phase II benchmark

The measuring tools for the [Phase II plan](phase2_plan.md): what is driven, how it is timed, and what was checked before any plan is ranked. Settings are in [configs/phase2.yaml](../configs/phase2.yaml). The scenarios made from them are in [benchmarks/phase2_v2/](../benchmarks/phase2_v2/manifest.json) and do not change; a new version needs its own folder. Version 1, [benchmarks/phase2/](../benchmarks/phase2/manifest.json), was used for the step 0 reference below; its disturbed starts are the raw set of version 2.

## What is driven

| Kind | One run | Per track and controller | Used for |
| --- | --- | --- | --- |
| `laps` | one lap from a steady state | 4 friction levels × 3 starts | safety; regression against Phase I |
| `p2` | 3 s after a disturbed start | two sets of 100 draws, 25 per friction level | disturbance rejection |
| `recovery` | a whole lap after a disturbed start, and the same lap undisturbed | the first 20 of each set | time lost, time to recover |
| `stints` | a warm-up lap and five timed laps, without a reset | 4 friction levels × 1 start | pace and consistency |

Controllers: SlipMPC, and the frozen Phase I residual with seeds 0, 1 and 2. Friction μ/μ₀: 0.6, 0.65, 0.8, 1.0. The stress level 0.55 can be added to `laps` and is only reported.

The 16 speed plans of step 1 are named after their limits: `v10_a4_b4.94` is 10 m/s top speed, 4 m/s² acceleration and 4.94 m/s² braking (4.93906, the exact corner cap). `v8.4_a4_b4` is Phase I. Changing a plan changes nothing else: not the line, the corner cap, or any MPC setting.

## Definitions the plan left open

- **P2 draws.** 100 per track: 400 per controller on the development tracks and 600 on the validation tracks. The accepted rise of 1 percentage point is therefore 4 or 6 more failures. The draws are new; the offsets and the 3 s are those of Phase I.
- **Invalid starts.** A draw is replaced before anything drives it if the car would be off track, within 5 cm of a wall, or need more than 90% of the grip on the fastest of the 16 plans, or if any of the 16 plans has no steady cornering state there. So the same draws are valid for every plan and none has to be dropped later. The manifest counts the replacements. Plans outside this grid need the same check first.
- **Recovered.** The car is within 5 cm and 0.2 m/s of *its own undisturbed lap* at the same place, and stays there for 1 s. The time counted is when that second begins. A comparison with the line itself would penalize the residual, which runs a few centimeters beside it by habit. If the undisturbed lap is unsafe there is nothing to compare with, and the run is counted as having no reference.
- **Time lost.** Disturbed minus undisturbed lap time over the same lap. It includes the speed offset at the start, so it can be negative.

## Timing

- **Gates** are fixed lines on the map, at right angles to the Phase I line: start/finish at the track's first standard start, and both ends of every corner. A corner is where the curvature forces the Phase I plan below 8.4 m/s; corners less than 5 m apart count as one. Sectors `S1, C1, S2, …` lie between gates. Gates stay where they are when the plan or the line changes.
- **Crossing times** are interpolated between the 50 ms samples from position and speed. They differ by less than 0.1 ms from the simulator's 100 Hz positions. A gate counts once per lap, near its expected distance, and only in driving direction.
- **Stints.** The timed laps start at the first crossing after the warm-up lap. The car, the actuators and the controller carry on across the line. A stint that fails is unsafe, whatever lap it fails on, and its finished laps do not enter the pace.
- **Single laps** begin at the plan's own speed, so a faster plan starts with more speed. That is why pace is judged on stints.

## Scores

`pilot.score` applies the rules of the plan: safety per seed and friction level, with lost and rescued runs listed; the P2 rise; gains averaged within each track and friction level first; and missing pairs named instead of dropped silently. Positive gains are faster. Consistency is the standard deviation of the five laps, the worst lap, and the spread over the three starts.

## Reverse driving and generated lines

These two were only needed for the final test, and are separate from the forward sweep.

- `reference.direction: reverse` drives the same line the other way. Starts, gates and draws are made for the reversed track by the same rules.
- [`pilot.line`](../pilot/line.py) makes a line from the centerline, the track width and the walls, for tracks that have none (Montreal, Shanghai). It picks the fastest of five minimum-curvature candidates that pass the footprint check.

The manifest lists the commit and file hashes it was made from. Every run records which of these files have changed since.

The final tracks were opened only in [step 5](phase2_step5.md), after its protocol had been frozen and pushed. This code made their starts, gates and draws too. They are in [benchmarks/phase2_step5/](../benchmarks/phase2_step5/manifest.json).

## Step 0 checks

| Check | Result |
| --- | --- |
| Phase I baseline, `pilot.baseline check --full` | 352 laps, largest difference 0 |
| Phase I laps through this harness, against the frozen ones | 192 of 192 laps, largest difference 0 |
| Rust and Python kernels | identical |
| Laps in a stint | the first lap equals the single lap bit for bit; one controller reset per run |
| Sectors add up to the lap | 315 timed laps, exact |
| Six laps in one run | 63 of 64 stints safe, no timeout. The other is SlipMPC's known crash at Austin, friction 0.6 |
| Gate times against 100 Hz positions | within 0.1 ms |
| Reverse | heading, curvature, wall sides, speed passes and gates mirror correctly; on the four development tracks SlipMPC and residual seed 2 had 0 unsafe laps of 48 each |
| Generated lines, supplied line withheld | planned 0.3% faster to 1.0% slower (limit 1.5%), no contact |

## Phase I on this benchmark

The reference for step 1: four development tracks, Phase I plan ([tables](../results/phase2/step0_reference/run.json)).

| | SlipMPC | Residual s0 / s1 / s2 |
| --- | --- | --- |
| Unsafe single laps, of 48 | 3 | 0 / 0 / 0 |
| Failed stints, of 16 | 1 | 0 / 0 / 0 |
| Failed P2 starts, of 400 | 24 | 16 / 19 / 16 |
| … without the 15 that fail for all four | 9 | 1 / 4 / 1 |
| Standard deviation of five laps, mean | 2.0 ms | 1.7 / 1.3 / 1.5 ms |
| Spread over three starts, mean | 7 ms | 8 / 8 / 8 ms |
| Time to recover from P2, median | 0.35 s | 0.40 / 0.40 / 0.35 s |
| Time lost to P2, mean | 8 ms | 7 / 7 / 7 ms |
| Unsafe stress laps at 0.55, of 12 (not judged) | 12 | 6 / 3 / 6 |

- **Lap-to-lap spread is almost nothing**, because the simulator has no noise. The measure can show that a plan makes the car *less* repeatable. It leaves no room to show a meaningful improvement.
- **Recovery is fast and cheap** when the car stays off the walls. What P2 mostly tests is whether it does.

## Two sets of disturbed starts

Some P2 draws put the car a few centimeters from a wall and pointing at it. A faster plan starts faster at the same place, so these starts get harder with the plan, whatever the controller does. Both effects matter, so there are two sets with 100 draws per track each:

| Set | Draws | Question |
| --- | --- | --- |
| **P2-raw** | all original draws, unchanged, with their original numbers 0–99 | How robust is the whole system, including the cost of higher speed? |
| **P2-screened** | the same, but draws that fail the fixed-action screen are replaced | How well does the controller recover? |

**Fixed-action screen.** A draw is driven for 0.6 s with each of six constant commands: straight, full left and full right, each with and without 5 m/s² of braking. It fails if all six end at a wall on *any* of the 16 plans. The replacement for draw *k* has the number 100 + *k*, the same friction, and comes from a separate fixed random stream. Every controller and plan gets the same screened set. [`p2_draws.csv`](../benchmarks/phase2_v2/p2_draws.csv) holds both sets, the plans each draw failed on (`failed_screen`) and which draw a new one replaces (`replaces`).

| Raw draws that fail the screen at top speed | Development, of 400 | Validation, of 600 |
| --- | --- | --- |
| 8.4 m/s | 20 | 16 |
| 10 m/s | 26 | 21 |
| 12 m/s | 30 | 28 |
| 14 m/s = replaced in P2-screened | 33 | 32 |

Only the top speed matters here, not the acceleration or braking limit. The replaced draws start closer to a wall: median 0.15 m, against 1.36 m for the others.

**Failing the screen does not mean unrecoverable.** The screen tries six constant commands; a controller can change its command every 50 ms. On the Phase I plan, 20 development draws fail the screen, and at least one controller saves 7 of them:

| Phase I plan, development | SlipMPC | s0 | s1 | s2 |
| --- | --- | --- | --- | --- |
| Failed P2-raw draws, of 400 | 24 | 16 | 19 | 16 |
| Draws that fail the screen on this plan (20): saved | 4 | 6 | 5 | 7 |
| All replaced draws (33): saved | 17 | 19 | 18 | 20 |
| Failures among the 367 draws that both sets share | 8 | 2 | 4 | 3 |

An earlier version of this page called these starts impossible to save. That was wrong.

## Step 1 protocol

Results: [step 1 report](phase2_step1.md).

Fixed before any plan was ranked. Rules and numbers are in `selection` in [configs/phase2.yaml](../configs/phase2.yaml), the code in [`pilot.score`](../pilot/score.py).

1. **Development, all 16 plans:** single laps and both P2 sets. Then stints for every plan that passes laps and P2-screened for at least one controller family, always with all four controllers.
2. **Verdict** per plan and family, always against the same controller on the Phase I plan. The residual family passes only if all three seeds do.
   - *Qualified:* no more unsafe laps at any friction level, at most 1 percentage point more failures on P2-screened **and** on P2-raw, no more failed stints.
   - *Trade-off candidate:* the same, but P2-raw fails. It is faster and does not keep Phase I robustness, so it can never replace the baseline.
3. **Validation:** up to three plans per family, qualified ones first, by the flying-lap gain of the worst seed. The fastest passing 10 m/s plan is always included.
4. **Selection on validation:** on the shortlist, qualified again, and at least 5% faster on flying laps for every seed. Otherwise Phase I stays.
5. **Common budget:** SlipMPC is also judged against each residual seed's Phase I failures, so that both families can be compared at the same level of safety.

The limits are selection criteria on a finite sample. Passing them does not prove equal safety.

**Diagnostics**, which no rule uses: the share of control steps with a policy input outside its training range, and one profile per sector (speeds, braking and acceleration points, wall clearance, tire use, what limited the car). The training runs did not save their inputs. The ranges in [`policy_inputs.csv`](../benchmarks/phase2_v2/policy_inputs.csv) come from replaying the training environment with the finished policies, 64,000 steps per seed, so the true ranges are somewhat wider.

Before the freeze, the code was tried once with the fastest plan on Austin. No rule or limit was changed afterwards.

### Runs added after the development ranking

On the development tracks, no plan above 8.4 m/s passed the rules for either family ([runs](../results/phase2/step1_dev/run.json)). The following was written down before any of it was driven:

- **Sector diagnostics, development tracks.** Beyond the stints the protocol asks for: `v10_a4_b4` with all four controllers, and `v14_a4_b4` and `v14_a4.94_b4.94` with SlipMPC and seed 2.
- **Recovery laps, development tracks.** For the Phase I plan and `v10_a4_b4`.
- **Validation.** The plan asks for a 10 m/s comparison in any case. `v10_a4_b4` is driven beside the Phase I plan, because it is the 10 m/s plan with no unsafe residual laps and the fewest failed disturbed starts. This only describes it. It failed on the development tracks, so it cannot be selected, whatever happens on validation.

Added later, after the recovery laps and before it was driven:

- **More start positions, development tracks.** In the recovery runs, one undisturbed lap at 10 m/s failed (residual seed 0, Silverstone, friction 0.6). It had not begun at one of the three standard starts. So the Phase I plan, `v10_a4_b4` and `v14_a4_b4` are driven at friction 0.6 from 16 more evenly spaced starts per track ([script](../results/phase2/step1_more_starts.py)). No rule uses these laps.

## Commands

```bash
uv run python -m pilot.bench check
```

```bash
uv run python -m pilot.bench run --kinds laps stints --plans v8.4_a4_b4 v10_a4_b4 --out runs/bench
```

```bash
uv run python -m pilot.bench report runs/bench
```

`select` applies the step 1 rules to one results folder. On validation it needs the shortlist frozen after development, and only plans on it can be selected. Plans driven for information are named with `--descriptive`:

```bash
uv run python -m pilot.bench select results/phase2/step1_val --stage val --shortlist results/phase2/step1_shortlist.txt --descriptive v10_a4_b4
```

Add `--traces` to save the full [telemetry](telemetry.md) of every run, and `--reverse` to drive the other way.

```bash
uv run python -m pilot.line --check
```

`check` repeats the exit checks below in about 4 minutes and needs the [policy files](reproducing.md#get-the-policy). A missing policy stops a run; it is never skipped.
