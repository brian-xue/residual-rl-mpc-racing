# Phase II benchmark (step 0)

The measuring tools for the [Phase II plan](phase2_plan.md): what is driven, how it is timed, and what was checked before any plan is ranked. Settings are in [configs/phase2.yaml](../configs/phase2.yaml). The scenarios made from them are in [benchmarks/phase2/](../benchmarks/phase2/manifest.json) and do not change; a new version needs its own folder.

## What is driven

| Kind | One run | Per track and controller | Used for |
| --- | --- | --- | --- |
| `laps` | one lap from a steady state | 4 friction levels × 3 starts | safety; regression against Phase I |
| `p2` | 3 s after a disturbed start | 100 draws, 25 per friction level | disturbance rejection |
| `recovery` | a whole lap after a disturbed start, and the same lap undisturbed | the first 20 of those draws | time lost, time to recover |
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

These two are only needed for the final test, and are separate from the forward sweep.

- `reference.direction: reverse` drives the same line the other way. Starts, gates and draws are made for the reversed track by the same rules.
- [`pilot.line`](../pilot/line.py) makes a line from the centerline, the track width and the walls, for tracks that have none (Montreal, Shanghai). It picks the fastest of five minimum-curvature candidates that pass the footprint check.

The manifest lists the commit and file hashes it was made from. It is written again, with the final scoring code, right before step 1.

The final tracks have not been touched. Their starts, gates and draws will be made by this code in step 5.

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

## Open: disturbed starts that nothing can save

Some P2 draws put the car a few centimeters from a wall and pointing at it. 15 of 400 fail for all four controllers on the Phase I plan, most within 0.3 s. A faster plan starts faster at the same place, so their number grows with the plan and not with the controller. [Six fixed commands](../results/phase2/unavoidable_starts.py) (straight or full lock, with and without braking) give this count of starts where all six hit a wall within 0.6 s:

| Plan | Development, of 400 | Validation, of 600 |
| --- | --- | --- |
| Phase I | 20 | 16 |
| 10 m/s, 4 or 4.94 m/s² | 26 | 21 |
| 12 m/s, 4.94 m/s² | 30 | 28 |
| 14 m/s, 4.94 m/s² | 33 | 32 |

The accepted rise is 4 failures on development and 6 on validation. As it stands, the P2 rule could therefore reject a plan because of the starts alone. This has to be settled before the first ranked lap. The draws are unchanged so far, and `pilot.bench report` lists the starts that fail for every controller.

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

Add `--traces` to save the full [telemetry](telemetry.md) of every run, and `--reverse` to drive the other way.

```bash
uv run python -m pilot.line --check
```

`check` repeats the exit checks below in about 4 minutes and needs the [policy files](reproducing.md#get-the-policy). A missing policy stops a run; it is never skipped.
