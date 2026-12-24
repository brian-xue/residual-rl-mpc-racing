# Phase II, step 1: how fast can the frozen controllers safely go?

Sixteen speed plans, each driven by SlipMPC and by the three frozen residual policies. Rules, starts and disturbances were frozen before any plan was ranked ([benchmark page](phase2_benchmark.md)). Nothing was retrained or retuned, and the final test tracks were not used.

## Result

**Phase I stays the baseline.** On the development tracks, no plan above 8.4 m/s met the rules for either controller. The grid did not establish a faster safe plan.

**10 m/s with the residual is a close call.** It failed on the development tracks and met every limit on the validation tracks. It is not selected, because that was ruled out in writing before the validation runs ([details](#validation-the-10-ms-plan)).

1. **What does each limit contribute?** Top speed gives nearly all the time: 6.4% at 10 m/s, 11.8% at 14 m/s. Harder acceleration or braking (4.94 instead of 4 m/s²) gives 0.4–1.1% each and costs several times more robustness per percent.
2. **Does the residual widen SlipMPC's safe range?** Yes, on both track sets. At 10 m/s the residual is about as robust as SlipMPC is at 8.4 m/s, or more so, and about 7% faster. SlipMPC at 10 m/s crashes on normal laps that it finished at 8.4 m/s.
3. **What is the fastest eligible plan?** Phase I's, for both controllers. The residual stays safe with harder braking and acceleration at 8.4 m/s too, but that gains only 0.9%, and less than 1% does not count.
4. **Does speed cost robustness?** Yes. Recovery from a disturbance gets worse mainly at friction 0.6 and 0.65. Starts right next to a wall get worse at every friction level.
5. **Where is the remaining time?** On the straights, because of the top speed, and in the corners, because of the one corner limit used for every friction level. Not in tracking: the car keeps to its plan within 35 ms in every sector.

**Suggested next step: 2A, a speed plan that depends on friction** ([why](#suggested-next-step)).

## What was driven

| | Development | Validation |
| --- | --- | --- |
| Tracks | Austin, Catalunya, Silverstone, Spielberg | BrandsHatch, Monza, Oschersleben, Sakhir, Spa, Zandvoort |
| Plans | all 16 | Phase I and `v10_a4_b4`, for description only |
| Normal laps per plan and controller | 48 | 72 |
| Disturbed starts per plan and controller | 400 P2-raw, 400 P2-screened | 600 P2-raw, 600 P2-screened |

- `v10_a4_b4.94` means 10 m/s top speed, 4 m/s² acceleration, 4.94 m/s² braking. `v8.4_a4_b4` is Phase I.
- **Unsafe** or **failed**: a crash, a spin, off the track, a solver failure, or more than 0.5 m from the line. No solver failure occurred.
- s0, s1, s2 are the three policy seeds. Each is compared with itself on the Phase I plan. They drive the same starts, so they are not independent samples.
- P2-raw keeps every disturbed start. In P2-screened, starts that failed the [fixed-action screen](phase2_benchmark.md#two-sets-of-disturbed-starts) are replaced.

## 1. What each limit contributes

Development tracks. Failures are percentage points of disturbed starts, SlipMPC / mean of the residual seeds.

| Change | Lap time saved | More P2-screened failures | More P2-raw failures | More unsafe laps, SlipMPC (of 48) / residual (of 144) |
| --- | --- | --- | --- | --- |
| Top speed 8.4 → 10 m/s | 6.4% | 3.5 / 1.2 | 5.0 / 3.0 | 0 / 0 |
| Top speed 8.4 → 12 m/s | 10.2% | 5.8 / 2.2 | 8.5 / 5.3 | 0 / 0 |
| Top speed 8.4 → 14 m/s | 11.8% | 8.3 / 2.5 | 10.8 / 5.9 | 0 / 0 |
| Acceleration 4 → 4.94 m/s², at 8.4 / 10 / 12 / 14 m/s | 0.4 / 0.7 / 0.9 / 1.1% | SlipMPC 2.3 / 2.8 / 4.0 / 5.5, residual 0.5 / 0.7 / 1.5 / 1.7 | about the same | SlipMPC 3 / 4 / 6 / 6, residual 0 / 2 / 0 / 0 |
| Braking 4 → 4.94 m/s², at 8.4 / 10 / 12 / 14 m/s | 0.5 / 0.7 / 0.9 / 1.1% | SlipMPC 0.3 / 1.0 / 3.3 / 4.0, residual 0.2 / 0.7 / 1.4 / 1.8 | about the same | SlipMPC 3 / 4 / 8 / 9, residual 0 / 8 / 6 / 5 |

- The gains simply add up, and the residual drives what the plan promises to within 0.1 points.
- All 42 unsafe residual laps of the grid are at friction 0.6 on plans with harder braking or acceleration: 36 with seed 0, 6 with seed 1.
- No limit interferes with another part: each planner limit changes only its own part of the plan, SlipMPC's constraints stay the same, and the profiled laps never reach the motor limit, not even at 14 m/s.

![One corner approach with two braking limits: the harder one ends in the wall](assets/phase2/step1_braking.png)

*One example, not a statistic. With the harder limit the car arrives 0.1–0.2 m/s faster, its rear tires stay at the limit through the corner, it slides wide and hits the wall on the way back.*

## 2. The same plan with both controllers

![Failed disturbed starts against lap time saved, all plans and controllers, development tracks](assets/phase2/step1_dev_frontier.png)

Failed disturbed starts, SlipMPC against s0 / s1 / s2:

| Plan | Development, P2-screened (of 400) | Development, P2-raw (of 400) | Validation, P2-screened (of 600) | Validation, P2-raw (of 600) |
| --- | --- | --- | --- | --- |
| Phase I | 9 against 2 / 4 / 5 | 24 against 16 / 19 / 16 | 21 against 9 / 7 / 9 | 32 against 21 / 19 / 21 |
| 10 m/s | 23 against 6 / 10 / 9 | 44 against 25 / 32 / 30 | 30 against 11 / 8 / 12 | 43 against 26 / 25 / 27 |
| 14 m/s | 42 against 13 / 15 / 13 | 67 against 40 / 42 / 40 | | |

- **At equal plans the residual fails less, and the gap grows with speed.** It also saves nearly everything SlipMPC saves: at 10 m/s on the development tracks, 15–17 screened starts are safe only with the residual and 0–2 only with SlipMPC. On validation it is 19–25 against 1–4.
- **At similar robustness the residual is faster.** Over all ten tracks, the residual at 10 m/s fails 17 / 18 / 21 of 1000 screened starts and 51 / 57 / 57 raw ones. SlipMPC on the *Phase I* plan fails 30 and 56. No rule uses this comparison.
- **On normal laps** SlipMPC has 3 unsafe laps of 48 on development at 8.4, 10, 12 and 14 m/s. On validation it goes from 0 to 6 of 72 at 10 m/s (Monza S4 and Zandvoort C4, friction 0.6). With Phase I's acceleration and braking, the residual has none in these laps at any top speed (one in the [extra laps](#4-what-speed-costs)).
- **One exception:** with 10 m/s and both harder limits, seed 0 is no better than SlipMPC on normal laps (9 unsafe each).

## 3. The fastest eligible plan

Development tracks. "Faster by" is for single laps, SlipMPC / worst residual seed. The last columns give the first rule that fails.

| Plan | Faster by | Unsafe laps of 48 | P2-screened of 400 | P2-raw of 400 | SlipMPC | Residual |
| --- | --- | --- | --- | --- | --- | --- |
| `v8.4_a4_b4` | – | 3 · 0/0/0 | 9 · 2/4/5 | 24 · 16/19/16 | reference | reference |
| `v8.4_a4_b4.94` | 0.5 / 0.4% | 6 · 0/0/0 | 10 · 3/5/5 | 25 · 17/20/16 | laps | gain below 1% |
| `v8.4_a4.94_b4` | 0.4 / 0.4% | 6 · 0/0/0 | 18 · 4/7/6 | 30 · 18/22/17 | laps | gain below 1% |
| `v8.4_a4.94_b4.94` | 0.9 / 0.9% | 7 · 0/0/0 | 19 · 6/7/6 | 31 · 20/22/17 | laps | gain below 1% |
| `v10_a4_b4` | 6.5 / 6.4% | 3 · 0/0/0 | 23 · 6/10/9 | 44 · 25/32/30 | P2-screened | P2-screened |
| `v10_a4_b4.94` | 7.1 / 7.0% | 7 · 8/0/0 | 27 · 8/14/11 | 48 · 28/36/32 | laps | laps |
| `v10_a4.94_b4` | 7.1 / 7.0% | 7 · 2/0/0 | 34 · 9/13/11 | 55 · 28/35/32 | laps | laps |
| `v10_a4.94_b4.94` | 7.7 / 7.7% | 9 · 9/0/0 | 36 · 10/18/13 | 57 · 30/40/34 | laps | laps |
| `v12_a4_b4` | 10.3 / 10.2% | 3 · 0/0/0 | 32 · 11/14/12 | 58 · 36/40/38 | P2-screened | P2-screened |
| `v12_a4_b4.94` | 11.0 / 11.1% | 11 · 6/0/0 | 45 · 16/24/14 | 71 · 41/50/41 | laps | laps |
| `v12_a4.94_b4` | 11.2 / 11.0% | 9 · 0/0/0 | 48 · 16/22/17 | 73 · 42/48/43 | laps | P2-screened |
| `v12_a4.94_b4.94` | 11.9 / 12.0% | 9 · 6/0/0 | 58 · 19/31/19 | 83 · 45/57/46 | laps | laps |
| `v14_a4_b4` | 11.9 / 11.7% | 3 · 0/0/0 | 42 · 13/15/13 | 67 · 40/42/40 | P2-screened | P2-screened |
| `v14_a4_b4.94` | 12.9 / 12.8% | 12 · 2/3/0 | 58 · 18/29/15 | 83 · 45/56/43 | laps | laps |
| `v14_a4.94_b4` | 13.1 / 12.8% | 9 · 0/0/0 | 64 · 19/23/19 | 87 · 46/50/46 | laps | P2-screened |
| `v14_a4.94_b4.94` | 13.9 / 13.9% | 9 · 3/3/0 | 76 · 22/37/22 | 99 · 49/64/49 | laps | laps |

Counts are SlipMPC · s0/s1/s2. The limit for P2 is 4 more failures than on the Phase I plan.

- **Phase I is the fastest eligible plan of both controllers.** Comparing their fastest eligible plans is therefore the Phase I comparison: the residual is 0.2–0.3% faster and fails less (table in section 2).
- **There is no trade-off candidate.** No plan passes the laps and P2-screened and fails only P2-raw.
- SlipMPC does not reach the residual's Phase I failure counts on any plan, not even on Phase I's.
- The [shortlist for validation](../results/phase2/step1_shortlist.txt) was frozen empty.

## Validation: the 10 m/s plan

The Phase II plan asks for a 10 m/s comparison in every case. `v10_a4_b4` was driven for it and [declared not selectable beforehand](phase2_benchmark.md#runs-added-after-the-development-ranking), because it had failed on the development tracks.

| Residual at 10 m/s, change against Phase I | Development | Validation | All ten tracks |
| --- | --- | --- | --- |
| Unsafe normal laps | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 of 120 |
| P2-screened, more failures | +4 / **+6** / +4 (limit 4) | +2 / +1 / +3 (limit 6) | +0.6 / +0.7 / +0.7 points |
| P2-raw, more failures | **+9 / +13 / +14** (limit 4) | +5 / +6 / +6 (limit 6) | +1.4 / +1.9 / +2.0 points |
| Failed five-lap runs | 0 / 0 / 0 | 0 / 0 / 0 | |
| Flying laps faster by | 6.4% | 7.0% | |

- **The two track sets disagree.** On development one seed misses the P2-screened limit by 2 starts, and all seeds clearly miss P2-raw. On validation everything passes, with P2-raw exactly at the limit for two seeds.
- When this report was first written, the selection code still printed "selected: v10_a4_b4" for the validation runs, because it did not know the shortlist. That is [fixed](#closing-step-1). The verdict was never based on that line.
- The last column adds both sets together. No rule foresees that, so it is only a description: P2-screened within 1 point (95% intervals ± 0.5–0.6), P2-raw above it for every seed (± 0.8–0.9). That is the profile of a speed–robustness trade-off, not of a replacement for Phase I.
- **SlipMPC at 10 m/s misses both P2 limits on both track sets**, and on validation also the one for normal laps.

## 4. What speed costs

**Runs that change at 10 m/s**, against the same controller on the Phase I plan, as new failures / newly safe:

| | SlipMPC | s0 | s1 | s2 |
| --- | --- | --- | --- | --- |
| Development, P2-screened (of 400) | 16 / 2 | 4 / 0 | 7 / 1 | 4 / 0 |
| Development, P2-raw (of 400) | 22 / 2 | 9 / 0 | 14 / 1 | 14 / 0 |
| Validation, P2-screened (of 600) | 11 / 2 | 3 / 1 | 1 / 0 | 3 / 0 |
| Validation, P2-raw (of 600) | 13 / 2 | 6 / 1 | 6 / 0 | 6 / 0 |
| Validation, normal laps (of 72) | 6 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Every such run is listed, for every plan, in [dev_new_failures.csv](../results/phase2/step1_tables/dev_new_failures.csv) and [val_new_failures.csv](../results/phase2/step1_tables/val_new_failures.csv).

**By friction: recovery gets worse at low friction.** Net extra failures at 10 m/s over all ten tracks, for 1000 starts per controller. Every friction level has its own starts, so compare the plans, not the levels.

| Friction | 0.6 | 0.65 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- |
| P2-screened, SlipMPC | +20 | +3 | 0 | 0 |
| P2-screened, residual, three seeds together | +15 | +4 | −1 | +2 |
| P2-raw, SlipMPC | +17 | +7 | +2 | +5 |
| P2-raw, residual, three seeds together | +15 | +15 | +5 | +18 |

On both track sets the screened failures rise at 0.6 and 0.65. P2-raw rises everywhere. There, 41 of the residual's 53 extra failures are starts that failed the fixed-action screen: next to a wall, pointing at it, at full speed.

![Failure places on the development tracks at 8.4, 10 and 14 m/s](assets/phase2/step1_dev_failures.png)

*There is also a [map of the validation tracks](assets/phase2/step1_val_failures.png) at 8.4 and 10 m/s.*

**By track.** Failed starts, Phase I → 10 m/s, residual with three seeds together:

| Track | SlipMPC, P2-screened (of 100) | Residual, P2-screened (of 300) | SlipMPC, P2-raw (of 100) | Residual, P2-raw (of 300) |
| --- | --- | --- | --- | --- |
| Austin | 6 → 7 | 6 → 7 | 10 → 16 | 21 → 33 |
| Catalunya | 1 → 4 | 0 → 5 | 1 → 5 | 0 → 8 |
| Silverstone | 2 → 7 | 3 → 7 | 8 → 14 | 18 → 28 |
| Spielberg | 0 → 5 | 2 → 6 | 5 → 9 | 12 → 18 |
| BrandsHatch | 1 → 1 | 0 → 1 | 1 → 1 | 0 → 1 |
| Monza | 3 → 5 | 2 → 4 | 5 → 10 | 8 → 16 |
| Oschersleben | 11 → 12 | 12 → 13 | 12 → 12 | 18 → 19 |
| Sakhir | 3 → 5 | 5 → 5 | 7 → 9 | 17 → 19 |
| Spa | 2 → 3 | 1 → 2 | 3 → 5 | 4 → 8 |
| Zandvoort | 1 → 4 | 5 → 6 | 4 → 6 | 14 → 15 |

The first four are the development tracks. On validation, Oschersleben has the most screened failures, but on both plans. Failures come from few starts: on the development tracks the residual's 25 screened failures at 10 m/s come from 12 starts, and 6 of these fail with all three seeds.

**On normal laps the residual is far safer than SlipMPC**, as long as acceleration and braking stay at 4 m/s². Three starts per track show little, so this table adds up all undisturbed laps at friction 0.6: the standard starts, the laps driven beside the recovery runs, and 16 extra starts per development track, which were [added after one such lap had failed](phase2_benchmark.md#runs-added-after-the-development-ranking).

| Unsafe normal laps at friction 0.6 | SlipMPC | Residual, three seeds together |
| --- | --- | --- |
| Development, Phase I plan | 14 of 97 | 0 of 291 |
| Development, 10 m/s | 13 of 97 | 1 of 291 |
| Development, 14 m/s | 18 of 76 | 0 of 228 |
| Validation, Phase I plan | 1 of 48 | 0 of 144 |
| Validation, 10 m/s | 15 of 48 | 0 of 144 |

SlipMPC fails at a few places: Austin on development, Monza and Zandvoort on validation. The residual's one failure (seed 0, a wall at Silverstone S6) happens from one start position and not from 3 m before or after it.

At the stress level 0.55, which no rule judges, 10 m/s costs more. Unsafe laps on the Phase I plan → at 10 m/s: development, of 12: SlipMPC 12 → 12, residual 6 / 3 / 6 → 6 / 3 / 9. Validation, of 18: SlipMPC 15 → 18, residual 17 / 6 / 6 → 17 / 12 / 9.

**Walls: a pattern that did not repeat.** On the development tracks, the residual's failures were almost all where the line itself runs close to a wall. The definition below was fixed before any validation result existed (commit `a3badd3`), and validation does not show the pattern: there the extra failures are elsewhere. So wall distance is not established as the cause.

| Residual, failed P2-screened starts, Phase I → 10 m/s | Development | Validation |
| --- | --- | --- |
| Line stays at least 0.3 m from the walls for the next 10 m | 0 → 1 of 528 | 7 → 13 of 759 |
| Line comes closer than that | 11 → 24 of 672 | 18 → 18 of 1041 |

**Recovery itself does not get slower.** In whole laps after a disturbed start (200 per set, plan and controller), a car that stays safe is back to normal after 0.35–0.45 s (median) at both speeds and loses under 10 ms on average, 49 ms at most. No safe run failed to recover.

| Whole laps, P2-screened, all ten tracks | SlipMPC | s0 | s1 | s2 |
| --- | --- | --- | --- | --- |
| Failed, Phase I → 10 m/s | 7 → 8 | 3 → 3 | 2 → 4 | 4 → 4 |
| No reference, because the undisturbed lap failed | 3 → 13 | 0 → 1 | 0 → 0 | 0 → 0 |

**Consistency.** The lap-to-lap spread stays within 2 ms of Phase I's on every plan driven. The simulator has no noise, so this only shows that nothing broke.

**Starts that failed the screen.** 33 development and 32 validation draws were replaced. All 65 point toward a wall (about half of the others do), 88% begin where the Phase I plan is already at full speed, and their median distance to the wall is 0.15 m (1.36 m for the others). Controllers do save many of them:

| Saved, of 65 replaced draws | SlipMPC | s0 | s1 | s2 |
| --- | --- | --- | --- | --- |
| Phase I plan | 37 | 39 | 38 | 40 |
| 10 m/s | 23 | 27 | 23 | 26 |
| Phase I plan, only the 36 that fail the screen on that plan | 8 | 10 | 9 | 11 |

## 5. Where the remaining time is

![Time that a higher top speed and a higher corner limit would save, per sector, development tracks](assets/phase2/step1_dev_sectors.png)

| Share of the Phase I lap time | Development | Validation |
| --- | --- | --- |
| Lost in tracking the plan | none (0.1% faster than planned) | none (0.1% faster) |
| Saved by 10 m/s, driven | 6.4% | 7.0% |
| Saved by 14 m/s, driven | 11.8% | |
| Saved by 14 m/s with both harder limits, driven | 14.0% | |
| Saved by a corner limit for friction 0.8, planner only | 5.5% | 5.0% |
| Saved by a corner limit for friction 1.0, planner only | 8.6% | 7.7% |

- **Straights.** The Phase I plan is at its top speed for about half of the lap time. The largest single sectors are Austin S7 (3.1 s at 14 m/s with both harder limits), Catalunya S1 (3.0 s), and Silverstone S8 and Spielberg S2 (2.4 s each).
- **Corners.** The corner limit is 80% of the grip at friction 0.6, whatever the real friction is. At 0.8 and 1.0 it leaves time in every corner; averaged over the four friction levels that is 3.9% (development). These numbers come from the planner alone. Nothing has been driven, and the car would have to know the friction.
- **Nothing is at its limit on the normal laps that were profiled.** Motor, acceleration steps and SlipMPC's slack stay clear of their limits. The steering rate is briefly at its limit in one short corner (Monza C2), also on the Phase I plan.

![Planned and driven speed on two straights at Spielberg for three plans](assets/phase2/step1_straight.png)

*Faster plans change the straights only. Corner speeds stay the same.*

On straights the car starts to slow down 0.3–0.9 m before the plan does, and sector exit speeds are within 0.1 m/s of the plan (both on average). All sector values (speeds, braking and acceleration points, wall clearance, tire use, limits reached, running time difference) are in [dev_sectors.csv](../results/phase2/step1_tables/dev_sectors.csv) and [val_sectors.csv](../results/phase2/step1_tables/val_sectors.csv).

## 6. Policy inputs outside the training range

Share of control steps on normal laps where at least one policy input is outside the range seen in training:

| Plan | Development | Validation |
| --- | --- | --- |
| Phase I | 32% | 39% |
| 10 m/s | 47% | 55% |
| 14 m/s | 44% | |
| 14 m/s, both limits 4.94 m/s² | 67% | |

The inputs concerned are speed (above the 8 m/s of training), planned acceleration (above 4 m/s²), and the wall distance on the left (on tracks other than Austin, on every plan). The residual still helps there: at 14 m/s it fails 13–15 screened starts where SlipMPC fails 42. Whether these inputs cost performance is not tested.

## Limits of this evidence

- The counts are small. On development, a P2 limit is 4 starts of 400, and 10 m/s misses P2-screened by 2 starts of one seed. Passing or failing such a limit is a selection rule, not proof that two plans are equally safe.
- The friction-switched plan below, the wall analysis, the comparison at similar robustness and the sums over all tracks were added after looking at results.
- Causes are hypotheses unless one thing was changed alone. That holds for the planner limits, not for walls, friction or policy inputs.
- The simulator has no sensor noise, no aerodynamic drag and constant friction within a run. Drag would matter most at 14 m/s.

## Suggested next step

**Keep Phase I**: 8.4 m/s, 4 m/s² for acceleration and braking, steering residual seed 2, acceleration residual off.

**Start with 2A, a speed plan that depends on friction.** The time and the failures point the same way. The extra P2-screened failures are at 0.6 and 0.65, and the unused corner grip is at 0.8 and 1.0. Because friction is constant within a run, the existing runs already show what a plan switched by the *true* friction would do: Phase I at 0.6 and 0.65, a faster fixed plan at 0.8 and 1.0.

| Residual, switched by true friction | Faster at 0.8 and 1.0 | P2-screened, more failures | P2-raw, more failures |
| --- | --- | --- | --- |
| Development, 10 m/s | 6.4% | 0 / 0 / +2 (limit 4) | **+5 / +5 / +8** (limit 4) |
| Development, 14 m/s | 11.8% | 0 / +1 / +2 | **+9 / +9 / +13** |
| Validation, 10 m/s | 7.0% | −1 / 0 / 0 (limit 6) | +1 / +3 / +1 (limit 6) |

- **What decides 2A** is whether the car can tell high from low friction early and reliably enough at the cautious plan's speeds. In Phase I, a probe could read it from the motion only during hard cornering, and no estimator ever drove the car. The plan's offline test answers this without driving.
- **2A alone may not be enough for P2-raw.** Starts next to a wall fail at high friction too. A line that keeps more distance to the walls (2B) could help, but the wall pattern above did not repeat, so that needs its own controlled test.
- **10 m/s stays open.** Settling it would take a new test with more starts, declared before it is run.

## Closing step 1

Added after the review of this report. The verdict above has not changed.

**Final checks**

| Check | Result |
| --- | --- |
| Phase I baseline, `pilot.baseline check --full` | 352 reference laps and 288 laps of the original study, no different outcome, largest difference 0 |
| Benchmark exit checks, `pilot.bench check` | all pass |
| Rust and Python kernels | identical |
| Frozen files | unchanged while the runs were made: every `run.json` has an empty `changed_since_freeze` |
| Tables from the saved runs | the same files again, byte for byte |
| This report against its tables, [check_step1_report.py](../results/phase2/check_step1_report.py) | every row of its result tables found |

**Selection now obeys the shortlist.** `select --stage val` needs the frozen shortlist file and can only select plans on it. Any other plan that was driven must be named with `--descriptive`. It is then shown with its verdict, marked as descriptive, and can never be selected; a plan that is neither stops the command. For step 1 the result is now "selected: none (the shortlist is empty)", for both controllers. This changed `pilot/score.py` and `pilot/bench.py` after the runs. The scores of the saved runs are the same as before.

**"Fastest eligible plan" has two meanings**, and the answers differ:

| Question | SlipMPC | Residual |
| --- | --- | --- |
| 1. Which plan is the fastest that keeps the controller's *own* Phase I robustness? | Phase I's | Phase I's |
| 2. Which plan is the fastest that keeps the *residual's* Phase I robustness, the same limit for both? | **none, not even Phase I's** | Phase I's |

The second question compares the controllers at one level of safety. SlipMPC on the Phase I plan, against the limits set by residual seeds s0 / s1 / s2:

| SlipMPC, Phase I plan | Development | Validation |
| --- | --- | --- |
| Unsafe normal laps | **3** (limit 0) | 0 (limit 0) |
| Failed P2-screened starts | **9** (limits 6 / 8 / 9) | **21** (limits 15 / 13 / 15) |
| Failed P2-raw starts | **24** (limits 20 / 23 / 20) | **32** (limits 27 / 25 / 27) |
| Failed five-lap runs | **1** (limit 0) | **1** (limit 0) |

So the residual's advantage does not start at higher speeds. It is there on the Phase I plan, and SlipMPC would have to drive slower than Phase I to match it. No such plan was tested.

**Presets.** The three plans that later steps use are saved as configurations. They differ in the top speed only and work with every command that takes `--config`.

| Preset | File | Plan | Status |
| --- | --- | --- | --- |
| Phase I | [phase1.yaml](../configs/phase1.yaml) | 8.4 m/s, 4 / 4 m/s² | **the official robustness baseline** |
| Performance | [phase2_performance.yaml](../configs/phase2_performance.yaml) | 10 m/s, 4 / 4 m/s² | experimental |
| Aggressive | [phase2_aggressive.yaml](../configs/phase2_aggressive.yaml) | 14 m/s, 4 / 4 m/s² | experimental |

```bash
uv run python -m pilot.demo --config configs/phase2_performance.yaml --controller slip-rl --mu-scale 0.6
```

## Files

| | |
| --- | --- |
| Frozen rules, starts and disturbances | [manifest.json](../benchmarks/phase2_v2/manifest.json), [phase2.yaml](../configs/phase2.yaml) |
| Runs | `step1_dev*` and `step1_val*` in [results/phase2/](../results/phase2/); every `run.json` lists frozen files that changed since the freeze (none did) |
| Every table, including paired changes, failures by track and place, excluded draws, sectors | [results/phase2/step1_tables/](../results/phase2/step1_tables/) |
| Shortlist | [step1_shortlist.txt](../results/phase2/step1_shortlist.txt) |

Tables and figures again, without driving (about a minute), and the two trace figures, which re-drive five laps:

```bash
PYTHONPATH=. uv run python results/phase2/step1_analysis.py
```

```bash
PYTHONPATH=. uv run python results/phase2/step1_traces.py
```
