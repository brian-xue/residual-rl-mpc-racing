# Results, by question and protocol

The project used several evaluation protocols over time. **Numbers from different sections below are not comparable**, even when they have the same unit: the speed plan, the lap grid, the tracks and the start states differ. Each section names its protocol, gives the headline table, and links to the full record.

- [Terms](#terms)
- [A. Fastest qualifying lap (Austin, original plan)](#a-fastest-qualifying-lap-austin-original-plan)
- [B. SlipMPC plus RL on the 144-lap grid (original plan)](#b-slipmpc-plus-rl-on-the-144-lap-grid-original-plan)
- [C. Capping the speed plan](#c-capping-the-speed-plan)
- [D. The acceleration residual](#d-the-acceleration-residual)
- [E. A higher top speed in the planner](#e-a-higher-top-speed-in-the-planner)
- [F. The steering residual under an identical plan](#f-the-steering-residual-under-an-identical-plan)
- [G. Unseen tracks](#g-unseen-tracks)
- [H. Perturbed starts](#h-perturbed-starts)
- [I. A faster plan on a line with room (Phase II)](#i-a-faster-plan-on-a-line-with-room-phase-ii)
- [Trade-offs](#trade-offs)
- [How far to trust this](#how-far-to-trust-this)

## Terms

| Term | Meaning |
| --- | --- |
| **Completed** | The car finished the lap: no wall contact, no spin, no timeout. It may still have left the line by a lot, or left the track briefly. |
| **Crash** | Wall contact, or a spin (sideslip above 1 rad). |
| **Safe** | Completed, at least one tire on the legal track at all times, never more than 0.5 m from the line, no solver failure. Says nothing about speed. |
| **Unsafe** | Not safe. Includes crashes and completed laps that broke one of the other limits. |
| **Qualifying** | Safe **and** at most 5% slower than the lap time of the *requested* speed plan. |
| **Fastest qualifying lap** | The lap time at the highest speed level such that this level and every slower one qualify from both start positions. |
| **a_lat** | Requested speed level: planned lateral acceleration in corners [m/s²]. |
| **μ/μ₀** | True friction divided by the friction the controller assumes. No controller is told the true value, except in tests marked *privileged*. Training and the main tests use 0.6 to 1.0; 0.55 appears only in stress tests. |
| **Lap-time gain** | Paired: same track, speed level, friction and start, and only laps that are safe for both controllers. Always written as "faster" or "slower" than a named controller. |
| **RMS e_y** | Root-mean-square distance from the racing line. |

*Qualifying* gets stricter when the plan is capped: the capped car drives slower, but is still judged against the uncapped request. A capped controller can therefore be safe on every lap and still not qualify at a_lat 8. That is why sections D–H report safe laps and paired lap times.

Controller names are explained in the [glossary](README.md#controller-names).

## A. Fastest qualifying lap (Austin, original plan)

*Protocol: Austin; each controller at its own fastest qualifying level; two starts; plan top speed 8 m/s, no cap. One training seed for the RL row.*

| Fastest qualifying lap [s] | μ/μ₀ 1.0 | 0.8 | 0.6 | Speed plan |
| --- | --- | --- | --- | --- |
| Kinematic MPC + K·v²·κ | 64.82 | 77.65 | 86.07 | standard |
| The same, ellipse plan | 60.83 | 64.58 | 74.46 | ellipse |
| SlipMPC (S-E) | 58.71 | 59.88 | 62.94 | ellipse |
| Kinematic MPC + steering residual | 55.60 | 57.16 | 62.83 | standard |

This measures how fast each controller *can be asked to go*, on one track. It is not a comparison at equal speed, and the plans differ, so the RL row does not show that the residual beats SlipMPC. On four tracks S-E was more consistent.

Full tables: [pacejka_stage.md](history/pacejka_stage.md). Status: valid record, superseded as a ranking.

## B. SlipMPC plus RL on the 144-lap grid (original plan)

*Protocol: 4 tracks × a_lat {4, 6, 8} × friction and start cells = 144 laps per controller; ellipse plan, 8 m/s, no cap; three seeds, Austin training, checkpoint chosen on separate Austin cells.*

| | Qualifying of 144 | Crashes |
| --- | --- | --- |
| S-E | 79 | 58 |
| Kinematic MPC + dual residual (3 seeds) | 81 / 114 / 91 | see report |
| **Arm R:** SlipMPC + dual residual (3 seeds) | **128 / 128 / 127** | 14 / 16 / 14 |
| Arm P′: SlipMPC + learned speed scale (3 seeds) | 52 / 32 / 46 | 24 / 29 / 55 |

Every arm R failure is at μ/μ₀ 0.6–0.7. Full tables: [slip_rl_plan.md](slip_rl_plan.md). Status: tested once, with three seeds and a decision rule fixed beforehand.

## C. Capping the speed plan

*Protocol: the same 144 cells and the same frozen controllers as in B. Only the plan changes: a_lat is limited to 4.94 m/s², which is 80% of the grip at μ/μ₀ 0.6.*

| | Crashes, original → capped | Safe, original → capped | Qualifying, original → capped |
| --- | --- | --- | --- |
| Arm R, 3 seeds, 432 laps | 44 → **4** | 383 → 428 | 383 → 296 |
| S-E, 144 laps | 58 → **4** | 79 → 140 | 79 → 94 |

- **This is the largest drop in crashes in the project, and it needed no retraining.** The cap limits the plan, not the car: it makes failures rarer and does not rule them out.
- The four arm R crashes are two distinct laps, because a_lat 6 and 8 become the same plan once capped.
- Privileged comparison (arm R): with the true friction, the cap could follow the grip. It would be just as safe and 2–4% faster at higher grip.

Full tables: [plant_reward_audit.md](plant_reward_audit.md) sections 4–5. Status: confirmed for arm R on new start positions, same four tracks.

## D. The acceleration residual

*Protocol: capped plan, 8 m/s; frozen arm R with its acceleration output at full scale or at zero; 176 laps per seed on the four known tracks; lap time against S-E on the same plan at a_lat 8.*

| | Unsafe | Lap time against S-E (s0 / s1 / s2) | Control steps more than 5% over the corner cap |
| --- | --- | --- | --- |
| S-E | 3 of 176 | – | 0.1% |
| Arm R, full acceleration output | 6 of 528, all s2 | 1.8% faster / **1.8% slower** / 3.0% faster | 6.0 / 0.1 / 11.9% |
| Arm R, acceleration output off | **0 of 528** | 0.3% / 0.2% / 0.3% faster | 0.1 / 0.1 / 0.1% |

The first row includes the steering residual, so the acceleration output's own share is the difference between the two rows. The seeds use it in opposite ways. Where it gains time, it exceeds the plan's top speed or its corner cap. A lookahead limiter restores the cap but keeps only 62% of the gain.

Full tables: [accel_scale_plan.md](accel_scale_plan.md), [accel_limiter_plan.md](accel_limiter_plan.md). Status: confirmed on fresh starts, same four tracks.

## E. A higher top speed in the planner

*Protocol: capped plan. Only the planned top speed changes, 8.0 → 8.4 m/s. Lap times at a_lat 8, against S-E at 8.0 m/s.*

| | Same cells as D (exploratory) | Fresh starts (confirmation) |
| --- | --- | --- |
| S-E at 8.4 m/s | 2.4% faster, unsafe 5 of 176 (3 at 8.0) | unsafe 7 of 112 (8 at 8.0) |
| Steering residual at 8.4 m/s, s0 / s1 / s2 | 2.7 / 2.6 / 2.7% faster, unsafe 0 / 0 / 0 of 176 | **2.7 / 2.6 / 2.7% faster**, unsafe 3 / 4 / 3 of 112 |

- **Most of the lap time comes from the planner.** The figure in the second row includes both the higher top speed and the steering residual, so it must not be quoted as the residual's effect.
- All 10 unsafe laps of the residual in the confirmation, and 4 of S-E's at each top speed, begin at one start position (Austin, 150 m) where the car is placed mid-corner with straight wheels and nearly always hits the wall within 0.3 s. Without that start: residual 0 of 324, S-E 4 of 108 at 8.0 m/s and 3 of 108 at 8.4 m/s.

Full tables: [accel_limiter_plan.md](accel_limiter_plan.md). Status: confirmed on fresh starts, same four tracks.

## F. The steering residual under an identical plan

This is the residual's own contribution. Both controllers get exactly the same speed plan.

| Protocol | Faster than S-E by (s0 / s1 / s2) | Unsafe, residual | Unsafe, S-E |
| --- | --- | --- | --- |
| Capped plan, 8.0 m/s, four known tracks (from D) | 0.29 / 0.22 / 0.28% | 0 of 528 | 3 of 176 |
| Capped plan, 8.4 m/s, ten unseen tracks (from G) | 0.28 / 0.20 / 0.29% | 0 of 435 | 5 of 145 |

So on these laps its value is in avoiding the last few failures at low friction, not in speed; section H adds the recovery from disturbances. Both effects are small, and they repeat on both sets of tracks.

## G. Unseen tracks

*Protocol: capped plan, 8.4 m/s, identical for all; ten test tracks driven once after all choices were frozen; three starts on straights, in a steady state; a_lat 8 at μ/μ₀ {0.6, 0.65, 0.8, 1.0} and a_lat 4 at 0.6; 145 laps per controller. "Stress" is μ/μ₀ 0.55, below the training range.*

| | SlipMPC (S-E) | Residual s0 | s1 | s2 |
| --- | --- | --- | --- | --- |
| Unsafe laps of 145 | 5 | **0** | **0** | **0** |
| Unsafe stress laps of 29 | 29 | 17 | 2 | 5 |
| Faster than S-E by (paired) | – | 0.28% | 0.20% | 0.29% |
| RMS e_y | **2.0 cm** | 4.4 cm | 6.3 cm | 2.4 cm |
| RMS steering change per 50 ms step | **0.0095 rad** | 0.0120 | 0.0111 | 0.0115 |

- **Retuned SlipMPC.** 64 weight and slip-limit settings were compared on the four known and six validation tracks, and the rule kept the published setting. The best alternative had 6 unsafe laps on the test tracks.
- **S-E's five unsafe laps** are all at μ/μ₀ 0.6 and come from three places on two tracks (Sochi, YasMarina). On the six validation tracks neither controller had any.
- **The time gain is 0.11–0.16 s on a 56 s lap**, below the 0.5% that had been set beforehand as meaningful. The verdict "helps" rests on safety.

Full record, including the faults during the run: [generalization_plan.md](generalization_plan.md). Status: confirmed on held-out tracks, in this simulator. The test tracks are now used up.

## H. Perturbed starts

*Protocol: the ten test tracks, 1,197 random starts per controller (about 400 per level), 3 s each; the start is shifted sideways, turned, and given a speed error. This is not a lap test: these percentages are failures per start.*

| Largest offset (sideways / heading / speed) | SlipMPC (S-E) | Residual s0 / s1 / s2 |
| --- | --- | --- |
| P1: 0.1 m / 0.05 rad / 0.25 m/s | 1.5% | 0.3 / 0.3 / 0.0% |
| P2: 0.2 m / 0.10 rad / 0.5 m/s | 6.8% | 3.5 / 3.8 / 3.5% |
| P3: 0.3 m / 0.15 rad / 1.0 m/s | 11.3% | 6.8 / 6.5 / 6.3% |

P1 matches the training range for the sideways and heading offsets. Full record: [generalization_plan.md](generalization_plan.md).

## I. A faster plan on a line with room (Phase II)

*Protocol: Phase II's own ([benchmark](phase2_benchmark.md), [final protocol](phase2_step5.md#protocol)). Same car, MPC and frozen policy as in G. The candidate has a top speed of 12 m/s and a line with at least 35 cm of room at every wall. Each of the three seeds is compared with itself on the current controller's setting (8.4 m/s, Phase I line). Lap times are flying laps: five timed laps after a warm-up lap. Disturbed starts have offsets like P2 in H, 100 per track and direction and 3 s each. Yaw pushes turn the car while it drives.*

| Residual, three seeds together, current controller → candidate | Ten tracks used for the choice | Final test: two new maps, both directions | Final test: the ten tracks of G in reverse |
| --- | --- | --- | --- |
| 12 m/s: faster by | 9.7 to 10.7% | 11.7 to 11.8% | 9.1 to 9.2% |
| 12 m/s: unsafe laps | 0 → 0 of 360 | 0 → 0 of 144 | 0 → 6 of 360 |
| 12 m/s: failed starts, raw | 112 → 50 of 3,000 | 14 → 22 of 1,200 | 80 → 52 of 3,000 |
| 12 m/s: failed starts, screened | 36 → 31 of 3,000 | 7 → 22 of 1,200 | 43 → 47 of 3,000 |
| 12 m/s: failed yaw pushes | 21 → 54% | 11 → 56% | 18 → 53% |
| 12 m/s: seeds that meet all five safety and speed rules | 3 of 3 | 1 of 3 | 2 of 3 |
| 10 m/s: faster by | 6.0 to 6.6% | 7.0% | 5.6% |
| 10 m/s: seeds that meet all five rules | 3 of 3 | 3 of 3 | 3 of 3 |

- **The candidate did not pass its final test, and the current controller stays.** Every seed had to meet every rule in both groups.
- 10 m/s was driven in the final test for information only. The protocol ruled out choosing it afterwards.
- *Screened* replaces starts that fail a [screen of six constant commands](phase2_benchmark.md) by others. It asks how well the controller recovers. *Raw* keeps every start and asks how well the whole car copes, its speed included.

Full record: [phase2_step5.md](phase2_step5.md). Phase II as a whole: [phase2_summary.md](phase2_summary.md). Status: the gain in lap time is confirmed on tracks not used for the choice, the safety is not.

## Trade-offs

| More of this | Costs this | Evidence |
| --- | --- | --- |
| Safety from the corner cap | lap time at high grip: 2–4% slower than a plan that knows the friction | C |
| Lap time from a higher top speed | no measured safety cost with the residual; for SlipMPC alone the counts are too close to tell (5 against 3 unsafe of 176) | E |
| Safety from the steering residual | tracking accuracy (RMS 2.4–6.3 cm against 2.0 cm) and smoothness (steering changes 17–26% larger) | G |
| Lap time from the acceleration residual | the planner's limits: two seeds exceed the corner cap and the top speed, and the seeds disagree | D |
| Lap time from 12 m/s on a line with room | safety on tracks where the old line already had room; and more than half of the pushes that turn the car end in a failure | I |

## How far to trust this

- **Laps are not independent samples.** The simulator is deterministic, and laps from different starts drive the same corners. "5 of 145" means three places where SlipMPC fails, not five independent events. The same applies to the residual's zeros.
- **Three seeds** show that a result repeats. They do not give a tight distribution.
- **22 tracks, one car.** All have been used by now. Same map family, track width and wall rule, same vehicle and tire law as in training, no sensor noise.
- **Zero failures is a count, not a guarantee.** At μ/μ₀ 0.55, below the training range, every controller fails somewhere.
