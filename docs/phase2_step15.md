# Phase II, step 1.5: disturbances while driving

P2 starts a car in a disturbed state. Here the car drives normally first and is then pushed. The question is whether the loss of robustness at higher speed, seen in [step 1](phase2_step1.md), also appears that way.

This is an additional diagnostic. P2-raw and P2-screened are unchanged, and **the step 1 selection does not depend on this page**.

## Result

**A faster plan also makes a driving car less robust.** The same push ends more often in a crash on a faster plan, with SlipMPC and with all three residual seeds. For moderate and strong pushes:

| | 8.4 m/s, failed | 10 m/s | 14 m/s |
| --- | --- | --- | --- |
| SlipMPC | 31% | +8.4 points | +14.9 points |
| Residual, s0 / s1 / s2 | 20 / 21 / 23% | +6.8 / +5.5 / +5.8 points | +12.6 / +12.4 / +11.5 points |

1. **Does higher speed reduce the ability to recover?** Yes, where the car really is faster: on the straight and before the corner. Inside corners, where all three plans drive at the same speed, little changes. Cars that do recover need about as long as before, 0.6–0.75 s in the median.
2. **Does the residual's advantage still grow with speed?** Only a little: from 10 points at 8.4 m/s to 13 at 14 m/s. It avoids 28–33% of SlipMPC's failures at every speed. For side pushes and light yaw pushes the advantage more than doubles. For harder yaw pushes it shrinks.
3. **Do P2-raw and P2-screened represent a driving car?** Largely. At least 98% of the draws end the same way in motion. For the residual the change with speed is the same too. For SlipMPC, P2-screened overstates the step to 10 m/s (3.5 points from a reset, 2.0 in motion). P2 says nothing about different kinds of push.
4. **Which parts of a track are most sensitive?** The braking point has the highest failure rate. The straight and the last 10 m before a corner get worse fastest with speed. Slippery roads are hit hardest.
5. **Is 10 m/s still a meaningful trade-off?** Yes. It saves 6.4% lap time and costs 5.5 to 6.8 more failures per 100 such pushes. With the residual it still takes them better than SlipMPC does on the Phase I plan (27% against 31% failed).

The step 1 verdict does not change: Phase I stays the baseline, and 10 m/s stays an experimental candidate.

## What a P2 start does not have

Read from the code, then checked on the runs below.

| | P2 start | Car that is already driving |
| --- | --- | --- |
| SlipMPC | new; its first solution starts from the steady states of the plan | continues from its last solution |
| Previous commands known to SlipMPC | those of the steady state | its own last commands |
| Steering | at the steady angle, at rest, delay queue empty | moving, up to 30 ms of commands on their way |
| Policy | last steering residual = 0 | its real last output |
| Sideslip and yaw rate | steady values for the line at that speed | whatever the car has |
| Position, course and speed | all three moved at once | a push changes the lateral motion; the rest follows |
| Speed plan and progress | depend on the position only, no memory | the same |

One property of P2 matters for comparing speeds. Its heading offset is an *angle*, up to 0.10 rad. At 8.4 m/s that is up to 0.84 m/s toward the side, at 14 m/s 1.4 m/s. So the same draw is a stronger physical disturbance on a faster plan. A push with a fixed force is not.

## Protocol

Written before the comparison was driven. Settings: [configs/phase2_step15.yaml](../configs/phase2_step15.yaml), code: [`pilot.disturb`](../pilot/disturb.py).

**The hook.** `LapSim.advance_interval` takes an optional external push: a side force at the center of gravity and a moment around it. It enters the plant like the tires' side forces (β′ += F / mV, r′ += M / I). The controller is not told. Without a push, every lap is bit for bit what it was before.

**Two kinds of push**, each 0.1 s long and in both directions:

- *side:* a force at the center of gravity, like being hit from the side;
- *yaw:* a moment around it, like a tap on a rear corner.

**Places.** Every corner of the four development tracks with at least 20 m of straight before it (20 corners). On shorter straights the three plans hardly differ.

| Place | Where | Planned speed on the three plans |
| --- | --- | --- |
| straight | middle of the straight | different: up to 8.4 / 10 / 14 m/s |
| approach | 10 m before the corner | different: about 8.4 / 10 / 11 m/s |
| entry, apex, exit | ends and tightest point of the corner | the same |
| braking | where *this* plan starts to brake | different, **and a different place on each plan** |

The first five are the same points on the map for every plan and controller. "Braking" is an event, not a place, and is reported separately.

**Size of the pushes.** Mild, moderate and strong pushes are those that move the car 5, 10 and 20 cm off its path (median of the largest deviation). They are found on the six validation tracks, one corner each, with the Phase I plan only and all controllers and friction levels pooled. A failed run counts as larger than any deviation. No result per controller is looked at. The validation tracks are used for nothing else here. A first round of steps was too coarse near the strong yaw push, where the median jumps because half of the runs fail; it was repeated with finer steps and the same rule. The result:

| Push, for 0.1 s | Mild | Moderate | Strong |
| --- | --- | --- | --- |
| Side force [N] | 20 | 35 | 55 |
| Yaw moment [N m] | 1.5 | 2.2 | 2.7 |

A side force of 55 N is 1.5 times the car's weight, a short hit from another car rather than a gust of wind.

**Conditions.** SlipMPC and residual seeds 0, 1, 2; `v8.4_a4_b4`, `v10_a4_b4`, `v14_a4_b4`; friction 0.6, 0.65, 0.8, 1.0 (mild pushes: 0.6 and 1.0). No scenario is removed because every controller fails it.

**A run.** 2 s of normal driving from a steady state, the push, then up to 4 s. After 2 s the car is in the same state as on a flying lap: 0.5 mm apart in the median, 5 mm in 95% of the cases. The start is moved so that a control instant falls on the place. The same run without a push is the reference. All comparisons with it are at equal track position. A run ends early once the car is back to normal, which means within 5 cm and 0.2 m/s of the reference for 1 s, as in P2.

**P2 in motion.** Every P2 draw is repeated with a car that is already driving: at the draw's place, it is put at the draw's position, course and speed. Steering, yaw rate, sideslip, actuator queue, SlipMPC and policy carry on. Only the history differs from the P2 run, so this isolates what the reset does. It also answers how a controller recovers from the *same deviation* at different speeds, while the pushes show the *same external disturbance*.

**Expectations and criteria**

| | Expectation | Counts as shown if |
| --- | --- | --- |
| H1 | The same push causes more failures on faster plans, mainly on straights and approaches | the share of failed runs rises by at least 1 point, and the 95% interval (bootstrap over corners) excludes 0. For the residual: for every seed |
| H2 | The residual's advantage over SlipMPC grows with speed | the gap grows by at least 1 point from 8.4 to 14 m/s, and the interval excludes 0 |
| H3 | P2 represents a driving car | at least 95% of the draws have the same outcome in motion, and the change from 8.4 to 10 m/s differs by at most 1 point |

H1 and H2 use the moderate and strong pushes at the five fixed places, both kinds pooled, over runs whose reference is safe. Cases with an unsafe reference are counted separately. Recovery time and time lost are always given with the number of runs they cover.

**Check of the early stop.** 240 of the pushes are driven to the end of the lap, to see whether a recovered car stays recovered.

**Cost.** A pilot on one corner of Austin (2,880 pushes, looked at for speed and data quality only) ran 16.5 pushes per second with 8 workers. Pushes: 57,600 runs and 5,760 references, about an hour. P2 in motion: 5,196 draws, about 10 minutes. All 34 corners, with three sizes at every friction level, would take twice as long and mostly add corners where the plans do not differ.

## Results

57,600 pushes and 5,760 undisturbed references. All rules and sizes were fixed before. "Failed" is the same as in step 1: a crash, a spin, off the track, a solver failure or more than 0.5 m from the line. Values with a slash are for top speeds of 8.4 / 10 / 14 m/s.

### The same push on a faster plan

Moderate and strong pushes at the five fixed places, failed runs in percentage points, with the 95% interval over corners. "New / saved": pushes that fail only on the faster plan / only on the Phase I plan.

| Controller | 8.4 m/s, failed | 10 m/s | New / saved | 14 m/s | New / saved |
| --- | --- | --- | --- | --- | --- |
| SlipMPC | 31.4% | +8.4 [+6.5, +10.4] | 281 / 15 | +14.9 [+12.9, +16.8] | 486 / 21 |
| s0 | 19.6% | +6.8 [+5.5, +8.1] | 265 / 48 | +12.6 [+10.4, +14.7] | 435 / 33 |
| s1 | 21.4% | +5.5 [+3.9, +7.3] | 214 / 37 | +12.4 [+9.7, +15.1] | 436 / 39 |
| s2 | 22.8% | +5.8 [+4.6, +7.0] | 204 / 19 | +11.5 [+9.8, +13.3] | 382 / 14 |

These pushes are strong, about 3,200 per plan and controller. The failure rates only say something about pushes of this size, not about ordinary laps.

### Where it happens

![Failed runs by place for three top speeds: they rise on the straight, before the corner and at the braking point, not in the corner](assets/phase2/step15_places.png)

**It is the speed at the place of the push that counts**, not the plan as such. The same pushes, sorted by how much faster the car is there than on the Phase I plan:

| Faster by | Places | SlipMPC, failed | Points | Residual, failed | Points |
| --- | --- | --- | --- | --- | --- |
| Same speed (within 0.1 m/s) | 60 | 30% → 33% | +2.9 [+1.3, +4.5] | 23% → 24% | +1.4 [+0.7, +2.2] |
| 1 to 2 m/s | 40 | 32% → 48% | +17.0 [+13.4, +20.8] | 18% → 32% | +13.4 [+11.0, +15.8] |
| More than 2 m/s | 38 | 34% → 67% | +33.0 [+28.9, +37.2] | 19% → 48% | +28.6 [+24.3, +32.9] |

One reason is in the car itself. With the steering held, sideways motion and rotation die out more slowly at higher speed. The damping ratio is 0.85 at 8.4 m/s, 0.80 at 10 and 0.66 at 14 (small slip angles, nominal tires). After the same push the car swings further out, and more often into a wall or a spin.

Corners with the largest rise from 8.4 to 10 m/s, failed runs in %:

| Corner | SlipMPC | Residual, mean of three seeds |
| --- | --- | --- |
| Catalunya C6 | 27 / 38 / 41 | 18 / 31 / 36 |
| Silverstone C5 | 44 / 59 / 59 | 28 / 39 / 47 |
| Catalunya C5 | 19 / 34 / 39 | 14 / 24 / 32 |
| Silverstone C9 | 24 / 41 / 45 | 16 / 25 / 32 |
| Spielberg C6 | 42 / 52 / 59 | 24 / 31 / 41 |

It is not a matter of a few bad corners: the rate rises at every one of the 20, with both controllers. Taken by place, the braking point is the worst on every plan with the residual. With SlipMPC it is the braking point too, except at 10 m/s, where the approach is slightly worse.

### The residual against SlipMPC

SlipMPC's failures minus those of the residual, on the same pushes, in points:

| | 8.4 m/s | 10 m/s | 14 m/s | Change to 10 m/s | Change to 14 m/s |
| --- | --- | --- | --- | --- | --- |
| s0 | 11.9 | 13.4 | 14.2 | +1.5 [-0.3, +3.5] | +2.3 [-0.2, +4.7] |
| s1 | 10.1 | 13.0 | 12.7 | +2.8 [+1.2, +4.5] | +2.4 [+0.0, +4.8] |
| s2 | 8.8 | 11.4 | 12.2 | +2.6 [+1.3, +4.1] | +3.4 [+2.1, +4.6] |
| all seeds | 10.2 | 12.6 | 13.0 | +2.3 [+0.8, +3.9] | +2.7 [+0.8, +4.5] |

The advantage grows, but only a little. As a share of SlipMPC's failures it does not grow (33 / 32 / 28%). Behind this average are two opposite effects. The split was made after seeing the results:

| Push | SlipMPC, failed % | Residual, failed % | Advantage, 8.4 → 14 m/s | Change |
| --- | --- | --- | --- | --- |
| Side, mild | 5 / 8 / 11 | 1 / 2 / 3 | 4 → 9 | +5.1 [+2.8, +7.7] |
| Side, moderate | 16 / 25 / 30 | 9 / 10 / 12 | 8 → 18 | +10.3 [+7.2, +13.4] |
| Side, strong | 30 / 38 / 44 | 24 / 28 / 31 | 6 → 13 | +7.2 [+5.2, +9.3] |
| Yaw, mild | 12 / 25 / 34 | 4 / 6 / 8 | 8 → 26 | +18.4 [+15.0, +21.8] |
| Yaw, moderate | 33 / 40 / 48 | 18 / 26 / 36 | 15 → 12 | -2.7 [-6.1, +0.3] |
| Yaw, strong | 46 / 56 / 63 | 33 / 44 / 54 | 13 → 9 | -4.1 [-6.1, -1.9] |

*Mild pushes were driven at friction 0.6 and 1.0 only.*

- **Side pushes and light yaw pushes:** the residual gets 1 to 7 points worse from 8.4 to 14 m/s, SlipMPC 6 to 22 points.
- **Harder yaw pushes:** both get worse, and the residual loses part of its lead. Most of these failures are spins and wall contacts. At friction 0.6 one reason is plain: these pushes (2.2 and 2.7 N m) are stronger than the largest moment the front tires can give there (1.9 N m), so no steering can hold the car while the push lasts. That does not explain friction 1.0, where the front tires can give 3.2 N m. There the lead over the moderate push shrinks too, from 8 to 2 points.
- **At 10 m/s the residual still takes these pushes better than SlipMPC does at 8.4 m/s:** 4.2 points fewer failures (interval 2.1 to 6.3, and 3.0 to 5.1 for the single seeds). At 14 m/s the two are about equal.

### Friction

Failed runs in %, moderate and strong pushes at the fixed places:

| | SlipMPC | Residual, mean of three seeds |
| --- | --- | --- |
| Friction 0.6 | 54 / 69 / 77 | 37 / 47 / 54 |
| Friction 0.65 | 40 / 51 / 59 | 29 / 37 / 44 |
| Friction 0.8 | 21 / 27 / 33 | 13 / 16 / 23 |
| Friction 1.0 | 11 / 14 / 18 | 6 / 9 / 13 |

The rise is largest on slippery roads. The Phase I corners use the same 80% of the grip at 0.6 but only 48% at 1.0, so there is more left for recovering.

### Near a wall and away from it

Added while step 2A-0 was running, after the results above were known, so this is exploratory ([step15_room.py](../results/phase2/step15_room.py)). At 22 of the 40 places on straights and before corners, a car on the line could be moved less than 35 cm to one side before it touches a wall, and more than a meter to the other. The same pushes, sorted by their direction, failed runs in % at 8.4 / 10 / 14 m/s:

| Push | Places | SlipMPC | Residual, mean of three seeds | of which side pushes | yaw pushes |
| --- | --- | --- | --- | --- | --- |
| Towards a wall closer than 35 cm | 22 | 76 / 86 / 89 | 50 / 61 / 75 | 48 / 50 / 59 | 52 / 73 / 90 |
| Away from that wall | 22 | 14 / 32 / 57 | 3 / 17 / 32 | 0 / 2 / 3 | 7 / 31 / 61 |
| No wall that close on either side | 18 | 17 / 38 / 56 | 9 / 23 / 39 | 4 / 10 / 16 | 14 / 36 / 63 |

- **Close to a wall, the direction decides.** With the residual on the Phase I plan, half of the pushes towards the near wall end in a crash and 3% of those away from it. Pushes towards a near wall cause a quarter of all its failures.
- **The rise with speed is there without a wall too,** and it comes from the yaw pushes. If the pushes towards near walls ended like those at places without one, the residual would fail 17 / 23 / 30% instead of 21 / 27 / 33%. That lowers all three speeds alike. It is an average over places, not something that was driven.
- **Better recovery is possible.** All four controllers fail together in 15 / 19 / 25% of the pushes. So 24 to 30% of the residual's failures were survived by at least one of the others.

### What became of the runs

Moderate and strong pushes at the fixed places. For the residual, the sum of the three seeds and the single values s0 / s1 / s2.

| | Runs | No usable reference | Failed | Safe, not back to normal within 4 s | Recovered | Recovery time, median | 95% within | Time lost, mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8.4 m/s, SlipMPC | 3200 | 24 | 996 | 25 | 2155 | 0.65 s | 1.8 s | 5 ms |
| 8.4 m/s, residual | 9600 | 0 | 2042 | 25 | 7533 | 0.65 / 0.60 / 0.60 s | 1.6 / 1.5 / 1.4 s | 3 / 3 / 3 ms |
| 10 m/s, SlipMPC | 3200 | 16 | 1270 | 30 | 1884 | 0.70 s | 2.0 s | 5 ms |
| 10 m/s, residual | 9600 | 8 | 2617 | 56 | 6919 | 0.65 / 0.65 / 0.65 s | 1.8 / 1.8 / 1.6 s | 4 / 3 / 3 ms |
| 14 m/s, SlipMPC | 3200 | 64 | 1448 | 36 | 1652 | 0.75 s | 2.0 s | 5 ms |
| 14 m/s, residual | 9600 | 8 | 3203 | 51 | 6338 | 0.65 / 0.65 / 0.65 s | 1.8 / 1.9 / 1.6 s | 4 / 4 / 3 ms |

- **Speed decides whether the car recovers, not how long it takes.** Recovery times describe only the recovered runs, and those are fewer on faster plans.
- "No usable reference": 17 of the 5,760 undisturbed runs already fail, all at friction 0.6. 15 are SlipMPC's, at Austin C1 and C3 and Silverstone C5. Two are the residual's, at Silverstone C5 on the faster plans. These runs start 2 s before the place; on the normal laps of step 1 the residual had no failure on these plans.
- One run of all 57,600 ended with a solver failure, a yaw push with seed 0 on the 10 m/s plan. All others are walls, spins, off the track or more than 0.5 m from the line.

<details><summary>How hard these pushes hit: deviations, wall distance, tire use, limits reached</summary>

Median over all runs with a usable reference. The last two columns are shares of the time.

| | Largest deviation | Sideslip changed by | Yaw rate changed by | Closest to a wall | Tire force used, front / rear | Steering at its speed limit | Acceleration limited |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8.4 m/s, SlipMPC | 14 cm | 0.16 rad | 2.0 rad/s | 0.13 m | 81 / 88% | 2.7% | 0.00% |
| 8.4 m/s, residual | 11 cm | 0.16 rad | 1.8 rad/s | 0.21 m | 79 / 90% | 3.2% | 0.01% |
| 10 m/s, SlipMPC | 15 cm | 0.18 rad | 2.1 rad/s | 0.11 m | 83 / 92% | 3.6% | 0.01% |
| 10 m/s, residual | 13 cm | 0.17 rad | 2.0 rad/s | 0.18 m | 82 / 93% | 4.3% | 0.02% |
| 14 m/s, SlipMPC | 15 cm | 0.19 rad | 2.2 rad/s | 0.10 m | 84 / 94% | 4.3% | 0.05% |
| 14 m/s, residual | 13 cm | 0.18 rad | 2.0 rad/s | 0.17 m | 84 / 95% | 5.6% | 0.07% |

</details>

**Stopping early hides nothing.** Of the 240 pushes that were driven to the end of the lap, 4 have no usable reference. The other 236 end as in the short runs: 76 fail, and all 160 that were safe after 4 s also finish the lap safely.

### P2 in motion

Every P2 draw once more, with a car that is already driving when it is put into the disturbed state. SlipMPC · s0/s1/s2, failures of 400.

| | From a reset | In motion | Fail only from a reset | Fail only in motion | Same outcome, at least |
| --- | --- | --- | --- | --- | --- |
| P2-screened, 8.4 m/s | 9 · 2/4/5 | 11 · 2/4/5 | 1 · 0/1/0 | 3 · 0/1/0 | 99.0% |
| P2-screened, 10 m/s | 23 · 6/10/9 | 19 · 6/12/9 | 6 · 0/0/1 | 2 · 0/2/1 | 98.0% |
| P2-screened, 14 m/s | 42 · 13/15/13 | 46 · 12/16/13 | 1 · 1/1/0 | 5 · 0/2/0 | 98.5% |
| P2-raw, 8.4 m/s | 24 · 16/19/16 | 25 · 16/19/16 | 1 · 1/2/0 | 2 · 1/2/0 | 99.0% |
| P2-raw, 10 m/s | 44 · 25/32/30 | 41 · 23/34/29 | 5 · 2/1/2 | 2 · 0/3/1 | 98.2% |
| P2-raw, 14 m/s | 67 · 40/42/40 | 72 · 38/44/40 | 0 · 3/1/0 | 5 · 1/3/0 | 98.8% |

- **Single draws agree almost always.** The reset is not what makes these starts hard.
- **The step from 8.4 to 10 m/s agrees within 0.5 points for every seed.** For SlipMPC it is within 1 point in P2-raw, but not in P2-screened: 2.0 points more failures in motion instead of 3.5.
- **The step 1 verdict on 10 m/s would be the same with these numbers.** In P2-screened, SlipMPC (+8) and s1 (+8) exceed the limit of 4 more failures. In P2-raw all controllers do.

**What the reset throws away is small** against what P2 itself does to the car (up to 20 cm, 100 mrad and 0.5 m/s), which explains the agreement. The steering delay turned out not to matter here: at a control instant the previous command had always been carried out.

<details><summary>How the driving car differed from the steady state just before it was moved</summary>

Median / 95%.

| | SlipMPC | Residual |
| --- | --- | --- |
| Beside the line | 0.7 / 5.3 cm | 3.5 / 10.3 cm |
| Speed off the plan | 0.02 / 0.17 m/s | 0.02 / 0.17 m/s |
| Course off the line | 3 / 25 mrad | 6 / 26 mrad |
| Sideslip differs by | 6 / 32 mrad | 8 / 32 mrad |
| Yaw rate differs by | 0.06 / 0.30 rad/s | 0.07 / 0.32 rad/s |
| Steering angle differs by | 5 / 27 mrad | 7 / 30 mrad |
| Steering commanded but not yet done | 0 / 0 mrad | 0 / 0 mrad |
| Last steering correction | 0 / 0 mrad | 24 / 59 mrad |

</details>

### The expectations

| | Result |
| --- | --- |
| H1: the same push causes more failures on faster plans | **Shown**, for SlipMPC and for all three seeds, at 10 and at 14 m/s. The rise is on the straights and approaches, as expected |
| H2: the residual's advantage grows with speed | **Shown for the three seeds together, but small:** +2.7 points. Of the single seeds only s2 meets the criterion on its own |
| H3: P2 represents a driving car | **Shown for the residual, not for SlipMPC.** At least 98% of the draws end the same way. But for SlipMPC the step from 8.4 to 10 m/s in P2-screened differs by 1.5 points, more than the 1 point allowed |

### Limits

- **Failure rates here are not crash probabilities.** The sizes were chosen so that the pushes move the car 5, 10 and 20 cm. How often a race brings such pushes is unknown.
- **A push is an idealized force** of constant size for 0.1 s. Contact with another car or a curb is not simulated.
- **The controllers see the exact state.** With sensor noise or delay, recovery would be harder.
- **20 corners with a straight before them.** The intervals describe how much the effect differs between these corners. The seeds drive the same pushes and are not independent samples.
- **Looked at after the runs, not planned as a test:** the split by speed difference, the split by kind and size, and the comparison of the residual at 10 m/s with SlipMPC at 8.4 m/s.

## Reproduce

```bash
uv run python -m pilot.disturb run pushes --out results/phase2/step15       # 57,600 pushes, about an hour with 8 workers
uv run python -m pilot.disturb run p2 --out results/phase2/step15           # 5,196 disturbed starts, 10 min
uv run python -m pilot.disturb run whole_laps --out results/phase2/step15   # 240 pushes driven to the end of the lap
PYTHONPATH=. uv run python results/phase2/step15_analysis.py                # tables and figures
PYTHONPATH=. uv run python results/phase2/step15_room.py                    # near a wall and away from it (added later)
uv run python results/phase2/check_step2_reports.py                         # do these tables say what the CSV files say?
```

The pushes were driven track by track and put together afterwards, which gives the same file as one run. The calibration (`uv run python -m pilot.disturb calibrate`) refuses to overwrite the frozen scenarios in [benchmarks/phase2_step15](../benchmarks/phase2_step15/). Tables: [step15_tables/](../results/phase2/step15_tables/).
