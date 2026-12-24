# Phase II, step 1.5: disturbances while driving

P2 starts a car in a disturbed state. Here the car drives normally first and is then pushed. The question is whether the loss of robustness at higher speed, seen in [step 1](phase2_step1.md), also appears that way.

This is an additional diagnostic. P2-raw and P2-screened are unchanged, and **the step 1 selection does not depend on this page**.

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

RESULTS_GO_HERE

## Reproduce

```bash
uv run python -m pilot.disturb run pushes --out results/phase2/step15       # 57,600 pushes, about an hour with 8 workers
uv run python -m pilot.disturb run p2 --out results/phase2/step15           # 5,196 disturbed starts, 10 min
uv run python -m pilot.disturb run whole_laps --out results/phase2/step15   # 240 pushes driven to the end of the lap
PYTHONPATH=. uv run python results/phase2/step15_analysis.py                # tables and figures
uv run python results/phase2/check_step2_reports.py                         # do these tables say what the CSV files say?
```

The pushes were driven track by track and put together afterwards, which gives the same file as one run. The calibration (`uv run python -m pilot.disturb calibrate`) refuses to overwrite the frozen scenarios in [benchmarks/phase2_step15](../benchmarks/phase2_step15/). Tables: [step15_tables/](../results/phase2/step15_tables/).
