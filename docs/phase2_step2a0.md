# Phase II, step 2A-0: what is it worth to know the friction?

The Phase I plan assumes friction 0.6 everywhere. This step gives the speed planner the *true* friction and measures how much faster the car can go under the [step 1 rules](phase2_step1.md). It is a planning experiment with privileged information: an upper reference for any friction estimate, within the plans tested here. Nothing is estimated and nothing is trained.

## Protocol

Written before the comparison was driven. Settings: [configs/phase2_step2a0.yaml](../configs/phase2_step2a0.yaml), code: [`pilot.oracle`](../pilot/oracle.py).

**What knows the friction.** Only the limits of the speed plan. SlipMPC (its model with nominal tires, its weights, its limits), the policy and its inputs, the actuators and the plant are those of Phase I. The controllers see a faster or slower plan, not the reason for it. The friction is constant within a run.

**The cornering limit.** Phase I corners at no more than 4.94 m/s², which is 80% of the grip at friction 0.6. Here the cap is a share *c* of the true grip: `cap = c · μ · μ₀ · g`, with the same friction ellipse for braking and accelerating in corners. *c* = 0.80 keeps the share of Phase I at every friction level. Equal shares do not have to be equally safe; that is one of the things to find out.

| Family | Cornering cap | Top speed | Braking and acceleration |
| --- | --- | --- | --- |
| A | 4.94 | 8.4 | 4 (Phase I) |
| B | 4.94 | 10, 12, 14, the same at every friction level | 4 |
| C | 4.94 | chosen per friction level | 4 |
| D | *c* · grip, *c* from 0.70 to 0.90 | 8.4 | 4 |
| E | *c* · grip | chosen per friction level | 4 |
| F | *c* · grip | as the best of E | 4 · μ/0.6, the same share as Phase I at 0.6 |
| B′ | *c* · grip *at 0.6*, *c* < 0.80, the same at every friction level | 10, 14 | 4 |

A, B and C are step 1 runs. B′ is a fixed plan, no knowledge needed: a bit slower in corners, faster on straights. It is here so that a gain that any fixed plan can have is not credited to knowing the friction.

**Stages.** One plan at one friction level is a *cell*. Laps and both P2 sets are driven for all *c* at 8.4 m/s first. Higher top speeds follow only for a *c* that passes laps and P2-screened at that friction level for at least one controller family. In step 1, a higher top speed with the same corners never made a plan safer. B′ needs to pass at 0.6 first. F follows for the fastest passing cell per friction level. Flying laps are driven for every cell that passes laps and P2-screened.

**Rules.** Those of step 1, against Phase I with the same controller; the residual has to pass with all three seeds.

- *Per friction level:* no more unsafe laps, no more failed stints, and at most 1 point more failed disturbed starts, for P2-screened and P2-raw. With 100 draws per level that is one more failure, so single levels are a coarse test.
- *Strategy:* one plan per friction level, judged on all four levels together, as in step 1 (4 of 400 draws). Of the strategies that pass, the best is the one with the highest mean gain on flying laps, worst seed. The best fixed plan is found the same way.

**Disturbed starts.** The same draws as in step 1, at the speed of the plan. Faster corners can ask for more grip at the start than there is. Such a draw starts in the steady state of the tightest corner that needs at most 95% of the tires' force. It is counted, not dropped.

**Expectations**

| | Expectation | Counts as shown if |
| --- | --- | --- |
| K1 | The same share of the grip is equally safe at every friction level | *c* = 0.80 at 8.4 m/s passes at 0.65, 0.8 and 1.0 |
| K2 | Knowing the friction is worth a faster plan | a strategy passes every step 1 rule, including P2-raw, and gains at least 3% at 0.8 and at 1.0 (flying laps, worst seed), and 1% more on average than the best fixed plan that passes |
| K3 | On high friction, P2-raw limits the top speed, not the corners | at 0.8 and 1.0, faster corners at 8.4 m/s pass P2-raw while a higher top speed fails it |
| K4 | SlipMPC holds back in fast corners | its limit on the rear slip angle is 0.12 rad whatever the friction, while the tires need 0.12 / 0.13 / 0.17 / 0.21 rad for 80% of their force at 0.6 / 0.65 / 0.8 / 1.0. The car then stays below the planned corner speed at 0.8 and 1.0 |

The best strategy is put together from the cells after seeing them, so its numbers on the development tracks are optimistic. It is therefore driven once more on the six validation tracks. Those have already been used in step 1, so this is a second look, not a final test.

**Added during the runs** ([step2a0_added.py](../results/phase2/step2a0_added.py)). The first three additions were fixed before any strategy was put together, but after seeing the laps and disturbed starts of the first two stages. The fourth came after the first strategies.

1. *Smaller steps in the corners.* At friction 0.8 and 1.0 every share from 0.70 up failed on laps or P2-screened. The Phase I cap is a share of 0.60 and 0.48 there, so the range just above Phase I was not covered: the grid relied on K1, which turned out to be wrong. Added: *c* = 0.65 at friction 0.8, and 0.50, 0.55, 0.60 and 0.65 at 1.0.
2. *The budget of a strategy.* The stages above only go on with cells that have at most 1 more failure of 100 at their own level. A strategy may have 4 more of 400, at whichever level it likes. The step 1 plans have flying laps anyway, so the search would have favored them over faster corners. All later stages are therefore repeated for every cell that a strategy could use: laps no worse and at most 4 more failures in P2-screened. Flying laps are left out where another cell of the same level is at least as fast with no more failures, for every seed.
3. *14 m/s for all seeds.* Step 1 has flying laps at 14 m/s for SlipMPC and seed s2 only, so no residual strategy could have used that speed. The two other seeds are added where a strategy could use them.
4. *The plans for friction 0.8 at 1.0.* The grid sets corner speeds as a share of the grip, so the same share means a faster corner at 1.0 than at 0.8. A strategy with only two plans (below) needs the same corner speed at both. Added: the plans with *c* = 0.65, 0.70 and 0.75 that can be used at 0.8, driven at 1.0 with the same limit in m/s². That is *c* = 0.52, 0.56 and 0.60 there.

**Added to the evaluation**, after seeing the strategies of the planned cells:

- *Never slower on a better road.* The rules above allow a strategy that drives slower on a better road, and the first ones that came out do. A planner that starts from a cautious estimate drives the plan for 0.8 on a road with friction 1.0 for a while, so that plan has to be safe there too. The best strategy of this kind is reported as well.
- *Two plans only*, one up to friction 0.65 and one from 0.8. This is what a grip classifier could use.
- *All starts at every friction level* ([step2a0_draws.py](../results/phase2/step2a0_draws.py)). Every level has its own 100 raw starts. To see whether a plan is stopped by the road or by the starts drawn for it, selected cells get all 400. This decides nothing.

The first stage also suggested an explanation, tested on the added cells. SlipMPC wants to keep the rear slip angle below 0.12 rad at any friction. At that angle the tires give 4.87 / 5.06 / 5.49 / 5.87 m/s² at friction 0.6 / 0.65 / 0.8 / 1.0, which is 79 / 76 / 67 / 57% of the grip: the better the road, the smaller the share that SlipMPC lets itself use.

| | Expectation, written before the added cells were driven | Counts as shown if |
| --- | --- | --- |
| K5 | SlipMPC's own slip limit sets its safe corner speed | with SlipMPC at 8.4 m/s, *c* = 0.65 at friction 0.8 and *c* = 0.50 and 0.55 at 1.0 pass laps and P2-screened, and *c* = 0.65 at 1.0 fails (0.60 is too close to 57% to say) |

RESULTS_GO_HERE

### Limits

- **Privileged information.** The planner is told the exact friction before the start. No real car has that. The numbers are the most that perfect knowledge brings *within the plans tested here*, not the most that is possible.
- **Constant friction.** One friction per run, the same for all four tires and the whole track.
- **The controllers stay as they are.** SlipMPC still plans with nominal friction and the policies were trained on slower plans. A controller made for the friction could do more.
- **Coarse steps.** Five shares of the grip and three top speeds. With 100 disturbed starts per friction level, one more failure is already one point.
- **Chosen after seeing.** The best strategy is picked from many cells, so its development numbers are optimistic. The validation run is a second look on tracks that step 1 has already used.

## Reproduce

```bash
uv run python -m pilot.oracle run cap --out results/phase2/step2a0             # one stage after the other: later stages depend on earlier ones
uv run python -m pilot.oracle run both --out results/phase2/step2a0
uv run python -m pilot.oracle run fixed_cap --out results/phase2/step2a0
uv run python -m pilot.oracle run longitudinal --out results/phase2/step2a0
uv run python -m pilot.oracle run stints --out results/phase2/step2a0
PYTHONPATH=. uv run python results/phase2/step2a0_analysis.py                  # tables and figures
uv run python results/phase2/check_step2_reports.py step2a0                    # do these tables say what the CSV files say?
```

Families A, B and C reuse the step 1 runs. The validation and in-motion runs are driven with `pilot.oracle drive` and [step2a0_pushes.py](../results/phase2/step2a0_pushes.py). Tables: [step2a0_tables/](../results/phase2/step2a0_tables/).
