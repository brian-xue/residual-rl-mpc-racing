# Phase II, step 2A-0: what is it worth to know the friction?

The Phase I plan assumes friction 0.6 everywhere. This step gives the speed planner the *true* friction and measures how much faster the car can go under the [step 1 rules](phase2_step1.md). It is a planning experiment with privileged information: an upper reference for any friction estimate, within the plans tested here. Nothing is estimated and nothing is trained.

## Result

**Knowing the friction is worth about 3 to 3.5% lap time within the step 1 rules.** On the development tracks the best strategies gain 3 to 5%. What holds on the validation tracks as well is mainly one simple change: a top speed of 10 m/s instead of 8.4 on good roads. No plan that is the same on every road gains anything within the rules.

| Faster than Phase I, mean of the four friction levels | SlipMPC, development | SlipMPC, validation | Residual, development | Residual, validation |
| --- | --- | --- | --- | --- |
| All rules, best fixed plan | 0.0% | 0.0% | 0.0% | 0.0% |
| All rules, friction known | 4.7% | fails | 5.0% | fails |
| All rules, friction known, never slower on a better road | 3.4% | 3.7% | 2.7% | fails |
| Without P2-raw, best fixed plan | 0.0% | 0.0% | 7.8% | fails |
| Without P2-raw, friction known | 7.8% | not driven | 9.5% | 10.5% |

*Flying laps; for the residual, the worst of the three seeds. "All rules" are those of step 1: laps, flying laps, P2-screened and P2-raw. "Fails": breaks a rule on the validation tracks.*

- **What holds: a higher top speed on good roads.** SlipMPC with 10 m/s at friction 0.8 and 1.0 meets every rule on both sets of tracks. With the residual, the same change gains 3.5% and meets every rule on the validation tracks. On the development tracks it has 5 to 8 more P2-raw failures of 400, where 4 are allowed. So it is right at the limit.
- **What does not hold: the residual's faster corners.** On the development tracks they gain 2.7% with all three seeds. On the validation tracks, seed s1 hits the wall at the exit of Monza's first corner, in every lap at friction 0.65 and 0.8. Seeds s0 and s2 pass.
- **The faster strategies of the second row would not help a real planner either.** They drive 12 or 14 m/s at friction 0.8, but only 8.4 m/s on the better road. That rests on which 100 starts were drawn for each friction level.
- **What still limits the car when the friction is known** is mostly room to the wall. For the top speed it is the starts right beside a wall, which fail on any road, and on slippery roads other disturbed starts too. In corners it is SlipMPC's own limit on the rear slip angle, and with the residual a seed that runs wide where the wall is close.
- **Without P2-raw,** one fixed plan gains 7.8% with the residual on the development tracks: corners 6.5% slower, 14 m/s on the straights. Knowing the friction adds 1.8 points there. But this plan has 17 to 21 more P2-raw failures of 400, and on the validation tracks s0 loses the car on Monza's long straight. It stays an experimental trade-off and does not replace Phase I.
- **Pushed while driving, every faster strategy fails more often than Phase I:** by 1 to 4 points for those that gain about 3%, by 6 to 10 points for those that gain 8 to 10%.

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
- *10 m/s on good roads, Phase I otherwise.* Added to the last two tables after the validation run, when the residual's corner strategy had failed there. The rules above did not pick it. For SlipMPC it is almost the strategy they did pick.

The first stage also suggested an explanation, tested on the added cells. SlipMPC wants to keep the rear slip angle below 0.12 rad at any friction. At that angle the tires give 4.87 / 5.06 / 5.49 / 5.87 m/s² at friction 0.6 / 0.65 / 0.8 / 1.0, which is 79 / 76 / 67 / 57% of the grip: the better the road, the smaller the share that SlipMPC lets itself use.

| | Expectation, written before the added cells were driven | Counts as shown if |
| --- | --- | --- |
| K5 | SlipMPC's own slip limit sets its safe corner speed | with SlipMPC at 8.4 m/s, *c* = 0.65 at friction 0.8 and *c* = 0.50 and 0.55 at 1.0 pass laps and P2-screened, and *c* = 0.65 at 1.0 fails (0.60 is too close to 57% to say) |

## Results

"Phase I" in a table means the Phase I plan. "65%, 8.4 m/s" is a plan that uses 65% of the grip in corners and has a top speed of 8.4 m/s; "fixed 70%" means 70% of the grip at friction 0.6 on every road. Plans without a percentage have the Phase I corners.

### How fast may the corners be?

![Failed disturbed starts against the share of the grip used in corners, one panel per friction level. SlipMPC's failures rise from the point where the rear tires reach a slip angle of 0.12 rad.](assets/phase2/step2a0_corners.png)

*Top speed 8.4 m/s. Phase I uses 80 / 74 / 60 / 48% of the grip at friction 0.6 / 0.65 / 0.8 / 1.0.*

- **The same share of the grip is not equally safe.** 80% works at friction 0.6, which is Phase I, and with the residual at 0.65. At 0.8 and 1.0 it fails: SlipMPC loses all 12 laps, residual seed s1 three of its 12.
- **Some corner speed is free on good roads.** With 65% of the grip at friction 0.8 and 56% at 1.0, not one more start fails than in Phase I, in either set, with any controller. That saves 1.7 and 3.1% lap time.
- **SlipMPC is stopped by its own slip limit.** The added cells came out as predicted (K5).
- **The residual gets further, until one seed and one corner stop it.** At friction 1.0, 65% of the grip passes with all three seeds and saves 5.1%. With 70% or more, s1 hits the wall in Austin C9 in every lap there. At friction 0.8, all new failures with 70 and 75% of the grip are in the same corner.

<details><summary>All corner speeds at a top speed of 8.4 m/s</summary>

| Friction | Share of the grip | Limit, m/s² | Lap time saved, SlipMPC / residual | Unsafe laps of 12, SlipMPC · s0/s1/s2 | P2-screened, failed of 100 | P2-raw, failed of 100 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 70% | 4.32 | -2.8% / -3.1% | 0 · 0/0/0 | 3 · 0/0/0 | 4 · 1/1/1 |
| 0.6 | 75% | 4.63 | -1.3% / -1.4% | 0 · 0/0/0 | 3 · 0/0/0 | 4 · 1/1/1 |
| 0.6 | 80% (Phase I) | 4.94 | +0.0% / +0.0% | 3 · 0/0/0 | 3 · 0/0/1 | 4 · 1/1/1 |
| 0.6 | 85% | 5.25 | – / – | 11 · 0/3/0 | 12 · 0/1/1 | 13 · 1/2/1 |
| 0.6 | 90% | 5.56 | – / – | 12 · 3/6/9 | 25 · 4/5/5 | 26 · 5/6/6 |
| 0.65 | 70% | 4.68 | -1.2% / -1.2% | 0 · 0/0/0 | 2 · 0/1/1 | 9 · 7/8/7 |
| 0.65 | 74% (Phase I) | 4.94 | +0.0% / +0.0% | 0 · 0/0/0 | 3 · 0/2/2 | 10 · 7/9/8 |
| 0.65 | 75% | 5.02 | +0.3% / +0.3% | 0 · 0/0/0 | 4 · 1/2/2 | 11 · 8/9/8 |
| 0.65 | 80% | 5.35 | – / +1.6% | 6 · 0/0/0 | 7 · 1/3/3 | 12 · 8/10/9 |
| 0.65 | 85% | 5.68 | – / – | 9 · 0/3/0 | 17 · 6/8/4 | 23 · 13/15/10 |
| 0.65 | 90% | 6.02 | – / – | 12 · 0/12/8 | 25 · 10/12/14 | 30 · 17/20/19 |
| 0.8 | 60% (Phase I) | 4.94 | +0.0% / +0.0% | 0 · 0/0/0 | 3 · 2/2/2 | 5 · 4/4/4 |
| 0.8 | 65% | 5.35 | +1.7% / +1.7% | 0 · 0/0/0 | 3 · 2/2/2 | 5 · 4/4/4 |
| 0.8 | 70% | 5.76 | +3.0% / +3.0% | 0 · 0/0/0 | 7 · 2/5/2 | 9 · 4/6/4 |
| 0.8 | 75% | 6.17 | – / +4.0% | 9 · 0/0/0 | 19 · 2/5/3 | 21 · 4/6/5 |
| 0.8 | 80% | 6.58 | – / – | 12 · 0/3/0 | 27 · 4/6/7 | 29 · 6/7/9 |
| 0.8 | 85% | 7.00 | – / – | 12 · 0/8/6 | 35 · 4/12/10 | 37 · 6/12/12 |
| 0.8 | 90% | 7.41 | – / – | 12 · 0/12/12 | 44 · 6/17/16 | 45 · 8/17/18 |
| 1.0 | 48% (Phase I) | 4.94 | +0.0% / +0.0% | 0 · 0/0/0 | 0 · 0/0/0 | 5 · 4/5/3 |
| 1.0 | 50% | 5.14 | +0.9% / +0.9% | 0 · 0/0/0 | 0 · 0/0/0 | 5 · 4/5/3 |
| 1.0 | 52% | 5.35 | +1.7% / +1.7% | 0 · 0/0/0 | 0 · 0/0/0 | 5 · 4/5/3 |
| 1.0 | 55% | 5.66 | +2.8% / +2.7% | 0 · 0/0/0 | 0 · 0/0/0 | 5 · 4/5/3 |
| 1.0 | 56% | 5.76 | +3.1% / +3.1% | 0 · 0/0/0 | 0 · 0/0/0 | 5 · 4/5/3 |
| 1.0 | 60% | 6.17 | +4.3% / +4.1% | 0 · 0/0/0 | 2 · 0/0/1 | 7 · 4/5/4 |
| 1.0 | 65% | 6.69 | – / +5.1% | 6 · 0/0/0 | 4 · 0/0/1 | 9 · 4/5/4 |
| 1.0 | 70% | 7.20 | – / – | 9 · 0/3/0 | 8 · 1/0/2 | 13 · 5/5/5 |
| 1.0 | 75% | 7.72 | – / – | 12 · 0/3/0 | 15 · 1/2/2 | 20 · 5/7/5 |
| 1.0 | 80% | 8.23 | – / – | 12 · 0/3/0 | 24 · 1/3/3 | 28 · 5/8/6 |
| 1.0 | 85% | 8.75 | – / – | 12 · 0/6/5 | 32 · 3/3/3 | 35 · 7/8/6 |
| 1.0 | 90% | 9.26 | – / – | 12 · 0/6/6 | 37 · 3/5/4 | 39 · 7/10/7 |

*No lap time where more laps are unsafe than in Phase I: the remaining laps are not the same ones.*

</details>

**What happens beyond SlipMPC's limit.** Laps on the plan with 80% of the grip ([step2a0_slip_limit.py](../results/phase2/step2a0_slip_limit.py)):

| Friction | Plan asks for, m/s² | Tires give at 0.12 rad, m/s² | SlipMPC's prediction is at the limit | SlipMPC drives at | and gets this far outside the line | Unsafe laps | Residual, outside the line | Unsafe laps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.65 | 5.4 | 5.1 | 20% | 100% | 10 cm | 6 of 12 | 7 cm | 0 of 36 |
| 0.8 | 6.6 | 5.5 | 85% | 100% | 56 cm | 12 of 12 | 18 cm | 3 of 36 |
| 1.0 | 8.2 | 5.9 | 96% | 96% | 45 cm | 12 of 12 | 24 cm | 3 of 36 |

*Control steps in corners. Speed: mean share of the planned speed. Distance: exceeded in 5% of these steps.*

SlipMPC models linear tires with nominal grip, so at 0.12 rad it expects 6.7 m/s² on any road and gets less. When it is at its limit it cannot turn in further. It does not slow down either. It runs wide, and its own prediction says so: half a second ahead it is 10 cm outside the line on average at friction 0.8 and 19 cm at 1.0. The residual adds its steering after the MPC, so the limit does not bind it.

![One corner at friction 1.0: SlipMPC holds its rear slip angle near 0.12 rad and runs half a meter wide into the wall. The residual goes to 0.17 rad and stays on the line.](assets/phase2/step2a0_slip_limit.png)

*First corner of Spielberg at friction 1.0, 80% of the grip.*

**Why Austin C9.** Beyond the free range, s1 runs up to 46 cm wide in left-hand corners, s0 and s2 at most 17 cm. In most corners there is room for that. The four with the least room between the line and the outer wall are Spielberg C6 (28 cm), Silverstone C3 (30 cm), Austin C9 (33 cm) and Austin C7 (39 cm). Half the width of the car takes 16 cm of it.

### How fast may the straights be?

Every friction level of the benchmark has its own 100 raw starts, so a few unlucky ones can make a level look better or worse than it is. With the residual, 14 m/s costs only 2 more failures at friction 0.8, but 7 to 11 at 1.0. To separate the road from the draw, selected plans got all 400 starts at every friction level ([step2a0_draws.py](../results/phase2/step2a0_draws.py)):

![Failed starts against friction for three top speeds. Among the 33 starts that failed the screen the rate hardly depends on friction; among the other 367 it falls steeply from friction 0.6 to 0.8.](assets/phase2/step2a0_draws.png)

*Residual, mean of the three seeds. The two scales differ by a factor of ten.*

| Friction | Top speed | Failed, the 33 starts that failed the screen, SlipMPC · s0/s1/s2 | Failed, the other 367 | SlipMPC, points more than Phase I | Residual, points more than Phase I |
| --- | --- | --- | --- | --- | --- |
| 0.6 | Phase I | 18 · 18/18/16 | 34 · 14/12/8 | | |
| 0.6 | 10 m/s | 28 · 24/27/26 | 72 · 23/23/16 | +12.0 [8.8, 15.2] | +4.4 [2.8, 6.3] |
| 0.6 | 14 m/s | 32 · 31/32/31 | 115 · 34/33/25 | +23.8 [19.7, 28.0] | +8.3 [6.0, 10.8] |
| 0.65 | Phase I | 17 · 17/18/16 | 11 · 3/7/4 | | |
| 0.65 | 10 m/s | 26 · 22/25/25 | 24 · 8/12/10 | +5.5 [3.2, 8.0] | +3.1 [1.6, 4.8] |
| 0.65 | 14 m/s | 30 · 30/31/30 | 52 · 12/17/15 | +13.5 [10.2, 17.0] | +5.8 [3.8, 8.1] |
| 0.8 | Phase I | 16 · 15/16/15 | 2 · 2/2/2 | | |
| 0.8 | 10 m/s | 23 · 22/23/22 | 4 · 2/3/5 | +2.2 [1.0, 3.8] | +2.1 [0.9, 3.4] |
| 0.8 | 14 m/s | 30 · 30/30/30 | 12 · 4/5/7 | +6.0 [3.8, 8.5] | +4.5 [2.6, 6.5] |
| 1.0 | Phase I | 15 · 13/15/13 | 2 · 1/2/2 | | |
| 1.0 | 10 m/s | 23 · 21/23/22 | 2 · 2/2/4 | +2.0 [0.8, 3.5] | +2.3 [1.2, 3.8] |
| 1.0 | 14 m/s | 29 · 28/29/30 | 5 · 2/3/5 | +4.2 [2.5, 6.2] | +4.2 [2.5, 6.2] |

*All 400 starts, with the 95% interval (bootstrap over starts).*

- **Beside a wall, a higher top speed costs about the same on every road.** 33 of the 400 starts failed the [fixed-action screen](phase2_step1.md). Typically they stand 14 cm from a wall, and 29 of them head for it. About half of them already fail at 8.4 m/s, nine in ten at 14 m/s.
- **Elsewhere it costs a lot on slippery roads and almost nothing on good ones.** Only this part can be bought with knowledge of the friction.
- **So 10 m/s on good roads only is right at the limit.** It costs 2.0 to 2.3 points at friction 0.8 and at 1.0. Over the four levels that is 1.1 points, just above the 1 point that is allowed. Faster corners cost less: 65% of the grip at 0.8 and 55% at 1.0 come to 0.3 points with SlipMPC and less than 0.1 with the residual. The residual's best corner strategy (80 / 75 / 65% at friction 0.65 / 0.8 / 1.0) comes to 0.4 / 0.8 / 0.8 points for s0 / s1 / s2.

### The best strategies

![Lap time saved against additional failed starts for every plan, one panel per friction level](assets/phase2/step2a0_cells.png)

*Residual, worst seed: every plan whose laps are as safe as in Phase I. Failed starts: the worse of the two P2 sets. Pale blue: at most one more failure of 100, the limit for a single level.*

Best strategy for each kind of knowledge on the development tracks, all rules:

| | What knows the friction | 0.6 | 0.65 | 0.8 | 1.0 | Mean gain | More failures of 400, P2-screened | P2-raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | Top speed | Phase I | Phase I | 12 m/s (10.2%) | 10 m/s (6.4%) | 4.1% | +0 | +4 |
| SlipMPC | Corner speed | Phase I | 75%, 8.4 m/s (0.3%) | 65%, 8.4 m/s (1.7%) | 60%, 8.4 m/s (4.3%) | 1.6% | +3 | +3 |
| SlipMPC | All limits | Phase I | 70%, 10 m/s, harder braking (5.6%) | 12 m/s (10.2%) | 56%, 8.4 m/s (3.1%) | 4.7% | +1 | +4 |
| SlipMPC | All limits, never slower on a better road | Phase I | Phase I | 10 m/s (6.4%) | 50%, 10 m/s (7.4%) | 3.4% | +0 | +4 |
| SlipMPC | All limits, two plans only | 75%, 8.4 m/s (-1.3%) | fixed 75%, 8.4 m/s (-1.4%) | 65%, 10 m/s (8.3%) | 52%, 10 m/s (8.4%) | 3.5% | +0 | +4 |
| Residual | Top speed | Phase I | Phase I | 14 m/s (11.8%) | Phase I | 2.9% | +0/+0/+0 | +2/+2/+2 |
| Residual | Corner speed | Phase I | 80%, 8.4 m/s (1.6%) | 75%, 8.4 m/s (4.0%) | 65%, 8.4 m/s (5.2%) | 2.7% | +1/+4/+3 | +1/+3/+3 |
| Residual | All limits | Phase I | 70%, 8.4 m/s (-1.2%) | 70%, 14 m/s (15.9%) | 65%, 8.4 m/s (5.2%) | 5.0% | +0/+3/+2 | +2/+4/+3 |
| Residual | All limits, never slower on a better road | Phase I | 80%, 8.4 m/s (1.6%) | 75%, 8.4 m/s (4.0%) | 65%, 8.4 m/s (5.2%) | 2.7% | +1/+4/+3 | +1/+3/+3 |
| Residual | All limits, two plans only | Phase I | Phase I | 75%, 8.4 m/s (4.0%) | 60%, 8.4 m/s (4.1%) | 2.0% | +0/+3/+2 | +0/+2/+2 |

*Gains against Phase I on flying laps. Residual: worst seed; failures for s0/s1/s2. The best plan without knowledge is Phase I itself, for both.*

- **Two plans are enough for most of it.** A planner that only tells "up to 0.65" from "0.8 and above" gets 3.5% with SlipMPC and 2.0% with the residual. That is what a grip classifier could use.
- **All new failures are wall hits.** In the strategies that are never slower on a better road, SlipMPC has 4 new ones, all on straights. The residual has 7 over its three seeds, 4 of them in Austin C9.

<details><summary>The same without P2-raw, and the fastest plan for every single friction level</summary>

| | What knows the friction | 0.6 | 0.65 | 0.8 | 1.0 | Mean gain | More failures of 400, P2-screened | P2-raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | Nothing, best fixed plan | Phase I | Phase I | Phase I | Phase I | 0.0% | +0 | +0 |
| SlipMPC | Top speed | Phase I | 10 m/s (6.4%) | 12 m/s (10.2%) | 14 m/s (11.7%) | 7.1% | +4 | +13 |
| SlipMPC | Corner speed | Phase I | 75%, 8.4 m/s (0.3%) | 65%, 8.4 m/s (1.7%) | 60%, 8.4 m/s (4.3%) | 1.6% | +3 | +3 |
| SlipMPC | All limits | Phase I | 70%, 10 m/s, harder braking (5.6%) | 12 m/s (10.2%) | 55%, 14 m/s (15.5%) | 7.8% | +4 | +13 |
| SlipMPC | All limits, never slower on a better road | Phase I | 10 m/s (6.4%) | 12 m/s (10.2%) | 50%, 14 m/s (12.9%) | 7.4% | +4 | +13 |
| SlipMPC | All limits, two plans only | 75%, 8.4 m/s (-1.3%) | fixed 75%, 8.4 m/s (-1.4%) | 65%, 14 m/s (14.0%) | 52%, 14 m/s (14.0%) | 6.3% | +3 | +10 |
| Residual | Nothing, best fixed plan | fixed 70%, 14 m/s (7.8%) | fixed 70%, 14 m/s (7.8%) | fixed 70%, 14 m/s (7.8%) | fixed 70%, 14 m/s (7.7%) | 7.8% | +4/+3/+3 | +18/+17/+21 |
| Residual | Top speed | Phase I | 14 m/s (11.7%) | 14 m/s (11.8%) | 14 m/s (11.8%) | 8.8% | +2/+3/+3 | +13/+13/+17 |
| Residual | Corner speed | Phase I | 80%, 8.4 m/s (1.6%) | 75%, 8.4 m/s (4.0%) | 65%, 8.4 m/s (5.2%) | 2.7% | +1/+4/+3 | +1/+3/+3 |
| Residual | All limits | 70%, 10 m/s (2.9%) | 14 m/s (11.7%) | 14 m/s (11.8%) | 14 m/s (11.8%) | 9.5% | +3/+4/+3 | +15/+17/+20 |
| Residual | All limits, never slower on a better road | 70%, 10 m/s (2.9%) | 14 m/s (11.7%) | 14 m/s (11.8%) | 14 m/s (11.8%) | 9.5% | +3/+4/+3 | +15/+17/+20 |
| Residual | All limits, two plans only | 70%, 10 m/s (2.9%) | fixed 70%, 10 m/s (2.8%) | 65%, 14 m/s (14.0%) | 52%, 14 m/s (14.0%) | 8.4% | +2/+3/+2 | +13/+16/+19 |

A single friction level may have one more failure of 100 in each set, for every seed. The fastest plan that passes:

| Friction | SlipMPC, all rules | Residual, all rules | SlipMPC, without P2-raw | Residual, without P2-raw |
| --- | --- | --- | --- | --- |
| 0.6 | Phase I | Phase I | Phase I | 70%, 10 m/s (2.9%) |
| 0.65 | 75%, 8.4 m/s (0.3%) | 80%, 8.4 m/s (1.6%) | 70%, 10 m/s, harder braking (5.6%) | fixed 70%, 14 m/s (7.8%) |
| 0.8 | 12 m/s (10.2%) | 65%, 8.4 m/s (1.7%) | 12 m/s (10.2%) | 65%, 14 m/s (14.0%) |
| 1.0 | 56%, 8.4 m/s (3.1%) | 65%, 8.4 m/s (5.2%) | 50%, 14 m/s (12.9%) | fixed 70%, 14 m/s (7.7%) |

*These plans do not add up to a strategy: a strategy may have 4 more failures over all four levels, not one at each.*

</details>

### Where the time comes from

Mean gain of the best strategies in points of lap time, taken apart: the higher top speed alone, the faster corners alone, what only both together bring, and braking and accelerating harder.

| | Strategy | Top speed | Corners | Only together | Harder braking | Gain |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | All rules, never slower on a better road | +3.2 | +0.2 | 0 | 0 | 3.4% |
| Residual | All rules, never slower on a better road | 0 | +2.7 | 0 | 0 | 2.7% |
| SlipMPC | All rules, any plans | +4.1 | +0.5 | 0 | +0.1 | 4.7% |
| Residual | All rules, any plans | +2.9 | +1.7 | +0.3 | 0 | 5.0% |
| SlipMPC | Without P2-raw, any plans | +7.1 | +0.4 | +0.2 | +0.1 | 7.8% |
| Residual | Without P2-raw, any plans | +10.4 | -0.8 | -0.1 | 0 | 9.5% |

- **A higher top speed is worth more than faster corners wherever it is allowed.** On its own, with the residual, 10 m/s saves 6.4% and 14 m/s 11.7% at any friction. The fastest safe corners save 1.6 / 4.0 / 5.1% at friction 0.65 / 0.8 / 1.0.
- **The top speed gains only on straights.** Of the time that faster corners save, about 85% is saved in the corners and the rest on the straights after them.
- **Harder braking and accelerating in proportion to the friction brings little.** At friction 0.65 it saves 0.4 to 0.9 points more, depending on the top speed. With 14 m/s at friction 0.8 it saves almost 3 points more, but P2-screened then has 1 to 6 more failures.
- **What caution costs.** Using 5 points less of the grip in corners costs 1.0 to 1.9% lap time. Phase I drives the corners of friction 0.6 on every road. With the residual that gives away the 1.6 / 4.0 / 5.1% above.

### How the gain depends on the safety limit

![Best gain against the number of additional failures one accepts, for a planner that knows the friction and for the best fixed plan](assets/phase2/step2a0_frontier.png)

**Knowing the friction is worth most while the limit is tight.** At the step 1 limit of 4 more failures, no fixed plan is faster than Phase I. Whoever accepts 14 more gets 6.4% from a fixed plan with the residual, and 7.2% from one that knows the friction and is never slower on a better road.

### A second look: validation tracks and pushes

**Validation tracks.** The strategies above whose plans were driven on all six tracks. The last two rows, 10 m/s on good roads alone, were added for comparison after the results were known ([step2a0_validation.py](../results/phase2/step2a0_validation.py)). Allowed are 6 more failures of 600 in each P2 set.

| | Strategy: plan at 0.6 / 0.65 / 0.8 / 1.0 | Gain, development | Gain, validation | More failures of 600, P2-screened | P2-raw | Passes |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | Phase I / Phase I / 12 m/s / 10 m/s | 4.1% | 4.5% | +2 | +8 | all but P2-raw |
| SlipMPC | Phase I / Phase I / 12 m/s / 50%, 10 m/s | 4.4% | 4.7% | +2 | +8 | all but P2-raw |
| SlipMPC | Phase I / 70%, 10 m/s, harder braking / 12 m/s / 56%, 8.4 m/s | 4.7% | 5.0% | +4 | +10 | all but P2-raw |
| SlipMPC | Phase I / Phase I / 10 m/s / 50%, 10 m/s | 3.4% | 3.7% | +0 | +3 | yes |
| Residual | Phase I / Phase I / 14 m/s / Phase I | 2.9% | 3.2% | -1/+1/+0 | +2/+4/+3 | yes |
| Residual | Phase I / 80%, 8.4 m/s / 75%, 8.4 m/s / 65%, 8.4 m/s | 2.7% | 2.6% | +1/+9/+5 | +1/+8/+5 | **no** (s1) |
| Residual | Phase I / 70%, 8.4 m/s / 70%, 14 m/s / 65%, 8.4 m/s | 5.0% | 4.9% | +0/+6/+4 | +4/+10/+8 | **no** (s0) |
| Residual | fixed 70%, 14 m/s on every road | 7.8% | 7.2% | -1/+5/-6 | +12/+17/+6 | **no** (s0) |
| Residual | Phase I / 14 m/s / 14 m/s / 14 m/s | 8.8% | 9.5% | +2/+5/+4 | +13/+18/+16 | all but P2-raw |
| Residual | 70%, 10 m/s / 14 m/s / 14 m/s / 14 m/s | 9.5% | 10.5% | -1/+4/-1 | +10/+17/+11 | all but P2-raw |
| SlipMPC | Phase I / Phase I / 10 m/s / 10 m/s | 3.2% | 3.5% | +0 | +3 | yes |
| Residual | Phase I / Phase I / 10 m/s / 10 m/s | 3.2% | 3.5% | -1/+0/+0 | +1/+3/+1 | yes |

- **SlipMPC's cautious strategy holds, its faster ones do not.** With 12 m/s at friction 0.8 there are 8 to 10 more P2-raw failures.
- **The residual's faster corners fail with one seed.** All six unsafe laps of s1 end at the exit of Monza's first corner, a chicane that ends to the left. The outer wall comes in at the exit, and from there a car on the line has only 11 to 13 cm of room. s1 runs 19 to 25 cm wide. Austin C9 is the same kind of place: a left-hand corner with 11 to 15 cm of room from its exit on.
- **At 14 m/s, s0 is not stable on a long straight.** On the first straight of Monza it loses the car in one of 72 laps and in three of 24 runs with flying laps on the fixed plan, and once with 70% of the grip and 14 m/s at friction 0.8.
- These tracks were used in step 1, so this is a second look, not a final test.

**Pushes while driving.** The best strategies whose plans were driven with the pushes of [step 1.5](phase2_step15.md), and 10 m/s on good roads alone in the last two rows. Moderate and strong pushes at the fixed places, against the same controller on the Phase I plan ([step2a0_pushes.py](../results/phase2/step2a0_pushes.py)):

| | Strategy: plan at 0.6 / 0.65 / 0.8 / 1.0 | Gain | Failed with the Phase I plan | More failures, points |
| --- | --- | --- | --- | --- |
| SlipMPC | Phase I / Phase I / 10 m/s / 50%, 10 m/s | 3.4% | 31% | +2.2 [1.4, 3.2] |
| Residual | Phase I / Phase I / 14 m/s / Phase I | 2.9% | 20 / 21 / 23% | +2.8 [2.0, 3.4] / +2.6 [1.9, 3.2] / +2.6 [2.0, 3.1] |
| Residual | Phase I / 80%, 8.4 m/s / 75%, 8.4 m/s / 65%, 8.4 m/s | 2.7% | 20 / 21 / 23% | +2.2 [1.7, 2.9] / +3.6 [2.9, 4.3] / +3.3 [2.3, 4.3] |
| Residual | fixed 70%, 14 m/s on every road | 7.8% | 20 / 21 / 23% | +8.2 [6.2, 10.2] / +7.5 [5.1, 9.8] / +5.8 [4.4, 7.3] |
| Residual | Phase I / 14 m/s / 14 m/s / 14 m/s | 8.8% | 20 / 21 / 23% | +8.4 [6.9, 10.0] / +8.0 [6.0, 9.9] / +7.5 [6.2, 8.7] |
| Residual | 70%, 10 m/s / 14 m/s / 14 m/s / 14 m/s | 9.5% | 20 / 21 / 23% | +9.8 [7.9, 11.8] / +9.4 [6.9, 11.8] / +8.0 [6.5, 9.5] |
| SlipMPC | Phase I / Phase I / 10 m/s / 10 m/s | 3.2% | 31% | +2.0 [1.3, 2.7] |
| Residual | Phase I / Phase I / 10 m/s / 10 m/s | 3.2% | 20 / 21 / 23% | +2.1 [1.5, 2.8] / +0.8 [0.2, 1.3] / +1.5 [0.8, 2.2] |

- **Every faster strategy recovers less often, also the one that is only faster in corners.** With the residual, faster corners cost 2.2 to 3.6 points for 2.7% lap time. 10 m/s on good roads alone is cheaper: 0.8 to 2.1 points for 3.2%. On every road it costs 5.5 to 6.8 points for 6.4%.
- **The costliest part is 75% of the grip at friction 0.8,** with 4.6 to 6.9 points more failures there. At the same friction, 10 m/s with the Phase I corners costs 2.8 to 4.4.
- The step 1 rules do not include pushes, so this does not change which strategies pass.

### Expectations

| | Result |
| --- | --- |
| K1 | **Not shown.** 80% of the grip fails at friction 0.8 and 1.0 with every controller family, and at 0.65 with SlipMPC. |
| K2 | **Shown on the development tracks, confirmed only for SlipMPC.** Strategies that are never slower on a better road gain 6.4 and 7.4% at friction 0.8 and 1.0 with SlipMPC and 4.0 and 5.2% with the residual, on average 3.4 and 2.7%. The best fixed plan gains 0. On the validation tracks SlipMPC's strategy gains 3.7% and passes, the residual's fails with s1. |
| K3 | **Shown for the residual.** For SlipMPC only at friction 1.0: at 0.8, even 12 m/s has only one more raw failure on the benchmark's own starts. With all 400 starts, 10 m/s costs 2 points or more at both levels for both. |
| K4 | **Partly.** SlipMPC does reach its limit, in 85 and 96% of the corner steps at 0.8 and 1.0. But it runs wide instead of slowing down; only at 1.0 does it fall 4% below the planned speed. |
| K5 | **Shown.** |

### Limits

- **Privileged information.** The planner is told the exact friction before the start. No real car has that. The numbers are the most that perfect knowledge brings *within the plans tested here*, not the most that is possible.
- **Constant friction.** One friction per run, the same for all four tires and the whole track.
- **The controllers stay as they are.** SlipMPC still plans with nominal friction and the policies were trained on slower plans. A controller made for the friction could do more.
- **Coarse steps.** Five shares of the grip and three top speeds. With 100 disturbed starts per friction level, one more failure is already one point.
- **Chosen after seeing.** The best strategy is picked from many cells, so its development numbers are optimistic. The validation run is a second look on tracks that step 1 has already used.

## Reproduce

```bash
uv run python -m pilot.oracle run cap --out results/phase2/step2a0             # the planned stages, in this order: later ones depend on earlier ones
uv run python -m pilot.oracle run both --out results/phase2/step2a0
uv run python -m pilot.oracle run fixed_cap --out results/phase2/step2a0
uv run python -m pilot.oracle run longitudinal --out results/phase2/step2a0
uv run python -m pilot.oracle run stints --out results/phase2/step2a0
PYTHONPATH=. uv run python results/phase2/step2a0_added.py                     # the added stages
PYTHONPATH=. uv run python results/phase2/step2a0_analysis.py                  # tables and figures
PYTHONPATH=. uv run python results/phase2/step2a0_slip_limit.py                # laps beyond SlipMPC's slip limit
PYTHONPATH=. uv run python results/phase2/step2a0_draws.py                     # table and figure of the runs with all 400 starts
PYTHONPATH=. uv run python results/phase2/step2a0_validation.py                # the strategies on the validation tracks
PYTHONPATH=. uv run python results/phase2/step2a0_pushes.py --only-compare     # the strategies with pushes while driving
uv run python results/phase2/check_step2_reports.py step2a0                    # do these tables say what the CSV files say?
```

The last scripts read saved runs. How to drive those again is described at the top of each script; the cells that were driven are listed in the `run.json` and `pushes.json` files. Families A, B and C reuse the step 1 runs. Tables: [step2a0_tables/](../results/phase2/step2a0_tables/).
