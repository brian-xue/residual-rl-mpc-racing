# Phase II, step 2C-1: does planning the steering anew every 50 ms catch the car?

**Answer: it catches more cars than asked for, but it also loses too many that would have been safe. The criterion is missed.** With the friction believed 0.05 too low or 0.05 too high, the new controller saves 108 and 112 of the 173 failed pushes (at least 94 were asked for) and loses 7 and 8 of the 134 safe neighbours (at most 6 were allowed).

- **To save a car, it need not know the friction exactly.** With an error of 0.05 the controller still saves 91 and 96% of the cars that it saves with the right friction. The plans of step 2C-0, driven to their end without looking again, kept 17 and 24%.
- **It saves nearly as many cars as the search that knew everything:** 108 to 115, against 115. So by the rule there is no room that would justify training a policy (4 points, 20 were asked for).
- **It is not harmless.** Of the 15 lost neighbours, 12 were driving a 12 or 14 m/s plan. With SlipMPC it also spoils 3 of 128 normal laps without any push. With the residual it never acts in a normal lap.
- **Residual at 10 m/s:** it saves 20 of 24 failed pushes with either error and loses 1 and 2 of 22 neighbours. **At 12 m/s:** 11 and 14 of 24, and 2 and 4 of 20.
- **It has to look again that often.** With a new plan only every 100 ms it is no better than the fixed rule. Planning takes about 6 of the 50 ms.
- **What follows, by the table fixed beforehand:** neither a recovery controller built on the tire curve nor a learned one, and Phase II is concluded with what it has. What that means is in the [third summary](phase2_decision_summary_3.md).

[Step 2C-0](phase2_step2c0.md) asked what limits recovery after a push that turns the car. A better steering command would have saved 117 of 173 drawn failures. But the search that found those commands knew the push, the friction and the rest of the run, and its plans lost about half of the cars again when the friction was wrong by 0.01. This step asks how much of that is left for a controller that knows none of it but looks at the car again every 50 ms. The same frozen cases of the four development tracks are driven again in the simulator. The plant, the actuator limits, the MPC and the policies stay as they are, nothing is trained, and Phase I stays the baseline.

Settings: [configs/phase2_step2c1.yaml](../configs/phase2_step2c1.yaml). Controller: [pilot/replan.py](../pilot/replan.py). Experiments and the rule: [results/phase2/step2c1_run.py](../results/phase2/step2c1_run.py). Tables: [results/phase2/step2c1_analysis.py](../results/phase2/step2c1_analysis.py). Frozen files and the cases used for choosing the design: [benchmarks/phase2_step2c1](../benchmarks/phase2_step2c1/).

## Protocol

Written before any of the 307 frozen cases was driven with the new controller.

**Question.** Can a controller that plans its steering anew every 50 ms with the tire curve save cars after yaw pushes, if the friction it believes in is wrong by up to 0.05?

### The controller

It is wrapped around SlipMPC or the residual controller, which keeps running with everything it remembers. The acceleration is always theirs.

- **When it acts.** From the instant at which the yaw rate differs by more than 1.64 rad/s from what the line asks for (speed times curvature), until the difference is below 0.5 rad/s and the sideslip below 0.15 rad. The first number is the first warning of step 2C-0, the others are those of its fixed rule. It is always armed and can act again at any time.
- **What it does.** In every control interval it looks for the best seven steering angles for the next 0.35 s. It tries about 750 sequences on a model of the car: the tire curve, the steering delay of 20 ms, the rate limit of 3.2 rad/s and the angle limit of 0.42 rad. Then it sends the first angle. The rest is only a starting point for the next plan. The cost is that of the search in step 2C-0, with the same weights.
- **What it knows.** The measured state of this instant, the line with its walls and planned speeds, its own past commands, the acceleration that the MPC plans, and the friction it is told to believe.
- **What it does not know.** That there is a push, when it comes, how strong it is and how long it lasts, the true friction, any later state, any logged command. The tests check this: two pushes that are the same up to some instant give the same commands, to the last bit, until the difference can be measured.

### Cases and comparisons

The [frozen cases](../benchmarks/phase2_step2c0/cases.csv) of step 2C-0: 173 failed yaw pushes on L1 and 134 safe neighbours, with 8.4, 10, 12 and 14 m/s, friction 0.6 to 1.0, SlipMPC and the three residual policies. Every run is first driven again without the new controller and has to end exactly as saved.

| Arm | Friction it believes in | Runs |
| --- | --- | --- |
| The controller as it is | | 0 saved and 0 lost, by definition |
| Fixed rule of step 2C-0, the setting that is best on these very cases | needs none | from step 2C-0: 72 saved, 17 lost |
| Search of step 2C-0 with steering alone, from 50 ms on (**privileged**) | the true one | from step 2C-0: 115 saved, only driven on the failed cases |
| **A new plan every 50 ms** | the true one, and wrong by ±0.02 and ±0.05 | 5 per case, then on to the end of the lap |
| A new plan only every 100 or 200 ms | the true one, and wrong by ±0.05 | 6 per case |
| No estimate at all | 0.6, 0.8 or 1.0 on every road | 3 per case |

*Saved* and *lost* mean the same as before. A failed push is saved if the car is safe by the rules of [step 1.5](phase2_step15.md) **and** back to normal within the 4 s that are watched: within 5 cm and 0.2 m/s of the undisturbed run for a second. A neighbour is lost if its run is no longer safe.

### Criterion

As [proposed](phase2_decision_summary_2.md#recommendation) before this step. With the friction believed 0.05 too low **and** with 0.05 too high, each on its own:

- at least **94 of the 173** failed pushes are saved, and
- at most **6 of the 134** safe neighbours are lost.

Nothing else decides the verdict.

### What is reported besides

- **Groups:** saved and lost by top speed, friction and controller, and for the residual at 10 and 12 m/s on their own. These groups are small, 24 failed pushes each. Intervals are 95% bootstrap intervals over the corners.
- **All failed pushes:** the drawn cases weighted by how many failed pushes they stand for.
- **To the end of the lap:** whether the saved cars and the neighbours finish it with the controller still armed.
- **Normal laps:** 256 laps on L1 without any push, with both errors. How often does it act, and does it do harm?
- **Computing time:** every control step of 39 drawn cases in one process on this computer (Apple M4). *In time* means that 99% of the steps take less than 50 ms. Computing time is not simulated as a delay, neither here nor for the MPC.
- **If the criterion is met: every push.** The drawn cases cannot say how many pushes fail in the end, because the safe ones are only neighbours of failed ones. So every yaw push and every side push with the residual at 10 and 12 m/s on L1 is driven with both errors (7,680 pushes) and compared with today's Phase I on the same places.

### What follows

| Result | Conclusion |
| --- | --- |
| Criterion met | A recovery controller built on the tire curve is worth developing further, before anything is trained |
| Criterion missed | It is not. The learned policy is the next candidate, as proposed, if there is room for it |
| The search saves at least 20 points more of the 173 than this controller with its worse error | There is room for a learned policy. The 20 points are the mark of step 2C-0, which had the fixed rule in this place |
| Less than 20 points | There is no room that would justify training |
| Criterion missed and no room | Neither. Phase II is concluded with what it has |
| Criterion met, and at 10 or 12 m/s no seed fails in more yaw pushes or more side pushes than the same seed of today's Phase I plus 1 point | That speed is back at today's robustness against pushes. It should be confirmed on the validation tracks, and then Phase II can be concluded |

The 1 point is the tolerance that this phase has used since step 1. None of this promotes a controller.

### Known before this was written

- **All results of step 2C-0,** with the fixed rule and the search on these very cases.
- **The design was chosen on other pushes:** 162 failed ones and 122 safe neighbours, drawn by the same rule with another seed, none of them a frozen case ([list](../benchmarks/phase2_step2c1/tuning_cases.csv)). Ten designs were compared, listed in the settings. The number of designs was not fixed beforehand.

  | Design | Saved of 162, friction −0.05 | friction +0.05 | Lost of 122, friction −0.05 | friction +0.05 |
  | --- | ---: | ---: | ---: | ---: |
  | first design, 0.5 s ahead | 98 | 93 | 3 | 3 |
  | two frictions, 0.05 below and above | 93 | 92 | 2 | 4 |
  | three frictions | 98 | 99 | 6 | 5 |
  | 0.7 s ahead | 90 | 85 | 7 | 7 |
  | **0.35 s ahead** | **98** | **103** | **2** | **0** |
  | five times the computing | 102 | 101 | 5 | 2 |
  | calmer before handing back | 101 | 92 | 4 | 4 |
  | 0.25 s ahead | 95 | 91 | 5 | 5 |
  | 0.3 s ahead | 100 | 93 | 10 | 6 |
  | 0.35 s ahead, three frictions | 93 | 95 | 4 | 6 |

- I took the one that looks 0.35 s ahead. If the frozen cases were like these, it would save about 105 to 110 of the 173 and lose about 2 of the 134. It is the best of ten on its own cases, so somewhat less is likely. I expect the criterion to be met.
- **The comparisons were tried there too.** On half of these cases, a new plan every 100 ms saved 34 and 24 of 89, every 200 ms 1 of 89, and it lost 35 and 37 of 53 safe ones. The first plan is made in the middle of the push and knows nothing of its second half. With one friction for every road on all of them, 0.6 saved 70 of 162 and lost 32 of 122, and 0.8 saved 87 and lost 5.
- **It acts in some normal laps.** With SlipMPC it takes over without any push in 6 of 64 laps, all of them on Austin at friction 0.6 and 0.65, where SlipMPC slides on its own. In 3 of the 128 runs (two errors each) the car then fails in a lap that SlipMPC finishes. I left the design as it was and count these as new failures. With the residual, no undisturbed run of step 2C-0 reaches the threshold.
- **Smoke tests** of all parts ran on twelve of the cases above and on the pushes at one corner (Austin C3), without the frozen ones. While the code was written, it was also tried on the ten failed pushes that step 2C-0 had used for its own smoke test. It saved 8, 8 and 9 of them.

### Limits that are known beforehand

- The model in the planner is the simulator's own. Only the friction is wrong, not the mass, the inertia or the shape of the tire curve.
- Measurements are exact, and the friction is constant within a run.
- The belief about the friction is there from the first moment. Where it comes from is not part of this step. In step 2C-0 a skid showed the friction to within about 0.05, but only from 0.15 s on, when the push was over.
- Development tracks only. The cases for choosing the design come from the same 20 corners, so the frozen cases are new pushes, but not new places.

### Cost and stopping

About 4,300 runs for the drawn cases, up to 1,500 laps to the end, 512 normal laps and, if the criterion is met, up to 15,360 runs for every push. That is about 20 to 25 minutes on eight processes. The controller, its settings, the rule and the runner are frozen by their hashes before the first drawn case. Nothing is changed or driven again with other settings after that.

```bash
PYTHONPATH=. uv run python results/phase2/step2c1_run.py cases
```

The other parts are `tuning` and `freeze` (before), `laps`, `seconds`, `examples` and `every`, and then:

```bash
PYTHONPATH=. uv run python results/phase2/step2c1_analysis.py
```

## Results

Every case was driven once in every new arm, with the frozen controller. Without it, every run ended exactly as saved.

### The criterion: missed

| Friction believed | Saved, at least 94 | Lost, at most 6 | Met |
| --- | ---: | ---: | --- |
| 0.05 too low | 108 of 173 | 7 of 134 | no |
| 0.05 too high | 112 of 173 | 8 of 134 | no |

The saved cars are far above their mark. The lost ones are one and two cars above theirs, and both had to hold. With the friction right, or wrong by 0.02, the controller loses 1 to 4 neighbours, but the criterion asked for 0.05.

I had expected the criterion to be met. On the pushes that I used to choose the design, this one lost 2 and 0 of 122 safe cars. It was the best of ten there, and that made it look safer than it is.

![Saved and lost cars for every arm. New plans every 50 ms save 108 to 115 of 173 failed pushes, above the mark of 94, and lose 1 to 8 of 134 safe neighbours, with an error of 0.05 more than the 6 that were allowed](assets/phase2/step2c1_cases.png)

| Arm | Saved of 173 | Of all failed yaw pushes on L1 | Lost of 134 |
| --- | ---: | ---: | ---: |
| Fixed rule of step 2C-0 | 72 (42% [33, 50]) | 27% [21, 33] | 17 |
| Search of step 2C-0 (privileged) | 115 (66% [60, 74]) | 53% [44, 61] | not driven |
| **New plan every 50 ms, friction 0.05 too low** | 108 (62% [54, 71]) | 48% [40, 55] | **7** |
| New plan every 50 ms, friction 0.02 too low | 115 (66% [59, 74]) | 52% [44, 59] | 1 |
| New plan every 50 ms, friction right | 115 (66% [60, 74]) | 52% [45, 60] | 4 |
| New plan every 50 ms, friction 0.02 too high | 111 (64% [57, 71]) | 51% [43, 59] | 2 |
| **New plan every 50 ms, friction 0.05 too high** | 112 (65% [58, 72]) | 50% [43, 59] | **8** |
| Every 100 ms, friction 0.05 too low | 70 (40% [33, 48]) | 19% [15, 23] | 12 |
| Every 100 ms, friction right | 72 (42% [34, 50]) | 22% [17, 28] | 14 |
| Every 100 ms, friction 0.05 too high | 63 (36% [29, 44]) | 19% [14, 24] | 21 |
| Every 200 ms, friction 0.05 too low | 10 (6% [2, 11]) | 1% [0, 2] | 108 |
| Every 200 ms, friction right | 5 (3% [1, 6]) | 0% [0, 1] | 110 |
| Every 200 ms, friction 0.05 too high | 6 (3% [1, 7]) | 1% [0, 1] | 107 |
| No estimate, always 0.6 | 78 (45% [37, 53]) | 40% [31, 48] | 32 |
| No estimate, always 0.8 | 93 (54% [45, 62]) | 35% [29, 41] | 8 |
| No estimate, always 1.0 | 88 (51% [44, 58]) | 28% [23, 33] | 12 |

The third column weighs the drawn cases by the number of failed pushes that they stand for. It is lower because about three quarters of all failed pushes happen at friction 0.6 and 0.65, and as many at 12 and 14 m/s, where fewer cars are saved.

### By top speed, friction and controller

New plans every 50 ms, with the friction 0.05 too low, right, and 0.05 too high. In between, the fixed rule and the search for comparison.

| | Failed pushes | Saved: rule | −0.05 | right | +0.05 | search | Safe neighbours | Lost: rule | −0.05 | right | +0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8.4 m/s | 33 | 19 | 26 | 27 | 26 | 27 | 33 | 0 | 0 | 0 | 0 |
| 10 m/s | 44 | 24 | 34 | 36 | 35 | 34 | 37 | 5 | 1 | 0 | 2 |
| 12 m/s | 48 | 14 | 22 | 26 | 27 | 29 | 35 | 5 | 2 | 3 | 4 |
| 14 m/s | 48 | 15 | 26 | 26 | 24 | 25 | 29 | 7 | 4 | 1 | 2 |
| Friction 0.6 | 48 | 7 | 20 | 25 | 21 | 20 | 24 | 4 | 3 | 0 | 1 |
| Friction 0.65 | 48 | 14 | 25 | 26 | 27 | 26 | 37 | 4 | 2 | 2 | 2 |
| Friction 0.8 | 45 | 29 | 33 | 34 | 34 | 39 | 41 | 5 | 1 | 1 | 2 |
| Friction 1.0 | 32 | 22 | 30 | 30 | 30 | 30 | 32 | 4 | 1 | 1 | 3 |
| SlipMPC | 83 | 30 | 50 | 54 | 52 | 52 | 58 | 7 | 2 | 0 | 1 |
| Residual, all three | 90 | 42 | 58 | 61 | 60 | 63 | 76 | 10 | 5 | 4 | 7 |
| Residual s0 | 43 | 27 | 35 | 34 | 34 | 36 | 36 | 3 | 1 | 2 | 5 |
| Residual s1 | 30 | 10 | 16 | 19 | 19 | 19 | 27 | 5 | 4 | 1 | 2 |
| Residual s2 | 17 | 5 | 7 | 8 | 7 | 8 | 13 | 2 | 0 | 1 | 0 |

- **Speed:** about 80% of the failed pushes are saved at 8.4 and 10 m/s, and about half at 12 and 14 m/s. No neighbour is lost at 8.4 m/s, at any error.
- **Friction:** nearly every car is saved on a dry road (30 of 32), and 42 to 56% at 0.6 and 0.65.
- **Controller:** it saves SlipMPC and the residual about equally often, but it loses more neighbours of the residual.

### The residual at 10 and 12 m/s

| | Failed pushes | Saved: rule | −0.05 | right | +0.05 | search | Safe neighbours | Lost: rule | −0.05 | right | +0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual, 8.4 m/s | 18 | 10 | 12 | 13 | 12 | 13 | 18 | 0 | 0 | 0 | 0 |
| **Residual, 10 m/s** | 24 | 15 | **20** | **21** | **20** | 21 | 22 | 2 | **1** | **0** | **2** |
| **Residual, 12 m/s** | 24 | 8 | **11** | **12** | **14** | 15 | 20 | 3 | **2** | **3** | **4** |
| Residual, 14 m/s | 24 | 9 | 15 | 15 | 14 | 14 | 16 | 5 | 2 | 1 | 1 |
| SlipMPC, 8.4 m/s | 15 | 9 | 14 | 14 | 14 | 14 | 15 | 0 | 0 | 0 | 0 |
| SlipMPC, 10 m/s | 20 | 9 | 14 | 15 | 15 | 13 | 15 | 3 | 0 | 0 | 0 |
| SlipMPC, 12 m/s | 24 | 6 | 11 | 14 | 13 | 14 | 15 | 2 | 0 | 0 | 0 |
| SlipMPC, 14 m/s | 24 | 6 | 11 | 11 | 10 | 11 | 13 | 2 | 2 | 0 | 1 |

- **At 10 m/s it does well.** It saves 20 or 21 of 24, nearly what the search found, and loses no more neighbours than the fixed rule.
- **At 12 m/s it does not.** It saves about half and loses 2 to 4 of 20 neighbours, like the fixed rule.

What would this mean for all yaw pushes of the residual on L1? They were not driven, so this is a **projection, made after the results**. It takes the saved share, weighted by friction, for the pushes that fail now, and the lost share of the neighbours for all that are safe now.

| | Fail now | Saved and lost share, friction −0.05 | friction +0.05 | Projected, friction −0.05 | friction +0.05 | The same for the fixed rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 m/s | 31% | 78% and 5% | 76% and 9% | 10% [2, 19] | 14% [4, 25] | 24%, driven 21% |
| 12 m/s | 54% | 26% and 10% | 42% and 20% | 44% [35, 54] | 41% [28, 54] | 51%, driven 46% |

Today's Phase I fails in 23% of these pushes. At 10 m/s the new controller might get below that, but one of the two intervals reaches beyond it. At 12 m/s it would stay far above. The projection is probably a little too high, because the neighbours are closer to failing than other safe pushes. For the fixed rule, which has driven every push, it is about 3 and 5 points too high.

### Why it works: it looks again

| | Saved with the right friction | Still saved, friction −0.05 | −0.02 | +0.02 | +0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A new plan every 50 ms | 115 | 91% | 96% | 94% | 96% |
| The plans of step 2C-0, driven to their end | 92 | 17% | 23% | 45% | 24% |

- **Looking again makes up for a wrong friction,** as far as saving cars goes. That was the open question of this step.
- **Every 100 ms is too seldom.** It saves no more than the fixed rule. Every 200 ms, it loses nearly every car, even 107 to 110 of the 134 that were safe. The reason is probably the first plan. It is made 50 ms after the push begins and knows nothing of the 50 ms of push that are still to come.
- **A rough idea of the friction is still needed.** With one fixed value for every road it saves 78 to 93 cars and loses 8 to 32.

### New failures

**Neighbours.** With an error of 0.05, 7 and 8 are lost:

| How the lost neighbours end | −0.05 | −0.02 | right | +0.02 | +0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spin | 3 | 0 | 2 | 1 | 4 |
| Wall | 3 | 0 | 1 | 1 | 2 |
| MPC without a solution | 1 | 1 | 1 | 0 | 2 |

It is not always the same cars. Over the five errors 17 different neighbours are lost, 14 of them with one error only. Two things put the numbers in perspective. Neither changes the verdict.

- **The limit was strict.** Tiny random changes of the steering (0.02 rad for 0.2 s) in step 2C-0 lost 1 to 19 of these neighbours, 9.6 on average, and stayed within 6 in only 4 of 16 tries. *I had seen this number before the protocol was frozen, and it is missing in the list "Known before this was written". It belongs there.* It does not clear the controller, though: 10 of its 17 lost neighbours are never lost by the random changes.
- **Three of the 15 losses are about the MPC.** One at −0.05 and two at +0.05 count as failed because the MPC had no solution at a single instant, while the new controller was steering. These cars drove on and were back to normal in time. The rules of this phase count such a run as failed, so it counts here as well. Without the three, each error would have lost exactly 6, and the criterion would have been met. That shows how narrow the result is, but the definition of a failed run was fixed long before this step.

**To the end of the lap.** The controller stays armed, and nearly all cars finish:

| Still driving after 4 s, and finish the lap | −0.05 | −0.02 | right | +0.02 | +0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved cars | 107 of 108 | 114 of 115 | 114 of 115 | 109 of 111 | 111 of 112 |
| Neighbours that are still safe | 126 of 127 | 132 of 133 | 129 of 130 | 131 of 132 | 125 of 126 |

The exceptions are three cases, all SlipMPC on Austin at friction 0.6. One of them is a neighbour that finishes its lap without the new controller. The criterion only looks at the first 4 s and does not count it.

**Normal laps, without any push:**

| | Laps | It acts in | Failed without → with it | New failures | Rescued |
| --- | ---: | ---: | ---: | ---: | ---: |
| SlipMPC, 0.05 too low | 64 | 6 | 2 → 4 | 2 | 0 |
| SlipMPC, 0.05 too high | 64 | 6 | 2 → 3 | 1 | 0 |
| Residual, 0.05 too low | 192 | 0 | 0 → 0 | 0 | 0 |
| Residual, 0.05 too high | 192 | 0 | 0 → 0 | 0 | 0 |

With SlipMPC it acts only on Austin at friction 0.6 and 0.65, where the car slides without a push. There 3 of 12 runs newly fail and none is rescued.

### What is left

| How the failed pushes end that it does not save | −0.05 | −0.02 | right | +0.02 | +0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spin | 39 | 33 | 36 | 33 | 34 |
| Wall | 21 | 20 | 18 | 24 | 23 |
| Safe, but not back to normal | 2 | 3 | 2 | 2 | 3 |
| MPC without a solution | 1 | 1 | 1 | 3 | 0 |
| Off the track | 1 | 1 | 0 | 0 | 1 |
| Far from the line | 1 | 0 | 1 | 0 | 0 |

Push by push against the two comparisons:

| Friction believed, compared with | Both save it | Only this controller | Only the other | Neither |
| --- | ---: | ---: | ---: | ---: |
| 0.05 too low, against the fixed rule | 70 | 38 | 2 | 63 |
| Right, against the fixed rule | 70 | 45 | 2 | 56 |
| 0.05 too high, against the fixed rule | 70 | 42 | 2 | 59 |
| 0.05 too low, against the search | 99 | 9 | 16 | 49 |
| Right, against the search | 107 | 8 | 8 | 50 |
| 0.05 too high, against the search | 105 | 7 | 10 | 51 |

**The room for a learned policy, by the rule:** the search saves 115 and the new controller with its worse error 108. That is 7 cars or 4 points, and 20 points were asked for. A more generous count, made after the results, says the same. All steering commands of step 2C-0 and of this step together, each with its best try, save 128 of the 173. Even that is only 12 points more than this controller with its worse error.

### Computing time

| | Steps | Median | 95% within | 99% within | Largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole control step while it plans | 601 | 7.6 ms | 13.9 ms | 24.8 ms | 33.1 ms |
| Planning alone | 601 | 6.2 ms | 6.6 ms | 6.8 ms | 7.0 ms |
| Whole control step otherwise | 2,359 | 0.9 ms | 1.1 ms | 2.1 ms | 26.6 ms |

It is in time. All steps stay below 50 ms, on one core of an Apple M4. The long ones come from the controller underneath, not from the planner.

### Three examples

![Three pushes with the residual. In the first two the old controller ends with the wheels turned and the car is lost, while the new one turns them back in time and the car returns to its path. In the third the car spins within 0.35 s with either](assets/phase2/step2c1_examples.png)

The first drawn case, by its number, that is saved with both errors at 10 and at 12 m/s, and the first at 12 m/s that is saved with neither. The grey stripe is the push. In the first two, the old controller ends with the wheels turned by about 0.35 rad, and the car is lost. The new one brings them back in time. In the middle one, with the friction believed too low, it steers to the limit on both sides before the car is calm. In the third, the wheels reach their limit and the car spins all the same.

### Every push: not driven

This part was only to be driven if the criterion was met. So there is no measured number for all yaw pushes, and none at all for side pushes.

## What this does not show

- **The limits named beforehand still hold:** the planner knows the car exactly except for its friction, measurements are exact, and the friction is constant.
- **Where the friction comes from is open.** The controller got it from the first moment. It starts to steer 50 ms after the push begins (in 1,515 of 1,535 runs), and in step 2C-0 a skid showed the friction to within about 0.05 only from 0.15 s on. So the estimate would have to exist before the push.
- **7 and 8 of 134 is not the rate for all safe pushes.** The neighbours are the safe pushes closest to a failed one. The fixed rule lost 13% of them, but 7% of all safe yaw pushes.
- **One and two cars are little.** 8 of 134 are 6%, with a 95% interval from 3 to 11%, and the limit is 4.5%. So the sample cannot tell on which side of the limit the true share lies. The rule asked for the count, and the count is too high.
- **Side pushes and disturbed starts** have not been tried with this controller.
- **These cases are used up.** I have looked at every lost car, so a changed controller would need new ones.

## Reproduce

The runs, about 20 minutes on eight processes:

```bash
PYTHONPATH=. uv run python results/phase2/step2c1_run.py cases && PYTHONPATH=. uv run python results/phase2/step2c1_run.py laps && PYTHONPATH=. uv run python results/phase2/step2c1_run.py seconds && PYTHONPATH=. uv run python results/phase2/step2c1_run.py examples
```

The tables and figures from the saved data, and what was added after the results (marked as such above):

```bash
PYTHONPATH=. uv run python results/phase2/step2c1_analysis.py && PYTHONPATH=. uv run python results/phase2/step2c1_after.py
```

The tests, and a check of every table row on this page against the data:

```bash
uv run python -m unittest discover -s tests -p "test_phase2_step2c1.py" && uv run python results/phase2/check_step2_reports.py step2c1
```
