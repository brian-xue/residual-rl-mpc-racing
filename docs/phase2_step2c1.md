# Phase II, step 2C-1: does planning the steering anew every 50 ms catch the car?

**Status: protocol only.** The controller, its settings and the rule are frozen. None of the frozen cases has been driven with it yet.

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
