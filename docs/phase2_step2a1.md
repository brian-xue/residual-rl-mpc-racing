# Phase II, step 2A-1: can the car tell the friction from ordinary driving?

[Step 2A-0](phase2_step2a0.md) gives the planner the true friction. This step asks whether the car could find it out by itself, early and safely enough to use it. Everything is computed on recorded laps. No estimator drives a car here, so nothing below shows how a planner that uses one would behave.

## Result

**The car can find out the friction by itself, and safely, but not always in time.** All numbers are for the best estimator, *lap, tires*. It compares the car's motion with what each friction would explain and adds up the evidence of the whole lap.

- **Safe.** On slippery roads the planner would have assumed too much grip in one step of 410,000, over exact signals, small measurement noise and tires 5% off.
- **Quick on a very good road, slow on a good one.** Friction 1.0 is recognized after 4 to 6 s in the median. Friction 0.8 takes 8 s with exact signals and 16 to 22 s with small noise. The limit was 10 s, so no estimator meets all criteria.
- **Friction only shows when the tires work hard.** Braking and accelerating in corners take 36% of the time and give 86% of the information. An estimate from the last second hardly ever recognizes friction 0.8.
- **Learning adds nothing here.** A regression, a classifier and a small network on the last second all do worse.
- **Most of the step 2A-0 gain would survive.** By calculation, about two thirds of it in the first lap and more than 90% in later laps. That is roughly 2 and 3% lap time. A yes/no answer, "at least 0.75", does almost as well as the number, if it uses the whole lap too.

## Protocol

Written after a trial of the code on 30 laps and before the full data were collected.

**Data.** 1440 laps ([step2a1_data.py](../results/phase2/step2a1_data.py)): four development tracks, three starts, SlipMPC and the three residual seeds, the fixed plans with 8.4, 10 and 14 m/s top speed (corner cap of Phase I). Ten friction levels: the four of the benchmark, and 0.55, 0.625, 0.7, 0.75, 0.875 and 0.95, which are never used to fit anything. An estimator that has only learned to tell four labels apart fails on those.

**What an estimator may see.** What a controller has at a control instant: speed, yaw rate, sideslip, steering angle, errors to the line, the plan and the curvature ahead, and the commands sent so far. Only up to the present step.

**What it must not see, and how that is excluded**

| Possible leak | Handling |
| --- | --- |
| True friction, tire forces, simulator settings, file names | not in the recorded columns |
| Track identity | no map position; judged on tracks that were not used for fitting |
| A plan that depends on the friction | fixed plans only |
| Later measurements | windows look back only; checked by replacing everything after a step with garbage |
| Start of a lap | the simulator computes the starting state with the true friction, so the first second is never used, not even inside a window; checked the same way |
| Neighboring samples of one lap in training and test | split by whole tracks, never by rows |

**Splits.** Leave one development track out. Thresholds and safety margins come from training tracks that the fitted model has not seen. The estimators that come out of this are then fitted on all four tracks and scored once on 240 laps from the six validation tracks. Those tracks were used in step 1, but not for anything about friction.

**Estimators** ([step2a1_estimators.py](../results/phase2/step2a1_estimators.py))

| Name | Uses | Idea |
| --- | --- | --- |
| constant | nothing | the mean of the training laps: what an error has to be compared with |
| innovation | last second | ridge regression on how far the car departs from linear tires, as SlipMPC's model assumes |
| window | last second | physics: the friction whose tire curve explains the motion best, with its uncertainty |
| lap | the lap so far | the same, with all evidence added up. Valid only if the friction is constant |
| lap, tires | the lap so far | the same, but front and rear tire stiffness are uncertain too (5%, one sigma) and estimated along with the friction |
| classifier | last second | logistic regression: high grip (0.8 and more), or not sure |
| network | last second | 2 × 32 network with a mean and a 1% quantile |

The three learned ones are fitted once, on laps with small measurement noise and with tires up to 10% softer or stiffer than they assume. Fitted on exact laps they would rely on details that only hold in this simulator.

**Objectives.** A: the friction as a number. B: is the grip high enough for a faster plan (at least 0.8 against at most 0.65)? The answer may be "not sure". C: a lower bound that is rarely too high.

**What the planner would use.** The lower bound, but never less than 0.6, which the Phase I plan assumes anyway, and never more than 1.0, the friction in SlipMPC's model. A step counts as *dangerous* if this value is more than 0.05 above the truth.

**Criteria.** On the Phase I plan, on tracks not used for fitting, all four controllers together:

1. *Screening rule of the plan:* fewer than 1% dangerous steps at 0.60, and at 0.65. The denominator is every step after the first second, because the planner uses a value at every step.
2. *No long errors:* at both levels, a dangerous period of more than 0.25 s in at most 1% of the laps.
3. *High grip gets used:* at 0.80, and at 1.00, the planner may assume at least 0.75 in at least half of the steps. An estimator that always abstains passes 1 and 2 and fails here.
4. *Early enough:* at 0.80, and at 1.00, the median lap gets there within 10 s, and at least 90% of the laps get there at all.
5. *Not only in a perfect simulator:* 1 to 4 also hold with small measurement noise and with tires 5% softer or stiffer than assumed.

**How sure the physics-based estimators may be.** They are never surer of one step than 0.02 rad/s and 0.01 rad, even without noise, because no model of a car is perfect. This sets how fast they learn. A run with a quarter of that is reported for comparison and does not count for the criteria.

**Measurement noise** is added to the recorded signals only. The simulator has none, and without it a difference in the tenth digit would identify the friction. "Low" is 0.005 rad/s for the yaw rate, 0.005 rad for the sideslip and 0.02 m/s for the speed; "medium" is 0.02, 0.02 and 0.05. These are assumptions, not measurements of a real car.

**Expectations**

| | Expectation | Counts as shown if |
| --- | --- | --- |
| I1 | Ordinary laps on the Phase I plan are enough to tell high grip from low grip | one estimator meets criteria 1 to 4 on exact data |
| I2 | Its reliability depends on how well the tires are known | the estimator that trusts the tire stiffness fails criterion 5, the one that does not passes it |
| I3 | One second of driving is not enough, evidence has to be added up over the lap | *window* fails criterion 3 or 4 where *lap* passes |
| I4 | A higher top speed does not make the friction easier to see, because the corners stay the same | time to a useful estimate changes by less than 20% from 8.4 to 14 m/s |

I1 to I3 are not blind guesses: the 30 trial laps (three development tracks, Phase I plan, start 0) already pointed that way. They are part of the full data as well. The trial also led to one correction before the full data were used: the uncertainty of a prediction now includes the noise of the state it starts from. Without that, the lower bound briefly jumped too high in the first corner. With it, the trial laps meet criteria 1 and 2 in every case, but need more than 10 s at friction 0.8.

**Cost.** 1440 laps take about 15 minutes with 8 workers, the estimators about 5.

## Results

### Which estimators meet the criteria

Development tracks, Phase I plan, 48 laps per friction level, each judged on a track it was not fitted on. Values at friction 0.8 / 1.0.

| Estimator | Steps in which the planner may assume at least 0.75, exact signals | Median time until then, exact signals | Criteria 1 to 4, exact signals | Criteria 1 to 4, small noise and other tires |
| --- | --- | --- | --- | --- |
| constant | 0 / 0 | never / never | fails 3, 4 | fails 3, 4 |
| innovation | 0 / 7.0% | never / 6.2 s | fails 3, 4 | fails 2, 3, 4 |
| window | 2.8% / 52% | 19 s / 3.9 s | fails 3, 4 | fails 3, 4 |
| classifier | 18% / 43% | 6.6 s / 4.1 s | fails 3 | fails 2, 3 |
| network | 0 / 0 | never / never | fails 3, 4 | fails 3, 4 |
| lap | 88% / 94% | 7.0 s / 3.9 s | all met | fails 3, 4 |
| lap, tires | 87% / 94% | 7.6 s / 4.3 s | all met | fails 4 |

- **Safe is easy, useful is hard.** With exact signals no estimator has a single dangerous step at 0.60 or 0.65. With small noise and other tires all of them stay below the 1% limit (at most 0.43%).
- **Adding up the evidence is what makes it work.** *Window* and *lap* use the same physics. One second is often enough at friction 1.0, but hardly ever at 0.8. The lap so far is enough for both.
- **Learning adds nothing here.** Most seconds of a lap contain no information about the friction, and no regression can find it there. The ridge regression and the network are off by 0.07–0.09 at friction 0.60 and 0.65, a constant by 0.12–0.17.
- **The one-second classifier makes short mistakes.** Its average is far below the limit. But with small noise and other tires it says "high grip" at least once in 8 to 45 of the 48 laps at 0.60 or 0.65, for up to 0.55 s. In braking zones this is about twice as frequent as on average. With exact signals it never happens.

### The best estimator in more detail

*Lap, tires*. Values at friction 0.60 / 0.65 or 0.8 / 1.0.

| Signals | Dangerous steps, 0.60 / 0.65 | Longest dangerous period | May assume at least 0.75, 0.8 / 1.0 | Median time, 0.8 / 1.0 | 90% of the laps within, 0.8 / 1.0 |
| --- | --- | --- | --- | --- | --- |
| Exact | 0 / 0 | 0 s | 87% / 94% | 7.6 s / 4.3 s | 13 s / 6.6 s |
| Small noise | 0 / 0 | 0 s | 65% / 90% | 20 s / 5.9 s | 28 s / 10 s |
| Small noise, tires 5% softer | < 0.01% / 0 | 0.05 s | 61% / 90% | 22 s / 6.0 s | 31 s / 11 s |
| Small noise, tires 5% stiffer | 0 / 0 | 0 s | 67% / 91% | 16 s / 5.8 s | 26 s / 9.3 s |
| Medium noise (not required) | 2.2% / 0.12% | 54.8 s | 51% / 71% | 25 s / 13 s | 43 s / 25 s |

![Friction the planner may assume over the first 200 m of a lap, for four true frictions, with exact signals and with tires 5% off](assets/phase2/step2a1_first_metres.png)

*Residual seed 2 on Spielberg, first start; dotted lines are the truth. The value rises in steps, one per hard corner.*

- **Safe:** one dangerous step in all required cases together, of 410,000.
- **Too late at 0.8:** 16–22 s instead of 10 s as soon as there is noise. The time depends on when the first hard corners come: from 8 s to 33 s, depending on track and start.
- **Friction 1.0 is recognized in time in every required case.** More grip above 0.8 is easier to tell from poor grip, although the value itself is less certain.
- **It must know its own uncertainty.** With medium noise, one of the 48 laps at 0.60 gets a wrong value (0.69) in the first tight corner and trusts it too much. Added-up evidence does not forget, so the value stays for the rest of the lap (55 s). A car with such noise needs a proper state filter first.

### How good is the number itself?

Mean absolute error of the friction estimate with small noise. The levels in *italics* were never used for fitting.

| | *0.55* | 0.60 | *0.625* | 0.65 | *0.70* | *0.75* | 0.80 | *0.875* | *0.95* | 1.00 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant | 0.215 | 0.165 | 0.140 | 0.115 | 0.065 | 0.015 | 0.035 | 0.110 | 0.185 | 0.235 |
| innovation | 0.134 | 0.091 | 0.083 | 0.076 | 0.060 | 0.038 | 0.036 | 0.061 | 0.109 | 0.148 |
| network | 0.117 | 0.090 | 0.082 | 0.076 | 0.062 | 0.043 | 0.043 | 0.064 | 0.109 | 0.154 |
| window | 0.013 | 0.014 | 0.015 | 0.016 | 0.034 | 0.061 | 0.123 | 0.233 | 0.479 | 0.501 |
| lap | 0.010 | 0.006 | 0.007 | 0.008 | 0.012 | 0.018 | 0.025 | 0.037 | 0.054 | 0.062 |
| lap, tires | 0.012 | 0.009 | 0.007 | 0.006 | 0.014 | 0.030 | 0.048 | 0.082 | 0.124 | 0.094 |

- *Window*, *lap* and *lap, tires* give a number only when they are sure enough (standard deviation at most 0.05). *Window* does so in 57% of the steps at 0.60, 30% at 0.80 and 1% at 1.0; with small noise in 31%, 0.1% and almost never.
- The physics-based ones are as good between the grid levels as on them. Nothing has just learned four labels. With exact signals *lap* and *lap, tires* are within 0.013 at every level.
- **On a grippy road the number is too high, the lower bound is not.** With noise, *lap, tires* overestimates by 0.05–0.12 at friction 0.8 to 1.0, because many higher frictions explain the motion equally well. A planner has to use the lower bound.

### Why friction is hard to see

The tires react to a small slip angle in the same way on every surface. Friction only decides where the force stops growing. So it shows only when a tire is used hard.

| Share of the peak force in use | Force below that of a linear tire | Force changes by, if the friction is 10% different | An error of the tire stiffness that looks the same |
| --- | --- | --- | --- |
| 30% | 3% | 0.7% | 0.7% |
| 50% | 10% | 1.9% | 2.3% |
| 80% | 29% | 5.2% | 11% |

- **More grip hides itself.** On the Phase I plan the rear tires reach 93% of their peak at friction 0.6, but only 74% at 0.8 and 62% at 1.0. Half of the time they stay below 50, 42 and 34%.
- **Steady cornering says little.** In a steady corner at the plan's limit, with small noise, telling a friction from one that is 0.05 higher takes 9 s at 0.6, one minute at 0.8 and four minutes at 1.0.
- **Braking helps.** It uses part of the grip, so the side force reacts more. With 0.1 rad of slip at friction 0.6, 10% more friction changes the rear side force by 4% when coasting and by 10% when braking at 4 m/s².
- **So does turning in or out.** At the same lateral acceleration it tells about twice as much per second as a steady corner, because one axle works harder than the other.

**Which parts of a lap tell the most** (Phase I plan, share of the friction information of a lap)

| Where | Share of the time | Share of the information |
| --- | --- | --- |
| Braking in a corner | 17% | 45% |
| Accelerating in a corner | 19% | 41% |
| Steady cornering | 24% | 13% |
| Straights, braking on straights | 39% | 0.1% |

The corners for which the car has to slow down by more than 3 m/s give 68% of the information in 30% of the time. The three best corners of a lap give 36–45%, and 80% on Spielberg, which has only six. Fast bends that need little braking say next to nothing.

**How soon could the friction be known to ±0.05?** The best that comparing predictions from one control step to the next allows, with small noise and the tire stiffness known to 5%, median lap:

| True friction | 8.4 m/s | 10 m/s | 14 m/s |
| --- | --- | --- | --- |
| 0.60 | 11 s, 86 m | 10 s, 86 m | 8 s, 86 m |
| 0.65 | 15 s, 112 m | 11 s, 91 m | 10 s, 89 m |
| 0.80 | 50 s, 366 m | 38 s, 294 m | 32 s, 271 m |
| 1.00 | not within a lap | not within a lap | not within a lap |

Telling 0.8 from 0.65 needs less than that, which is why *lap, tires* gets there in 16–22 s.

### How much has to be remembered?

Share of the steps in which *lap, tires* allows at least 0.75, at friction 0.8 / 1.0, if it forgets everything older than the given time (first start only):

| | 1 s | 5 s | 10 s | 20 s | 40 s | never |
| --- | --- | --- | --- | --- | --- | --- |
| Exact | 1 / 39% | 45 / 82% | 75 / 92% | 84 / 92% | 84 / 92% | 84 / 92% |
| Small noise | 0 / 6% | 4 / 63% | 13 / 84% | 44 / 87% | 60 / 87% | 61 / 87% |

There were no dangerous steps at 0.60 and 0.65 in any of these cases, except for 0.01% with a memory of one second. The information comes in short bursts and has to be kept through the straights. **An estimator that forgets within 10 s, to notice a wet patch for example, hardly ever recognizes friction 0.8 from ordinary driving.** Recognizing 1.0 still works.

### Does it carry over?

- **Tracks and controllers:** with exact signals and friction 0.8, 6.3–8.1 s on the four tracks and 6.9–7.8 s for the four controllers. No dangerous step on any of them.
- **Faster plans:** at 14 m/s it takes 5.0 s instead of 7.6 s at friction 0.8 and 3.2 s instead of 4.3 s at 1.0. In meters the difference is small, 48 against 57 m and 35 against 33 m. The car gets to the same corners sooner. With small noise it still takes 12–17 s.
- **The tires work harder on average, but not at the peak.** At 14 m/s the harder working axle is above half of its peak force for 87 / 85 / 64 / 25% of the time (friction 0.6 / 0.65 / 0.8 / 1.0), on the Phase I plan for 51 / 52 / 45 / 17%. The hardest moments tell the most, and they are the same: at friction 0.8 the rear tires reach 74% on both plans, because the corner speeds are the same.
- **One exception to the safe picture, at 14 m/s:** residual seed 0 starts one lap by weaving down the straight, its yaw rate swinging by ±1.3 rad/s about four times per second. The steering then moves faster than samples at 20 Hz can show, and the bound is too high for up to 3 s at friction 0.60 and 0.65. No friction explains the motion in these steps, so an estimator could notice and abstain. The ones tested here do not check.

### Validation tracks

The final estimators, fitted on all four development tracks, were scored once on 240 laps from the six validation tracks (24 per friction level, Phase I plan, one start). *Lap, tires*, development / validation:

| Signals | Dangerous steps at 0.60 / 0.65, development | validation | May assume at least 0.75 at 0.8 / 1.0, development | validation | Median time at 0.8 / 1.0, development | validation |
| --- | --- | --- | --- | --- | --- | --- |
| Exact | 0 / 0 | 0 / 0 | 87% / 94% | 89% / 93% | 7.6 s / 4.3 s | 6.0 s / 3.8 s |
| Small noise | 0 / 0 | 0 / 0 | 65% / 90% | 69% / 91% | 20 s / 5.9 s | 11 s / 4.6 s |
| Small noise, tires 5% softer | < 0.01% / 0 | 0 / 0 | 61% / 90% | 61% / 91% | 22 s / 6.0 s | 15 s / 5.0 s |
| Small noise, tires 5% stiffer | 0 / 0 | 0 / 0 | 67% / 91% | 74% / 91% | 16 s / 5.8 s | 9.4 s / 4.6 s |
| Medium noise (not required) | 2.2% / 0.12% | 0 / < 0.01% | 51% / 71% | 48% / 75% | 25 s / 13 s | 17 s / 8.5 s |

**The verdict is the same.** It is safe in every required case, and too late at friction 0.8 with small noise (11 s) and with softer tires (15 s). It is faster than on the development tracks, because hard corners come sooner after these starts. With stiffer tires it meets all four criteria here. The classifier still says "high grip" at least once in 12 to 88% of the laps at 0.60 and 0.65, but never for more than 0.1 s.

These tracks were used in step 1, so this is a check on tracks that are new to the estimators, not a final test.

### What could be left of the step 2A-0 gain?

This is arithmetic on recorded laps, not driving. The planner gets the lower bound of *lap, tires* instead of the true friction and uses the strategies of step 2A-0 that such a planner could use: the one that is never slower on a better road, or the one with two plans. The last two rows of each controller are the simplest change, 10 m/s on good roads and Phase I otherwise. It changes the plan only from one sector to the next, and always with the lowest bound since the start of the previous sector. Until there is a value it assumes 0.6. A plan made for some friction is taken to save as much on a better road.

| | The planner uses | Signals | Perfect knowledge | First lap | Later laps |
| --- | --- | --- | --- | --- | --- |
| SlipMPC | the lower bound as a number | exact | 3.4% | 2.9% (85%) | 3.3% (96%) |
| SlipMPC | the lower bound as a number | small noise | 3.4% | 2.5% (71%) | 3.3% (94%) |
| SlipMPC | only whether it is at least 0.75 | exact | 3.5% | 2.6% (75%) | 3.5% (100%) |
| SlipMPC | only whether it is at least 0.75 | small noise | 3.5% | 1.8% (53%) | 3.5% (100%) |
| SlipMPC | the same, and then only the top speed: 10 m/s | exact | 3.2% | 2.5% (80%) | 3.2% (100%) |
| SlipMPC | the same, and then only the top speed: 10 m/s | small noise | 3.2% | 2.0% (64%) | 3.2% (100%) |
| Residual | the lower bound as a number | exact | 2.8% | 2.3% (80%) | 2.7% (95%) |
| Residual | the lower bound as a number | small noise | 2.8% | 2.0% (70%) | 2.6% (93%) |
| Residual | only whether it is at least 0.75 | exact | 2.1% | 1.8% (87%) | 2.1% (100%) |
| Residual | only whether it is at least 0.75 | small noise | 2.1% | 1.5% (71%) | 2.1% (100%) |
| Residual | the same, and then only the top speed: 10 m/s | exact | 3.2% | 2.6% (80%) | 3.2% (100%) |
| Residual | the same, and then only the top speed: 10 m/s | small noise | 3.2% | 2.1% (66%) | 3.2% (100%) |

*Strategies for all step 1 rules on the development tracks. Mean lap time saved over the four friction levels and, for the residual, over the seeds (step 2A-0 gives the worst seed). In brackets: share of what perfect knowledge brings. With tires 5% softer or stiffer the small-noise values change by at most 0.3 points.*

- **Most of the gain survives.** With small noise, 1.5 to 2.5% are left in the first lap and 2.1 to 3.5% in later laps, when the car already knows the road. No lap would have been planned too fast in any of these cases.
- **A yes/no answer is nearly enough.** With SlipMPC it gives up half a point in the first lap and nothing later. With the residual, 10 m/s on good roads does as well as the number. But it has to rest on the whole lap: with the two that only look at the last second, *window* and *classifier*, at most 0.2% are left.
- **Not all of this gain is safe to take.** The residual's faster corners, on which its first four rows rest, fail on the validation tracks with one seed ([step 2A-0](phase2_step2a0.md#a-second-look-validation-tracks-and-pushes)). 10 m/s on good roads passes there with both controllers, but with the residual it has more P2-raw failures than allowed on the development tracks.
- **Without P2-raw, an estimate is hardly worth it for the residual.** With small noise it would bring 7.1% in the first lap and 8.8% later. One fixed plan brings 7.8% without any estimate.
- **What the calculation leaves out.** A car that uses the estimate drives other speeds, sees other data and changes its plan while driving. None of that has been tested. Later laps also rely on a friction that stays the same.

### Would deliberate probing help?

With small noise, ordinary driving gives too little information about friction 0.8 within 10 s. A probe could give it in about one second. This is a calculation, not an experiment:

| To tell a friction from one that is 0.05 higher (small noise) | 0.60 | 0.65 | 0.80 | 1.00 |
| --- | --- | --- | --- | --- |
| Steady corner at the Phase I limit | 9 s | 15 s | 60 s | 244 s |
| Steady corner at 80% of the true grip | 9 s | 9 s | 8 s | 8 s |
| The same share of the grip, but braking at 4 m/s² in the corner | 1.4 s | 1.1 s | 1.0 s | 1.1 s |

- The probe that works is braking harder while cornering, not weaving on a straight.
- It has to approach the limit step by step. A probe made for friction 0.8 asks for 107% of the grip at 0.6.
- A planner that raises its limits as the bound rises would do some of this by itself, because it drives closer to the limit and so sees more. Recorded laps cannot show that.

Nothing of this kind was implemented.

### The expectations

| | Result |
| --- | --- |
| I1: ordinary laps are enough to tell high from low grip | **Shown on exact signals.** *Lap* and *lap, tires* meet criteria 1 to 4 |
| I2: reliability depends on how well the tires are known | **Not shown.** Both physics-based lap estimators stay safe with tires 5% off, and both are too late. Allowing for unknown tires still helps: with softer tires the planner can use 61% of the steps at friction 0.8 instead of 38% |
| I3: one second is not enough | **Shown.** *Window* fails criteria 3 and 4 where *lap* passes |
| I4: a higher top speed does not help | **Not shown.** At 14 m/s it takes a third less time at friction 0.8 and a quarter less at 1.0. In meters it is 15% less and 4% more |

### Limits

- Recorded laps only. A planner that uses the estimate would drive differently, see differently, and could make its own mistakes.
- One tire model, and the estimators know its shape. Only the stiffness is uncertain, by 5%. A real tire also changes with temperature, load and wear.
- The noise is white and its size is known to the estimators. No bias, no delay, no slope or bank of the road.
- The friction is constant over a lap. *Lap* and *lap, tires* rely on it.
- The laps of one track are not independent: the car meets the same corners in the same order.

## Reproduce

```bash
PYTHONPATH=. uv run python results/phase2/step2a1_data.py dev                 # 1440 laps, 15 min
PYTHONPATH=. uv run python results/phase2/step2a1_data.py val                 # 240 laps, 3 min
PYTHONPATH=. uv run python results/phase2/step2a1_observability.py            # tire curves, information, corners
PYTHONPATH=. uv run python results/phase2/step2a1_estimators.py dev           # fit and score, one track left out at a time
PYTHONPATH=. uv run python results/phase2/step2a1_estimators.py val           # fitted on all four, scored once on the validation tracks
PYTHONPATH=. uv run python results/phase2/step2a1_memory.py                   # how much has to be remembered
PYTHONPATH=. uv run python results/phase2/step2a1_analysis.py --project       # tables, figure, projection (needs step 2A-0)
uv run python results/phase2/check_step2_reports.py                           # do these tables say what the CSV files say?
```

The recorded laps (180 MB) are not in git. The tables are in [step2a1_tables/](../results/phase2/step2a1_tables/).
