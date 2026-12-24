# Phase II, step 2A-1: can the car tell the friction from ordinary driving?

[Step 2A-0](phase2_step2a0.md) gives the planner the true friction. This step asks whether the car could find it out by itself, early and safely enough to use it. Everything is computed on recorded laps. No estimator drives a car here, so nothing below shows how a planner that uses one would behave.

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
| Neighbouring samples of one lap in training and test | split by whole tracks, never by rows |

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

**Cost.** 1440 laps take about 10 minutes with 8 workers, the estimators about 5.
