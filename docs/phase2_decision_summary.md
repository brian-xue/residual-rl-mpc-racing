# Phase II: what the last four studies say, and what to do next

Step 1 finalization, pushes while driving ([step 1.5](phase2_step15.md)), a planner that knows the true friction ([step 2A-0](phase2_step2a0.md)), and friction from recorded laps ([step 2A-1](phase2_step2a1.md)). Phase I stays the official baseline. The 10 and 14 m/s plans are experimental presets. Nothing was retrained, no estimator has driven a car, and the final test tracks were not used.

## Recommendation

**Next: racing line and local safety margins, starting with more room to the wall where the car is fast.** Then recovery from disturbances that turn the car. Friction adaptation can wait.

| Possible next step | What it could bring | For it | Against it |
| --- | --- | --- | --- |
| **Racing line and local margins** | Up to 6.4% (10 m/s) or 11.7% (14 m/s) at every friction, minus what a line with more room costs in corners | It goes for the rule that blocks a higher top speed, and for the places where faster corners fail (question 7). No training, no friction estimate, and the benchmark already takes other lines | What the new line costs is unknown. Hard yaw pushes get worse with speed away from walls too |
| Better disturbance recovery | The same top speeds | Yaw pushes away from any near wall fail in 14 / 36 / 63% of the cases at 8.4 / 10 / 14 m/s | Needs a new controller or training. The target is far: if every push that one of the four controllers survives were survived, 19% would still fail at 10 m/s, against 21% today at 8.4 m/s |
| Closed-loop friction adaptation | About 3 to 3.5% with perfect knowledge, by calculation about 2% in the first lap | The estimate is safe on recorded laps | Small gain, late at friction 0.8, and a planner that changes its plan while driving is untested |
| Another control approach, for example a slip limit in SlipMPC that knows the friction | A few percent, only in corners and only on good roads | The fixed limit is what stops SlipMPC there | Needs the friction as well, and the residual already gets past the limit |

A first test could be small: one more line per development track, with at least 35 cm of room wherever the car drives faster than in Phase I, driven at 8.4 and 10 m/s. It is worth going on if the 10 m/s plan then stays within the step 1 rules against today's Phase I and is still at least 3% faster. This is a proposal, nothing of it has been started.

*Update, 24 December: this test has been done, see [step 2B-0](phase2_step2b0.md). Both conditions are met on the four development tracks, with the residual and with SlipMPC. On the [validation tracks](phase2_step2b0_val.md) the residual meets the rules too, SlipMPC does not. What came after it is in the [second summary](phase2_decision_summary_2.md). The page below is as it was before the test.*

## The seven questions

**1. Is the 10 m/s candidate meaningfully less robust under disturbances during continuous driving?**
Yes. The same moderate or strong push fails 5.5 to 6.8 points more often with the residual (every seed, every interval above zero) and 8.4 points more often with SlipMPC. The rise is on the straight and before the corner, where the car is faster. Inside corners little changes. With the residual, the 10 m/s plan still copes better with these pushes than SlipMPC does on the Phase I plan (27% against 31% failed). The P2 draws, repeated with a car that is already driving, end the same way in at least 98% of the cases.

**2. Does residual RL give a larger advantage as speed increases?**
Partly. With disturbed starts (P2-screened, step 1) it does: SlipMPC fails 9 / 23 / 42 of 400 at 8.4 / 10 / 14 m/s, the residual seeds 2–5 / 6–10 / 13–15. With pushes while driving the advantage grows only from 10 to 13 points. It more than doubles for side pushes and light yaw pushes, and shrinks for harder yaw pushes. As a share of SlipMPC's failures it stays at about 30%.

**3. How much faster can the car go with perfect friction information under the existing safety requirements?**
By about 3 to 3.5% on average over the four friction levels, with one simple change: 10 m/s instead of 8.4 on good roads, Phase I on slippery ones.

- **SlipMPC** gains 3.2% that way on the development tracks and 3.5% on the validation tracks, within every rule on both. Slightly faster corners at friction 1.0 make it 3.4 and 3.7%. **The residual** gains the same 3.2 and 3.5%, but on the development tracks it has 5 to 8 more P2-raw failures of 400 instead of at most 4.
- The strategies that gain 4 to 5% on the development tracks all break a rule on the validation tracks.
- No fixed plan gains anything within the rules, and there is nothing to gain at friction 0.6.
- It is not free. Pushed while driving, SlipMPC fails 2.0 points more often than with Phase I and the residual 0.8 to 2.1 points.
- Without P2-raw, one fixed plan with the residual is 7.8% faster on every road (corners 6.5% slower, 14 m/s), and knowing the friction adds 1.8 points. That plan fails P2-raw clearly, and on the validation tracks one seed loses the car on a long straight. It is a trade-off candidate only.

**4. How much of that comes from higher corner speed rather than a higher top speed?**
Hardly any of what holds on both sets of tracks. Of SlipMPC's 3.4%, 0.2 points come from corners. The residual's faster corners alone gain 2.7% on the development tracks, but on the validation tracks one of the three seeds hits a wall with them. Where both are allowed, top speed is worth more on the development tracks: 10 m/s saves 6.4% and 14 m/s 11.7%, the fastest safe corners 1.6 / 4.0 / 5.1% at friction 0.65 / 0.8 / 1.0. But knowing the friction buys little top speed. The starts that limit it stand right beside a wall and fail on any road.

**5. Is friction identifiable early and reliably enough under conservative driving?**
Reliably yes, early only on a grippy road. Adding up the evidence over the lap gives a lower bound that was almost never dangerous: one step of 410,000 in all required cases. At friction 1.0 the median lap knows after about 6 s that a faster plan is allowed. At 0.8 it takes 8 s with exact signals, but 16–22 s with small measurement noise. The planned limit was 10 s, so no estimator met every criterion.

**6. Is continuous regression necessary, or is a conservative grip classifier enough?**
A yes/no answer is enough for what holds: 10 m/s if the road is good, Phase I otherwise. By calculation it keeps 2.0 to 2.1 of 3.2% in the first lap with small noise, and all of it in later laps. A number brings SlipMPC half a point more in the first lap. But the answer has to rest on the evidence of the whole lap. A classifier that looks at the last second leaves nothing of the gain and says "high grip" at least once in up to 45 of 48 slippery laps. Whatever the planner uses must be a cautious lower bound: the estimate itself is too high on good roads.

**7. Which bottleneck should come next?**
Room to the wall on the fast parts of the line. The rule that blocks a higher top speed is P2-raw, and it is decided near walls. Disturbed starts at places where the plan is clearly faster than Phase I, failures in points more than with the Phase I plan ([step2_room.py](../results/phase2/step2_room.py)):

| Top speed | Line within 35 cm of a wall in the next 10 m | Starts | SlipMPC | Residual |
| --- | --- | --- | --- | --- |
| 10 m/s | yes | 127 | +10.6 [6.7, 15.0] | +7.8 [4.2, 11.9] |
| 10 m/s | no | 38 | +4.6 [0.7, 9.2] | +0.7 [0.0, 1.8] |
| 14 m/s | yes | 105 | +29.5 [23.1, 36.2] | +16.2 [10.2, 22.8] |
| 14 m/s | no | 25 | +10.0 [4.0, 17.0] | +1.3 [0.0, 3.0] |

*All 400 raw starts, mean of the four friction levels, 95% interval over starts. "Within 35 cm": a car on the line could be moved less than that before it touches the wall.*

- With the residual, 74% of the new failures at 10 m/s end at places where the line is that close to a wall. That is only 35% of the line.
- Driving slower only at the worst places does not help much. With 8.4 m/s in the 12 worst of 72 sectors, the 10 m/s plan still has 8 more failures of 400 instead of 12, and its gain shrinks from 6.4 to 4.3%.
- Room matters in corners too. The residual's faster corners first fail in Austin C9 and at the exit of Monza's first corner, both times because seed s1 runs wide. At both exits a car on the line has only 11 to 15 cm of room to the outer wall.
- For strong pushes while driving, room helps too, but less. They get worse with speed everywhere, mainly the yaw pushes ([step 1.5](phase2_step15.md#near-a-wall-and-away-from-it)). That is the second bottleneck.

This was looked at after the results were known, few starts have room (38 and 25), and no other line has been driven. It says where to look, not that it will work.

## What this does not show

- Simulation only, one tire model, constant friction within a run, exact state for the controllers.
- Perfect friction knowledge is an upper reference for the plans tested here, not the limit of what is possible.
- The estimators were scored on recorded laps of fixed plans. How a planner that uses one would drive is unknown.
- The validation tracks have been used before, in step 1. They are a second look, not a final test.
