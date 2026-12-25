# Phase II: lines, top speeds and yaw recovery, and what to do next

What [step 2B-1](phase2_step2b1.md) (three lines, four top speeds) and [step 2C-0](phase2_step2c0.md) (what limits recovery from a push that turns the car) say together. It continues the [first summary](phase2_decision_summary.md). Phase I stays the official baseline, nothing was retrained, no new controller has been built, and the final test tracks were not used.

## Recommendation

**Next: find out whether a car that plans its steering anew every 50 ms catches more of these skids. This is a small offline test on the frozen cases, before anything is built or trained.** More speed or another line can wait. 12 m/s already meets every rule, and its price, the yaw pushes, is the same on both lines with room.

| Possible next step | What it could bring | For it | Against it |
| --- | --- | --- | --- |
| **Steering planned anew every 50 ms, with the tire curve** | At most about 55% of the failed yaw pushes | Grip and actuator are enough. No training, and the cases and the search exist already | The plans so far lose about half of these cars again when the friction is wrong by 0.01. Whether planning anew makes up for it is the open question |
| A learned recovery policy | The same room | 25 points above the best fixed rule, 20 were asked for | Needs training and a new reward, and has to sense the friction by itself |
| The fixed rule as it is | A fifth of the failed yaw pushes, a third at 10 m/s | It is there and does not need the friction | Below the mark of 25%. With the residual a few more side pushes fail (48 → 64 of 1,920). Never tried in normal laps or after disturbed starts |
| Faster steering | Nearly all of them | The largest effect of all | It is another car. Perhaps a setting for the game |
| 14 m/s, or still more room | 1.6% of lap time, hardly any cars | | 14 m/s breaks a rule with one seed. On L1 only 8 to 9% of the cars that hit a wall after a yaw push would come back without it |

The test would take the 173 failed pushes and their 134 safe neighbours. The planner believes a friction that is right, or wrong by 0.02 or 0.05. The larger error is a little more than what the skid leaves open after 50 ms with small noise (90% within 0.045). A controller of this kind is worth building if it saves at least 94 of the 173 with an error of 0.05, halfway between the fixed rule (72) and the search (115), and loses at most 6 of the 134. If not, the learned policy is the next candidate. No estimator drives, nothing is trained, and it should take less than an hour of computing. This is a proposal, nothing of it has been started.

*Update, 24 December: this test has been done, see [step 2C-1](phase2_step2c1.md). The controller saves 108 and 112 of the 173 but loses 7 and 8 of the 134, so the criterion is missed. What follows is in the [third summary](phase2_decision_summary_3.md). The rest of this page is as it was before the test.*

Until then, the residual with 12 m/s on L2 is the strongest candidate by the rules, and 10 m/s on L1 the better one where the car gets hit. Neither replaces Phase I.

## The nine questions

**1. Is the global 35 cm line (L2) better than the line with room only where the car is fast (L1)?**
Not shown. With the residual at 10 to 14 m/s, L2 fails 60 instead of 70 of 3,600 raw starts on the development tracks and 82 instead of 92 of 5,400 on the validation tracks. Both intervals reach zero. For pushes there is no difference. L2 costs at most 0.11 points of lap time and makes nothing worse. So either line will do, and a sweep over larger distances is not worth it: on L1, only 8% of the cars that hit a wall after a yaw push would have come back without that wall.

**2. Is 12 m/s a better operating point than 10 or 14 m/s?**
By the frozen rules, yes. With the residual, 12 m/s meets all of them on all ten tracks and laps 9.7 to 10.7% faster than today's Phase I, against 6.0 to 6.7% at 10 m/s. 14 m/s adds only 1.6% more and misses the rules on the validation tracks with one of three seeds. But 12 m/s has its price outside the rules. After a push that turns the car, it fails in 55% of the cases, against 32% at 10 m/s and 21% today. Where the car gets hit, as in a race game, 10 m/s is the better point. For later work I named three points: 8.4 m/s on L1 (conservative), 12 m/s on L2 (balanced) and 14 m/s on the Phase I line (aggressive, breaks two rules).

**3. What is the fastest configuration that meets the Phase I robustness requirements?**
The residual with the 12 m/s plan on L2 (L1 is equally fast and also within the rules). Seed by seed it is 14 / 12 / 14 m/s. SlipMPC alone has none: on the validation tracks it loses the car at friction 0.6 on every line with room.

**4. Which failure mode limits more speed now?**
Within the rules, disturbed starts on slippery roads (friction 0.6 and 0.65). Most of these cars run wide or spin, few hit a wall. Outside the rules, spins after yaw pushes, which get more frequent with every step in speed.

**5. Does more room turn collisions into recoveries, or into other failures?**
After disturbed starts and side pushes, into recoveries (94 and 87% of the avoided wall hits). After yaw pushes only in 65%: nearly always at 8.4 m/s, in half of the cases from 12 m/s on. The rest are mostly spins, but the line does not cause them. Driven on without walls, the cars spin just as often on the Phase I line.

**6. Is steering alone enough for recovery from a yaw push?**
Often. With the real actuator, a better steering command from 50 ms on would have saved 117 of 173 drawn failures (68%), which is about 55% of all failed pushes on L1. At friction 1.0 it is nearly every car, at 0.6 fewer than half. Changing the acceleration as well saves 14 more (+8 points), and all 14 of those plans begin by accelerating. What the car lacks is steering speed: with wheels that turn at once, even today's controllers save 172 of 173.

**7. Does braking for a moment add recovery capability?**
No, it takes some away. The same steering pulses save 14% of the failed pushes without braking and 11 / 7 / 1% with braking at 2 / 4 / 8 m/s². Braking alone, while the controller steers, saves 27%. That is hardly more than tiny random changes do (24%), and most of it comes from the tries with 0 m/s², where the car only lets go of the brake. Accelerating helps, but mostly on good roads, and it loses safe cars on slippery ones.

**8. Is a dedicated stability controller or a learned recovery policy worthwhile?**
By the rules fixed beforehand:

- **A simple rule: no.** The best of ten settings points the front wheels where the car is moving. It removes 20% of the failed yaw pushes, net of new ones, and 25% were asked for. At 10 m/s it is a third, which would bring the residual back to today's level (21 against 23%). But I looked at that split only afterwards.
- **A controller that knows the tire curve: not shown.** Steering alone is enough, but the plans need the friction, and the rule asked for both. Recorded signals suggest that 50 ms of skidding are enough to work the friction out. That was found afterwards, and no car has driven with it.
- **A learned policy: worth a try.** The search with steering alone saves 25 points more of the drawn cases than the best fixed rule, and 20 were asked for. But the search knows everything, so this is the room there is, not a forecast.

**9. What is the smallest justified next step?**
The test above. It asks the question that decides between a controller built on the tire curve and a learned one: does planning anew every 50 ms make up for not knowing the friction exactly?

## What this does not show

- Simulation only, one tire model, exact measurements, constant friction within a run.
- The study of yaw pushes uses the four development tracks only. Neither the rule nor the search has been driven on the validation tracks.
- The validation tracks have been used in earlier steps. They are a repeated look, not a final test.
- "Could have been saved" rests on a search that knows the push, the friction and the exact model. It is a reference for what is possible, not a controller. And "not found" does not mean that a car was beyond saving.

## Checks

Run on 24 December 2026, after the last change:

- **Phase I drives exactly as before.** The full baseline check drives 352 laps with the packaged controllers and with the original runner: no difference in trajectory, outcome or lap time, and none to the 352 stored reference laps or to the 288 laps saved by the study.
- **The two kernels agree** (Rust and Python) in every step of their comparison.
- **All 107 tests pass.**
- **Nothing frozen has changed:** code, settings, scenarios and lines of the earlier steps, by their hashes. The simulator was not touched. Lifted limits, pushes and interventions live in [pilot/recover.py](../pilot/recover.py), and no controller uses them.
- **All 562 checked table rows** of the Phase II reports from step 1.5 on match their data files.
- **The final test tracks** appear in none of the new data.

```bash
uv run python -m pilot.baseline check --full && uv run python -m pilot.kernel_check
```

```bash
uv run python -m unittest discover -s tests && uv run python results/phase2/check_step2_reports.py
```
