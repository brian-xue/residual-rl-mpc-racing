# Phase II: faster racing. What worked, what did not, and what to use

**Status: concluded, 25 December 2026.** Phase II asked how much faster the frozen Phase I car can lap without getting less safe. Nothing was trained. The car, its tires and the MPC stayed as they were.

**The short answer: 9 to 12% faster is possible, but not as safely.** With a top speed of 12 m/s and a line with more room to the walls, the car met every safety rule on the ten tracks used to choose this setting. In the final test, on two new maps and on ten known tracks driven in reverse, it did not. Two of three seeds missed a rule on the new maps, and one lost the car in two corners in reverse.

## Recommendation

**Phase I stays the default.** 12 m/s on the line with room stays available as an [experimental configuration](reproducing.md#drive-the-phase-ii-configuration). There are two reasons:

1. **It missed the rules that were fixed beforehand,** in both groups of the [final test](phase2_step5.md).
2. **After a push that turns the car, it fails in more than half of the cases:** 56 and 53%, instead of 11 and 18% with Phase I. No rule covers this. It would speak against a new default even if every rule had been met.

Final test, three seeds, today's Phase I → 12 m/s on the line with room:

| | Faster by | Unsafe normal laps | Failed starts, screened | Failed starts, raw | Failed flying-lap runs |
| --- | --- | --- | --- | --- | --- |
| New geometry | 11.7 to 11.8% | 0 → 0 of 144 | 7 → 22 of 1,200 | 14 → 22 of 1,200 | 0 → 0 of 48 |
| New direction | 9.1 to 9.2% | 0 → 6 of 360 | 43 → 47 of 3,000 | 80 → 52 of 3,000 | 0 → 2 of 120 |

**What about 10 m/s?** On the same line, 10 m/s met every rule with every seed, on the ten tracks used before and in both groups of the final test. It is 5.6 to 7.0% faster than Phase I. But it was driven there for information only, and the protocol ruled out choosing it afterwards. If a faster default is wanted, this is the setting to test next, with its own protocol and on tracks that have not been used yet. It has the same weakness in a milder form: on the ten tracks used before, 32% of the pushes that turn the car fail, instead of 21%.

## What made the car faster

| Part | What it brings | What it costs |
| --- | --- | --- |
| **Top speed 12 instead of 8.4 m/s** | All of the lap time. On the Phase I line it is 10.2% (development tracks) and 11.1% (validation tracks), won on the straights | On that line, twice as many failed disturbed starts: 7.7 instead of 3.7% |
| **A line with 35 cm of room at every wall** | Brings the failed disturbed starts down to 1.7% | 0.4 points of lap time |
| **The learned steering correction,** unchanged from Phase I | Makes this speed nearly usable. SlipMPC alone on the same plan and line fails in 5.3% of the starts and has unsafe normal laps | It needs its policy file and about 0.1 ms per step. The three policies are not equally good: only one of them loses the car in normal driving |

*Shares are failed raw disturbed starts on the ten tracks used before the final test. With the residual, the three seeds are counted together.*

![Lap time won against failed disturbed starts, and against failed yaw pushes, for four top speeds on the Phase I line and on the line with room](assets/phase2/phase2_story.png)

*The ten tracks used before the final test, three seeds together. Moving to the line with room (blue) costs almost no lap time and removes most of the failed starts. It does much less for pushes that turn the car.*

The final test shows the same for both parts. Without the line, 1.4 and 3.4 points more of the starts fail. Without the correction, it is 2.4 and 5.7 points more.

**The line is worth having without the speed, too.** At Phase I's own 8.4 m/s it costs 0.3% lap time, and it brings the failed starts from 3.7 to 0.6% and the failed yaw pushes from 21 to 7%. This is measured on the same ten tracks. It was not part of the final test.

## What did not work

| Idea | What came out | Record |
| --- | --- | --- |
| 12 m/s as the new default | Faster on every track, but one or two of three seeds miss a rule on tracks that had no part in the choice | [step 5](phase2_step5.md) |
| Only a faster plan, on the Phase I line | No plan above 8.4 m/s stayed as safe as Phase I on the development tracks | [step 1](phase2_step1.md) |
| Harder braking and acceleration | 0.4 to 1.1% each, for several times more failures per percent than top speed | [step 1](phase2_step1.md) |
| A planner that knows the true friction | 3 to 3.5% within the rules, and most of that is a higher top speed on good roads | [step 2A-0](phase2_step2a0.md) |
| Faster corners with the residual | 2.7% on the development tracks. On the validation tracks one seed hits the wall | [step 2A-0](phase2_step2a0.md) |
| Friction from ordinary driving | Safe on recorded laps, but friction 0.8 is recognized only after 8 to 22 s. Learned estimators did worse than a calculated one. None has driven a car | [step 2A-1](phase2_step2a1.md) |
| Room at every wall instead of only where the car is fast | Not shown to be better. It costs nearly nothing either | [step 2B-1](phase2_step2b1.md) |
| 14 m/s | 1.6% more, but one of three seeds misses a rule | [step 2B-1](phase2_step2b1.md) |
| SlipMPC alone at a higher speed | No configuration within the rules on the validation tracks | [step 2B-1](phase2_step2b1.md) |
| Braking while the car skids | The harder, the fewer cars are saved: 14% without braking, 1% with 8 m/s² | [step 2C-0](phase2_step2c0.md) |
| One simple rule against skids | Removes 20% of the failed yaw pushes, 25% were asked for | [step 2C-0](phase2_step2c0.md) |
| Steering planned anew every 50 ms | Saves 108 and 112 of 173 failed pushes, but loses 7 and 8 of 134 safe ones, and 6 were allowed | [step 2C-1](phase2_step2c1.md) |
| A learned recovery policy | Not trained. Only 4 points more were left to save, 20 were asked for | [step 2C-1](phase2_step2c1.md) |

## Lessons

1. **The speed was in the plan.** The Phase I car already drove its plan to within 0.2%. No better controller could have made it faster, only a plan that asks for more.
2. **First room was missing, then grip.** On the Phase I line, most of the extra failures ended at a wall the line passed closely. Moving the line by less than 40 cm did more than knowing the friction perfectly. On the line with room, half of the failed starts of the final test are in a braking zone, where the car has to turn and slow down at once.
3. **A better result than the baseline can come from a weak baseline.** The chosen setting fails in 1.7 to 1.8% of the raw starts everywhere. It looked safer than Phase I on the ten tracks because Phase I fails in 3.7% there, on lines that run close to the walls. On the new maps, Phase I has more room and fails in 1.2%.
4. **Learning paid off where the model-based controller was at its limit,** and only there. With the correction from Phase I, the car fails about a third as often at 12 m/s as without it. For friction, a calculated estimate beat the learned ones. For recovery, planning came so close to the best known result that training had little left to win.
5. **One seed is not a result.** With seed 2 alone the final test would have been passed, with seed 0 alone clearly failed. All three were trained in the same way.
6. **One kind of disturbance is not enough.** By the disturbed starts, 12 m/s was as safe as Phase I on ten tracks. After a push that turns the car it was much worse all along, and no rule would have shown that.
7. **First ask what an idea could bring at best.** A planner that was told the friction and a search that knew the push needed no training. They showed that a friction estimate would be worth about 3%, and that a learned recovery policy had 4 points left to win.
8. **Rules fixed beforehand changed the outcome several times.** 10 m/s on the Phase I line met every limit on the validation tracks, but had been ruled out before. The explanation for the line with room turned out too narrow (61% instead of 80%). The recovery controller missed by one and two cars, and the final test by a few starts and two corners. Each of these would have been easy to wave through afterwards.

## What stays open

- **Pushes that turn the car.** This is the price of every faster plan, and nothing tested here removes it safely.
- **Braking zones.** Harder braking was tested and is worse. Gentler or earlier braking in bends was not tried.
- **How much of this holds on a real car.** The simulator has no air drag, no sensor noise, and no roll or lateral load transfer. Drag matters more at 12 m/s than at 8.4 m/s, so the gain on straights is probably too high.
- **A road that changes.** Friction was constant over every lap.
- **A line made for lap time.** The lines here were moved for room, with as little change as possible.
- **New tracks.** All 22 tracks have been used now. Another final test needs others.

## The way there

| Step | Question | Answer |
| --- | --- | --- |
| [0](phase2_benchmark.md) | Can faster plans be compared fairly? | A benchmark with fixed starts, disturbances, timing and limits |
| [1](phase2_step1.md) | How fast can the frozen controllers safely go? | Not faster than Phase I, on its line |
| [1.5](phase2_step15.md) | Is that also true for a car that is pushed while driving? | Yes |
| [2A-0](phase2_step2a0.md), [2A-1](phase2_step2a1.md) | What is it worth to know the friction, and can the car find out? | About 3%. Yes, but slowly |
| [2B-0](phase2_step2b0.md), [validation](phase2_step2b0_val.md) | Does room to the walls help? | Yes. 10 m/s now meets every rule, 6 to 7% faster |
| [2B-1](phase2_step2b1.md) | Which line, which speed? | 12 m/s, 10% faster, with room at every wall |
| [2C-0](phase2_step2c0.md), [2C-1](phase2_step2c1.md) | Can the car be saved after a push that turns it? | About half of them could be. The controller built for it lost too many safe cars |
| [5](phase2_step5.md) | Does the choice hold on tracks that had no part in it? | The gain does. The safety does not, with every seed |

**Planned but not done.** Four parts of the [plan](phase2_plan.md) were not started: a friction estimate that changes the plan while driving (2A, the test on recorded laps was too slow at friction 0.8), a line optimized for lap time (2B, the lines here were moved for room), margins for single corners (3), and MPCC or new training (4). Nothing in Phase II shows that these would not help.

Summaries written on the way: [first](phase2_decision_summary.md), [second](phase2_decision_summary_2.md), [third](phase2_decision_summary_3.md).
