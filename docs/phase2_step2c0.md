# Phase II, step 2C-0: what limits recovery from a yaw push?

**Answer: the grip would be enough, but the steering comes too slowly and stays too long. If the wheels could turn at once, the same controllers would save 172 of 173 failed pushes. With the real steering, a better command would still have saved 117 of them (68%), which is about 55% of all failed pushes.**

- **The line is not to blame.** L1 shows 4 to 5 points more spins than the Phase I line, but only because a wall had ended those runs before. Driven on without walls, the car spins equally often on both.
- **It is steering speed, not angle, grip or room.** Without the delay of 20 ms 82% are saved, without the rate limit 80%. Twice the angle saves nobody, removing the walls 6%.
- **The controllers never steer the wrong way.** They react at once, often too weakly, and then hold the wheels turned too long, so that the car is never caught or is thrown to the other side.
- **Braking makes it worse.** The same steering pulses save 14% without braking and 11 / 7 / 1% with braking at 2 / 4 / 8 m/s².
- **There is some time.** The search saves 66% when it begins 50 ms after the push begins, 50% at 200 ms and 17% at 400 ms.
- **The friction has to be known, but the skid shows it.** Plans made for a wrong friction save few cars. But 50 ms of skidding are enough to calculate it from recorded signals.
- **One simple rule is not enough.** Pointing the front wheels where the car is moving removes 20% of the failed yaw pushes, net of new ones. The mark was 25%. At 10 m/s it is a third.

By the rules fixed beforehand, a simple stability rule is not worth building, and a learned recovery policy is worth a try. What I would do first is cheaper than either, see the [summary](phase2_decision_summary_2.md). Phase I stays the baseline. The final test tracks were not used.

A push that turns the car is what costs the faster plans most. At 10 m/s on the line with room (L1) the residual controllers fail after 31% of the yaw pushes on the straights and before the corners of the development tracks, against 23% today; on the validation tracks it is 33% against 20%. This step looks for the reason and asks whether the car could have been saved at all. It is a diagnosis on the four development tracks. Nothing here is a controller for racing or a candidate for the baseline, and the frozen code, the plant, the MPC and the policies stay as they are.

Settings: [configs/phase2_step2c0.yaml](../configs/phase2_step2c0.yaml). Tools: [pilot/recover.py](../pilot/recover.py). Experiments: [results/phase2/step2c0_run.py](../results/phase2/step2c0_run.py). Tables: [results/phase2/step2c0_analysis.py](../results/phase2/step2c0_analysis.py).

## Protocol

Written before any intervention was driven on the drawn cases, and before the pushes at 12 and 14 m/s on L1 and all pushes on L2 were looked at.

**The pushes** are those of [step 1.5](phase2_step15.md): a yaw moment of 2.2 N m (moderate) or 2.7 N m (strong) for 0.1 s, both ways, on the middle of a straight or 10 m before the corner, at friction 0.6, 0.65, 0.8 and 1.0. The front tires can turn the car with at most 1.9 N m at friction 0.6 and 3.2 N m at 1.0. Times count in control intervals of 50 ms from the start of the push (0). A controller can see the push for the first time in interval 1, and its answer reaches the wheels 20 ms later, at 3.2 rad/s at most.

**The original comes first.** Every run is first driven again without any change and has to end exactly as saved in step 2B-1: same failure, same time, same largest deviation and sideslip, to the digits of the saved files. Otherwise the experiment stops.

### 1. What happens (no intervention)

All 10,240 yaw pushes on L1, and on L0 for comparison, are driven again with their signals: speed, sideslip, yaw rate, heading and lateral error, slip angles and share of the grip in use at both axles, accelerations, commands of the MPC and the residual, the real steering angle, rate and angle limits, slack of the MPC, wall clearance. Two more numbers show what the MPC does not know: the yaw rate one interval later minus what its own model expects, once for the angle that the wheels really had (tires and friction) and once for its command (also delay and rate limit).

- *First warning*: the yaw rate deviation Δr (yaw rate minus speed times curvature) is above 1.25 times the largest one that 99% of the undisturbed runs on L1 have.
- *Which signal tells first*: the chance that a signal is larger in a failed than in a safe run, compared only within the same controller family, speed, friction and size of push, for every interval. 50% means it tells nothing.

These are correlations. They say where to look, not why.

### 2. Does the line make the car less stable? (paired, with a diagnostic)

The same push on L0, L1 and L2: safe, wall, spin, far from the line, off the track, other. A run that ends at a wall cannot spin afterwards, so a line that avoids walls can show more spins without being worse. **Diagnostic:** every push that ended at a wall is driven again without walls (the controllers still see them as before). These runs count for nothing else. The answer for L1 against L0 is

- **A**, the car is less stable, if without walls L1 has at least 2 points more spins and the interval is above 0;
- **B**, the car now lives long enough to spin, if A does not hold and at least half of the pushes that hit a wall on L0 and spin on L1 also spin on L0 without walls;
- **C**, both, if A holds and so does the second half of B.

### 3. Which limit is it? (physically relaxed diagnostics)

The unchanged controller with one limit lifted from the push on: no steering delay; no steering rate limit; neither of them (*instant*); 0.8 instead of 0.42 rad of steering angle; full friction; the MPC's slip limits scaled by the true friction; no walls. None of this is available to a real controller.

### 4. Could the car have been saved? (interventions)

**Cases.** Failed yaw pushes on L1 from step 2B-1, drawn by a fixed seed: up to 6 for each controller family (SlipMPC, residual), top speed (8.4, 10, 12, 14 m/s) and friction level, a new corner first. Each comes with a safe neighbour as a control: the same controller, corner and place, but the other direction, or else the moderate push, the next higher friction or the next lower speed. The cases are in [benchmarks/phase2_step2c0](../benchmarks/phase2_step2c0/) and do not change any more.

| | Intervention, from interval 1 | Tries per case |
|---|---|---:|
| R0 | the controller's own steering ± at most 0.02 rad at random for 0.2 s: what luck alone saves | 16 |
| R1 | a steering pulse against the rotation (0.1 to 0.42 rad for 50 to 200 ms), then back to the controller at once or after 0.1 s along the line | 32 |
| R2 | braking with 0, 2, 4 or 8 m/s² for 0.1 to 0.8 s, the controller steers | 16 |
| R3 | 12 of the pulses together with braking at 2, 4 or 8 m/s² | 36 |
| R4 | **privileged:** a search for the best sequence of steering, or of steering and acceleration, over 0.5, 0.8 and 0.3 s, on the true model of the car with its friction and the push | 14,400 on the model for each length, the best of each in the simulator until one saves the car |

All of them keep the limits of the steering, its delay, the friction and the car. The controller keeps running in the background and takes over again. A command that replaces the MPC's is told to it as its last one, so that it takes over without a jump; a command that is only added is not, like the residual. *Saved* means safe by the rules of step 1.5 **and** back to normal within the 4 s that are watched: within 5 cm and 0.2 m/s of the undisturbed run for a second, so a spin that is only delayed does not count. 98.7% of the pushes on L1 that the controllers survive on their own at 8.4 and 10 m/s meet this. Saved cars are then driven to the end of the lap. SlipMPC has laps that fail in a later corner after the smallest change, so that number is given next to the same one for the safe neighbours. A neighbour is *lost* if its run is no longer safe. R1 to R4 pick the best try afterwards, so they show what is possible, not what a controller would reach. A push that nothing saves is called *not found*, never unrecoverable.

**Timing.** The search starts at intervals −4 and −2 (**privileged**: it knows that the push will come), 0, 1, 2, 3, 4, 6 and 8.

**What a car can know.** The same search once more from interval 2, when the push is over, with steering alone, but without privileges: it knows nothing of the push and believes in one friction for all roads (0.6, and again 1.0). Its sequence over 0.5 s is driven once, right or wrong, and compared with the first try of the privileged search. A real controller would correct itself on the way, so this is a lower bound.

**One rule for all.** How far does a simple rule get that uses only measured signals? From the first warning on it steers against the rotation Δr that is about to come (Δr plus 0.05 s times its last change). It does so on top of the controller's own steering, or on top of wheels that point where the car will be moving, with or without braking at 4 m/s², until Δr and the sideslip are small. 10 settings are compared on the drawn cases. Each half of the tracks (Austin and Catalunya; Silverstone and Spielberg) is judged with the setting that is best on the *other* half, on every yaw push on L1 and on the side pushes at 10 m/s.

**The reason of each failed push** is the first of these that applies: *unstable* (at least half of the R0 tries save it), *other steering would have done* (a pulse of R1 or the search with steering alone), *steering and braking would have done* (anything else from interval 1), *only with faster steering* (the same search without delay and rate limit), *only at the push itself* (from interval 0), *only before the push*, *not found*.

### 5. Recovery map

A force and a moment during **one** interval bring the car to a chosen sideslip (−0.6 to 0.6 rad) and yaw rate deviation (−6 to 6 rad/s). No controller can react during that interval, so all of them then stand before the same state, and it is a state that the car has reached by itself, not one that was set. The force needed for the outer states is far above any push of this benchmark. A pilot with a coarse grid on one straight comes first; the full grid (13 × 13 states, two straights with the most room, 8.4 and 14 m/s, friction 0.6 and 1.0) follows only if the search saves at least 10 points more of the pilot's states than the better controller. The search counts a state as saved if SlipMPC itself comes back from it. The maps are empirical recovery regions under these conditions, not regions of attraction.

### Hypotheses

| | Hypothesis | Shown if |
|---|---|---|
| Y1 | The grip and the steering are enough | from interval 1, a pulse of R1 or the search with steering alone saves at least half of the drawn failed pushes |
| Y2 | The time to act is short | the search saves from interval 4 (0.2 s) at most half of what it saves from interval 1 (both channels) |
| Y3 | Braking adds little | anything that also brakes or accelerates (R2, R3, the search) saves less than 5 points more than steering alone |
| Y4 | The controller lacks steering speed, not angle | with instant steering the unchanged controller saves at least half, with more angle at most a tenth |
| Y5 | The line with room does not make the car less stable | without walls, L1 has less than 2 points more spins than L0, for both families |
| Y6 | A simple rule is not enough | the fixed rule removes less than a quarter of all failed yaw pushes, net of new failures |
| Y7 | The friction need not be known | the search without privileges saves at least half of what the privileged one saves from the same interval with its first try, for one of the two beliefs |

**What follows from them.**

- If the simple rule removes a quarter or more and adds less than 2 points of failed side pushes, a small **stability controller** of this kind is worthwhile as a next step. If it does not, but Y1 and Y7 hold, one that knows the tire curve is.
- A **learned recovery policy** is worthwhile if the search with steering alone saves at least 20 points more of the drawn cases than the best fixed rule.

None of this is a promotion rule for a controller.

### Known before this was written

- All results of steps 1 to 2B-0, and how the yaw pushes on L0 end at 8.4, 10, 12 and 14 m/s.
- While the tools were written, four failed pushes on L1 at 10 m/s were tried by hand (Austin C1). The search saved all four, with and without braking. Full opposite lock for 0.1 s saved one, braking at 4 m/s² for 0.3 s saved two, and so did the MPC's slip limits scaled by the true friction. Lifting the delay or the rate limit saved all four, a larger steering angle none.
- A smoke test of every part ran on twelve more pushes. All sixteen are listed in the settings and are not drawn again. On the ten that had failed, the search with steering alone saved eight, and so did the pulses together. On these pushes I also decided how the MPC takes over again and that the search tries three lengths.
- The form of the simple rule was looked for on 48 pushes on L0 at 10 m/s, which are not judged here. Of 73 forms the best saved 25 to 34% of the failed pushes and lost 12 to 31% of the safe ones. Without looking ahead, or with the MPC's own model to look ahead, most of them lost more than half of the safe ones. So Y6 is what I expect.

### Cost and stopping

About 33,000 runs for the fixed actions, 20,000 for the audit, 26,000 for the rule on every push, 2,700 searches and some small parts: 1.5 to 2 hours on eight processes. The search budget is fixed; nothing is extended because a result is close.

```bash
PYTHONPATH=. uv run python results/phase2/step2c0_run.py subset
```

The other parts are `audit`, `walls`, `limits`, `actions`, `search`, `rule`, `rule_delay`, `rule_all`, `examples` and `map` (with `--pilot` first), and then:

```bash
PYTHONPATH=. uv run python results/phase2/step2c0_analysis.py
```

## Results

### 1. What happens after the push

![Failed and safe pushes, median and middle half: the extra yaw rate peaks at 0.1 s in both; in safe runs the wheels go back after 0.2 s and the rear tires recover their grip, in failed runs the wheels stay turned and the rear tires stay at their limit](assets/phase2/step2c0_signals.png)

*All yaw pushes on L1 on the development tracks, 2,544 with SlipMPC and 7,680 with the residual. Grey: the push.*

At first, failed and safe runs look alike. The extra yaw rate passes the warning level (1.64 rad/s) after 0.05 s in 98% of all runs. The two kinds part between 0.15 and 0.3 s:

| | Pushes | Rear tires at their limit | Front tires at their limit | Command at the angle limit | Wheels at top speed | MPC over its slip limit | Never caught | Thrown to the other side | Swings on |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC, safe | 1,249 | 6% | 0% | 0% | 2% | 7% | 0% | 14% | 86% |
| Residual, safe | 4,780 | 24% | 0% | 0% | 77% | 36% | 0% | 21% | 79% |
| SlipMPC, failed | 1,295 | 86% | 43% | 15% | 15% | 78% | 56% | 26% | 18% |
| Residual, failed | 2,900 | 97% | 46% | 28% | 79% | 94% | 45% | 33% | 21% |

*Share of the runs in which it happens at least once in the first 0.7 s. At their limit: 99% or more of the grip is in use, after the push. At top speed: the wheels turn as fast as they can for a whole interval of 50 ms. "Never caught": the car still turns the way it was pushed when the run ends. "Swings on": the rotation has changed sides at least twice.*

**The car fails in two ways.** It is never caught, or it is caught and thrown to the other side. The faster and the more slippery, the more often it is the first. At friction 1.0 it is nearly always the second (94 to 98%).

| Failed pushes | Never caught at 8.4 m/s | 10 m/s | 12 m/s | 14 m/s | Time to failure at 8.4 m/s | 10 m/s | 12 m/s | 14 m/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | 22% | 52% | 61% | 64% | 0.78 s | 0.60 s | 0.48 s | 0.46 s |
| Residual | 17% | 31% | 49% | 52% | 1.04 s | 0.75 s | 0.55 s | 0.55 s |

**The chance is used too little and is soon gone.** Yaw moment of the tires against the rotation in N m, median: used / the most that any angle of the front wheels would give at that moment.

| | 0.10 s | 0.15 s | 0.20 s | 0.25 s | 0.30 s |
| --- | --- | --- | --- | --- | --- |
| SlipMPC, safe | 2.2 / 4.7 | 2.1 / 4.5 | | | |
| Residual, safe | 2.1 / 4.6 | 2.1 / 4.0 | | | |
| SlipMPC, failed | 1.5 / 3.8 | 1.0 / 3.5 | 0.4 / 2.3 | 0.2 / 0.9 | 0.1 / 0.6 |
| Residual, failed | 1.4 / 3.7 | 1.1 / 3.3 | 0.5 / 1.6 | 0.1 / 1.0 | 0.2 / 0.7 |

Just after the push the wheels are still on their way. When they arrive, the sideslip is so large that both axles slide, and no angle helps much any more. (In most safe runs the rotation has turned round by 0.2 s.)

**The controllers steer the right way, but hold on for too long.** 88 of the drawn failed pushes can be saved by one steering pulse. In none of them did the controller steer the wrong way. In 43% it began with less than ¾ of the smallest pulse that works. In 66% it held on for at least 0.1 s longer than the longest pulse that works (tested up to 0.2 s).

**The MPC expects more from the tires than they give.** How much more the car turns within one interval than the MPC's model says for the real wheel angle, in rad/s, median:

| | 0.10 s | 0.15 s | 0.20 s | 0.25 s | 0.30 s |
| --- | --- | --- | --- | --- | --- |
| SlipMPC, safe | +1.3 | +0.9 | +0.2 | −0.1 | −0.2 |
| Residual, safe | +1.4 | +0.9 | 0.0 | −0.2 | −0.5 |
| SlipMPC, failed | +2.6 | +3.3 | +3.9 | +4.0 | +3.7 |
| Residual, failed | +2.6 | +3.6 | +4.1 | +3.9 | +3.3 |

Its tires are linear and its road has the nominal friction, so it does not know that a sliding axle has nothing more to give.

**It is worse where the grip is already in use.** Failed yaw pushes:

| | SlipMPC | Residual |
| --- | --- | --- |
| Middle of the straight | 45% | 32% |
| 10 m before the corner | 57% | 44% |
| Up to 25% of the rear grip in use when it comes | 38% | 23% |
| More than 25% | 68% | 59% |

Before the corner, the cars that failed were braking at about 3 m/s² when the push came, the safe ones hardly at all.

**Which signal tells first?** The chance in percent that a signal is larger in a failed than in a safe run with the same speed, friction and size of push. 50 means that it tells nothing.

| | 0.05 s | 0.10 s | 0.15 s | 0.20 s | 0.25 s | 0.30 s |
| --- | --- | --- | --- | --- | --- | --- |
| Extra yaw rate | 63 | 74 | 71 | 74 | 51 | 42 |
| Sideslip | 67 | 71 | 73 | 72 | 72 | 84 |
| Slip angle, rear | 69 | 72 | 72 | 71 | 76 | 87 |
| Slip angle, front | 60 | 64 | 73 | 81 | 85 | 89 |
| Grip used, rear | 72 | 73 | 70 | 63 | 71 | 85 |
| Grip used, front | 67 | 68 | 74 | 84 | 89 | 93 |
| Slack of the MPC | 58 | 69 | 64 | 72 | 83 | 82 |
| Wheels against the rotation | 56 | 49 | 68 | 77 | 75 | 72 |
| Distance from the line | 53 | 51 | 48 | 45 | 43 | 45 |
| Distance to the wall | 51 | 50 | 48 | 45 | 43 | 42 |

Nothing tells for sure before 0.2 s. Then it is the grip used at the front. Front tires at their limit after the push are seen in 1 of 6,029 safe runs and in 1,893 of 4,195 failed ones. The wall and the distance from the line tell nothing in this time.

### 2. The line with room does not make the car less stable

The same push on L0 and on L1, all four speeds together. Rows: how it ends on L0. Columns: how it ends on L1.

| Residual, on L0 | Pushes | Safe on L1 | Wall | Spin | Far from the line | Off the track |
| --- | --- | --- | --- | --- | --- | --- |
| Safe | 3,813 | 3,698 | 21 | 43 | 42 | 9 |
| Wall | 2,337 | 982 | 895 | 374 | 62 | 24 |
| Spin | 1,188 | 16 | 72 | 1,069 | 23 | 8 |
| Far from the line | 273 | 74 | 8 | 20 | 168 | 3 |
| Off the track | 69 | 10 | 10 | 9 | 15 | 25 |

| SlipMPC, on L0 | Pushes | Safe on L1 | Wall | Spin | Far from the line | Off the track |
| --- | --- | --- | --- | --- | --- | --- |
| Safe | 900 | 888 | 1 | 1 | 9 | 1 |
| Wall | 1,084 | 347 | 556 | 141 | 34 | 6 |
| Spin | 424 | 0 | 22 | 398 | 0 | 4 |
| Far from the line | 104 | 13 | 2 | 7 | 79 | 3 |
| Off the track | 24 | 1 | 2 | 7 | 4 | 10 |

What becomes of the pushes that hit a wall on L0 depends on the speed:

| Wall on L0 | Pushes | Safe on L1 | Wall | Spin | Far from the line or off the track |
| --- | --- | --- | --- | --- | --- |
| SlipMPC, 8.4 m/s | 220 | 60% | 28% | 8% | 4% |
| SlipMPC, 10 m/s | 264 | 38% | 48% | 9% | 6% |
| SlipMPC, 12 m/s | 300 | 20% | 61% | 15% | 4% |
| SlipMPC, 14 m/s | 300 | 18% | 62% | 18% | 2% |
| Residual, 8.4 m/s | 357 | 83% | 11% | 2% | 4% |
| Residual, 10 m/s | 542 | 50% | 32% | 12% | 5% |
| Residual, 12 m/s | 688 | 31% | 46% | 20% | 4% |
| Residual, 14 m/s | 750 | 27% | 49% | 22% | 3% |

So L1 has 4 to 5 points more spins. **Diagnostic without walls:** the same pushes, driven on where a wall had ended them. These runs count for nothing else.

| | Pushes | Spins as driven, L0 → L1 | Points | Spins without walls, L0 → L1 | Points | Wall on L0 and spin on L1: also spin on L0 without walls |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | 2,536 | 424 → 554 | +5.1 [+3.7, +6.6] | 948 → 946 | −0.1 [−0.6, +0.5] | 133 of 141 |
| Residual | 7,680 | 1,188 → 1,515 | +4.3 [+2.7, +5.9] | 2,189 → 2,226 | +0.5 [−0.5, +1.7] | 333 of 374 |
| SlipMPC, 8.4 m/s | 636 | 30 → 49 | +3.0 [+1.1, +5.0] | 70 → 76 | +0.9 [0.0, +1.9] | 13 of 18 |
| SlipMPC, 10 m/s | 640 | 99 → 115 | +2.5 [+0.8, +3.9] | 214 → 206 | −1.2 [−2.2, −0.3] | 21 of 23 |
| SlipMPC, 12 m/s | 628 | 133 → 179 | +7.3 [+5.1, +9.7] | 307 → 309 | +0.3 [−1.0, +1.6] | 44 of 45 |
| SlipMPC, 14 m/s | 632 | 162 → 211 | +7.8 [+5.8, +10.0] | 357 → 355 | −0.3 [−1.6, +0.9] | 55 of 55 |
| Residual, 8.4 m/s | 1,920 | 40 → 43 | +0.2 [−0.3, +0.5] | 70 → 64 | −0.3 [−0.9, +0.2] | 3 of 7 |
| Residual, 10 m/s | 1,920 | 220 → 284 | +3.3 [+1.9, +4.8] | 393 → 419 | +1.4 [+0.1, +2.7] | 53 of 67 |
| Residual, 12 m/s | 1,920 | 436 → 561 | +6.5 [+3.9, +9.2] | 803 → 806 | +0.2 [−1.3, +1.9] | 129 of 137 |
| Residual, 14 m/s | 1,920 | 492 → 627 | +7.0 [+4.2, +9.8] | 923 → 937 | +0.7 [−0.8, +2.6] | 148 of 163 |

**The answer is B.** Without walls the lines are equal. In 466 of the 515 pushes that hit a wall on L0 and spin on L1, the car also spins on L0 once the wall is gone: the wall had only ended the run first. One number points the other way. With the residual at 10 m/s, L1 has 1.4 points more spins even without walls. That is below the 2 points set beforehand, and it is not there at the other speeds. L2 gives the same picture as L1.

**Do the runs differ before the wall?** Hardly. The same push on both lines, in the last instant that both runs have (medians; positive is the way the car was pushed):

| Ends on L0 → on L1 | Pushes | First of the two is over after | Not parted until then | Sideslip in rad, L0 / L1 | Extra yaw rate in rad/s | Rear grip in use |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC: wall → safe | 347 | 0.25 s | 93% | 0.03 / 0.05 | −0.8 / −0.8 | 0.84 / 0.85 |
| SlipMPC: wall → wall | 556 | 0.25 s | 82% | 0.33 / 0.33 | 1.4 / 1.4 | 0.99 / 0.99 |
| SlipMPC: wall → spin | 141 | 0.20 s | 84% | 0.38 / 0.37 | 2.7 / 3.0 | 0.99 / 0.99 |
| SlipMPC: spin → spin | 398 | 0.40 s | 72% | 0.91 / 0.90 | 2.6 / 2.7 | 0.97 / 0.97 |
| SlipMPC: safe → safe | 888 | 0.65 s | 90% | −0.06 / −0.06 | 0.7 / 0.7 | 0.53 / 0.52 |
| Residual: wall → safe | 982 | 0.30 s | 73% | −0.07 / −0.04 | −1.3 / −1.3 | 0.91 / 0.91 |
| Residual: wall → wall | 895 | 0.30 s | 62% | 0.38 / 0.39 | 0.8 / 0.9 | 0.99 / 0.99 |
| Residual: wall → spin | 374 | 0.30 s | 67% | 0.30 / 0.19 | −0.3 / −0.5 | 0.99 / 0.98 |
| Residual: spin → spin | 1,069 | 0.50 s | 55% | 0.87 / 0.85 | 2.0 / 2.0 | 0.97 / 0.97 |
| Residual: safe → safe | 3,698 | 0.65 s | 68% | 0.01 / 0.01 | 0.2 / 0.2 | 0.48 / 0.47 |

*Parted: more than 0.5 rad/s or 0.05 rad apart. The signals reach to 0.65 s.*

Cars that hit the wall on L0 but are safe on L1 were already coming back when they touched it: hardly any sideslip, and turning back. Cars that spin on L1 instead were already sliding by then, with 0.2 to 0.4 rad of sideslip and all of the rear grip in use, on both lines alike. In most cases the two runs had not even parted. The way the cars are lost is the same as well. At 8.4 / 10 / 12 / 14 m/s, SlipMPC never catches 29 / 53 / 63 / 66% of its failed pushes on L0 and 22 / 52 / 61 / 64% on L1, the residual 22 / 32 / 49 / 51% and 17 / 31 / 49 / 52%.

The same runs show how little the walls still matter:

| Pushes that hit a wall | | Safe without it | Spin without it | Far from the line or off the track |
| --- | --- | --- | --- | --- |
| SlipMPC, L0 | 1,084 of 2,536 | 38% | 48% | 14% |
| SlipMPC, L1 | 585 of 2,544 | 9% | 67% | 24% |
| SlipMPC, L2 | 585 of 2,544 | 8% | 68% | 24% |
| Residual, L0 | 2,337 of 7,680 | 45% | 43% | 12% |
| Residual, L1 | 1,006 of 7,680 | 8% | 71% | 22% |
| Residual, L2 | 1,003 of 7,680 | 9% | 71% | 21% |

On L0, four in ten of these cars would have come back if there had been no wall. On L1 it is one in twelve. The others had already lost the car before they reached the wall.

### 3. The steering is too slow, not too small

The unchanged controller, with one limit lifted from the push on. These are diagnostics: no real car can do this. Of the 173 drawn failed pushes it then saves:

| Lifted | Saved | Of all failed pushes, estimated | SlipMPC | Residual | Safe neighbours lost |
| --- | --- | --- | --- | --- | --- |
| No delay and no rate limit | 172 (99% [98, 100]) | 99% [98, 100] | 99% | 100% | 0 of 134 |
| No steering delay (20 ms) | 142 (82% [78, 87]) | 73% [65, 80] | 80% | 84% | 0 of 134 |
| No steering rate limit (3.2 rad/s) | 139 (80% [76, 85]) | 78% [73, 83] | 64% | 96% | 2 of 134 |
| Full friction | 114 (66% [59, 73]) | 72% [64, 79] | 66% | 66% | 2 of 134 |
| No walls | 11 (6% [2, 11]) | 4% [2, 6] | 8% | 4% | 0 of 134 |
| 0.8 instead of 0.42 rad of steering angle | 0 (0% [0, 0]) | 0% [0, 0] | 0% | 0% | 0 of 134 |
| MPC slip limits scaled by the true friction | 13 (8% [4, 12]) | 4% [1, 7] | 5% | 10% | 16 of 134 |

*A safe neighbour is lost if it is no longer safe. Eight of the 134 are safe but not yet back to normal after 4 s, already in the original runs, so that part is not asked of them.*

*Estimated: the drawn cases weigh every speed and friction level alike, but three quarters of the 4,195 failed pushes on L1 are at friction 0.6 and 0.65. This column weighs each group by its failed pushes. For the fixed rule of section 4 it can be checked: 27% estimated, 1,129 of 4,195 (27%) counted. Added after the results; the decisions use the drawn cases, as fixed beforehand.*

**With instant steering, the same controllers save 172 of 173**, on the same tires, the same road and at the same speed. So the grip would be enough, and their steering is good enough when it arrives in time. Either half does much of this: without the delay of 20 ms 82%, without the rate limit 80%. Turning the wheels from straight ahead to the limit takes 0.13 s, and the push is over after 0.1 s.

A larger steering angle saves nothing, although failed runs do reach the limit: by then the front tires slide already. The walls matter little on L1 (6%). Telling the MPC the true friction for its slip limits does not help either. It saves 13 and loses 16 safe neighbours.

This does not mean that faster steering is the only way. The next section keeps the real actuator.

### 4. Could the car have been saved?

Often, yes. Failed pushes of the 173 drawn ones that at least one try of a kind saves, from interval 1 (50 ms after the push begins) and with the real actuator:

| | Tries | Saved | Of all failed pushes, estimated | SlipMPC | Residual | With 16 tries |
| --- | --- | --- | --- | --- | --- | --- |
| R0, tiny random changes | 16 | 42 (24% [18, 31]) | 13% [8, 17] | 17% | 31% | 24% |
| R1, steering pulse | 32 | 88 (51% [43, 59]) | 35% [28, 42] | 46% | 56% | 45% |
| R2, braking | 16 | 47 (27% [22, 33]) | 17% [12, 21] | 16% | 38% | 27% |
| Accelerating (extra) | 2 | 58 (34% [27, 41]) | 15% [12, 19] | 27% | 40% | 34% |
| R3, pulse and braking | 36 | 79 (46% [36, 54]) | 33% [26, 40] | 42% | 49% | 34% |
| R4, search with steering | search | 115 (66% [60, 74]) | 53% [44, 61] | 63% | 70% | |
| R4, search with both | search | 114 (66% [59, 73]) | 49% [42, 57] | 58% | 73% | |
| **Any of them with steering alone** | | 117 (68% [60, 75]) | 55% [47, 63] | 63% | 72% | |
| **Any of them** | | 131 (76% [69, 82]) | 63% [55, 71] | 69% | 82% | |

*R1 to R4 pick the best try afterwards. "With 16 tries": what 16 of the tries, picked at random, would save, so that the kinds can be compared.*

![Left: failed yaw pushes that at least one try saves, by kind of intervention. Right: the share that the search saves falls from 86% when it begins with the push to 17% when it begins 0.4 s later](assets/phase2/step2c0_saved.png)

**Steering is what it takes.** A pulse or the search with steering alone saves 117 of 173 (68%), which means about 55% of all failed pushes on L1. For every push that some try saves from interval 1, there is also a try after which the car finishes the lap (of the safe neighbours, 133 of 134 finish it). But no single pulse is good for all: the best one, 0.3 rad for 0.1 s and then 0.1 s along the line, saves 25% and loses 15% of the safe neighbours.

**Braking makes it worse.** The same twelve pulses, without and with braking for as long:

| Braking | Saved without | Saved with | Points | At least one of the twelve |
| --- | --- | --- | --- | --- |
| 2 m/s² | 13.9% | 10.7% | −3.3 [−5.1, −1.2] | 85 → 77 of 173 |
| 4 m/s² | 13.9% | 6.6% | −7.4 [−10.1, −4.8] | 85 → 40 of 173 |
| 8 m/s² | 13.9% | 1.3% | −12.6 [−15.6, −9.7] | 85 → 9 of 173 |

Braking takes grip that the tires need sideways, and it moves load off the rear axle, which is the one that slides. Of the 47 cars that R2 saves, 36 are saved by its tries with 0 m/s², where the car stops braking for the corner.

**Accelerating can help, mostly on a good road.** It moves load onto the rear axle. The search with both channels saves 14 pushes that steering alone does not (+8 points), and all 14 plans begin by accelerating. The settings also hold two tries that accelerate at 4 m/s² while the controller steers, which the table of the protocol does not list. For 0.2 s it saves 32 of 32 failed pushes at friction 1.0, 24 of 45 at 0.8, 1 of 48 at 0.65 and none at 0.6. It also loses safe neighbours: 33 of 54 at friction 0.6 and 0.65, and 16 of 80 on the better roads. This is only an observation; nothing was predicted about it.

**When it has to begin.** Saved by the search, and by the best fixed rule, by the time of the first changed command after the push begins:

| First command | Steering and acceleration | SlipMPC | Residual | Steering alone | One fixed rule (below) |
| --- | --- | --- | --- | --- | --- |
| −200 ms | 147 (85% [79, 90]) | 80% | 90% | | |
| −100 ms | 136 (79% [71, 85]) | 75% | 82% | | |
| 0 ms | 149 (86% [80, 92]) | 84% | 88% | | |
| 50 ms | 114 (66% [59, 73]) | 58% | 73% | 66% | 42% |
| 100 ms | 101 (58% [52, 65]) | 49% | 67% | 63% | 36% |
| 150 ms | 104 (60% [53, 67]) | 53% | 67% | 63% | 34% |
| 200 ms | 86 (50% [43, 57]) | 42% | 57% | | 7% |
| 300 ms | 55 (32% [24, 40]) | 25% | 38% | | 8% |
| 400 ms | 29 (17% [9, 25]) | 10% | 23% | | |

A car cannot know about the push before 50 ms. Beginning with the push instead would save 20 points more. After that there is more time than I expected: at 200 ms half of the cars can still be saved, at 400 ms one in six. That holds for a search that knows everything. A simple rule has to begin within 150 ms.

**Speed and friction.** The search, from 50 ms unless noted:

| | Failed pushes | Steering | Both | Both, from 100 ms | Both, from 200 ms | Steering, no delay and no rate limit |
| --- | --- | --- | --- | --- | --- | --- |
| 8.4 m/s | 33 | 82% | 88% | 64% | 70% | 100% |
| 10 m/s | 44 | 77% | 73% | 75% | 55% | 100% |
| 12 m/s | 48 | 60% | 54% | 48% | 40% | 96% |
| 14 m/s | 48 | 52% | 56% | 50% | 42% | 92% |
| Friction 0.6 | 48 | 42% | 33% | 29% | 17% | 96% |
| Friction 0.65 | 48 | 54% | 54% | 38% | 38% | 92% |
| Friction 0.8 | 45 | 87% | 91% | 89% | 69% | 100% |
| Friction 1.0 | 32 | 94% | 97% | 91% | 91% | 100% |

How fast the car turns when the push ends says most about what is still possible. *Added after the results, exploratory:*

| Extra yaw rate at 0.1 s | Pushes on L1 | Failed at friction 0.6 and 0.65 | At 0.8 and 1.0 | Drawn ones that steering alone saves at 0.6 and 0.65 | At 0.8 and 1.0 |
| --- | --- | --- | --- | --- | --- |
| Up to 3.5 rad/s | 5,641 | 34% | 7% | 15 of 17 | 21 of 21 |
| 3.5 to 4 rad/s | 2,368 | 69% | 23% | 28 of 41 | 18 of 19 |
| 4 to 4.5 rad/s | 1,440 | 98% | 71% | 5 of 23 | 29 of 32 |
| Above 4.5 rad/s | 775 | 100% | 100% | 0 of 15 | 1 of 5 |

On good roads, steering can save nearly every car up to 4.5 rad/s. On slippery roads it gets rare above 4 rad/s. Above 4.5 rad/s even all tries together save only 5 of the 20 drawn cars, faster steering 14. That is 18% of all failed pushes, nine in ten of them at 12 and 14 m/s.

**The reason of each failed push,** the first one that applies:

| | All | SlipMPC | Residual | 8.4 m/s | 10 m/s | 12 m/s | 14 m/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unstable: small random changes save it | 3 | 3 | 0 | 1 | 1 | 0 | 1 |
| Other steering would have done | 114 | 49 | 65 | 26 | 34 | 29 | 25 |
| Steering and braking would have done | 14 | 5 | 9 | 4 | 2 | 4 | 4 |
| Only with faster steering | 36 | 24 | 12 | 2 | 7 | 13 | 14 |
| Only at the push itself | 1 | 0 | 1 | 0 | 0 | 0 | 1 |
| Only before the push | 2 | 0 | 2 | 0 | 0 | 2 | 0 |
| Not found | 3 | 2 | 1 | 0 | 0 | 0 | 3 |

*"Steering and braking" is the name that the protocol gave this group. In fact all 14 of these plans begin by accelerating.*

![Three failed pushes with their path, yaw rate, sideslip and front wheels: the search turns the wheels back after 0.2 s and briefly to the other side, the original runs keep them turned or come back too late](assets/phase2/step2c0_examples.png)

*The first drawn case of each kind that the search with steering alone saves. Blue or orange: the original run, in the colour of its controller. "Rule": the best fixed rule, see below.*

In all three, everybody first steers against the rotation as fast as the wheels can turn. The difference comes at 0.2 s. The search turns the wheels back at full speed and briefly to the other side, so that it also catches the swing back. The controllers keep the wheels turned (left and right) or lose the car on the swing back (middle).

**What a car can know.** The search once more, from 100 ms, when the push is over, with steering alone. This time it knows nothing of the push and believes in one friction for all roads. Its plan over 0.5 s is driven once, without corrections:

| True friction | Failed pushes | Saved by the first plan that knows everything | Believes 0.6 | Believes 1.0 |
| --- | --- | --- | --- | --- |
| 0.6 | 48 | 12 | 12 | 0 |
| 0.65 | 48 | 23 | 0 | 0 |
| 0.8 | 45 | 31 | 3 | 8 |
| 1.0 | 32 | 26 | 0 | 26 |
| All | 173 | 92 | 15 | 34 |

Not knowing of the push costs nothing once it is over. Not knowing the friction costs most of it. *Added after these results, exploratory:* the 92 pushes in the third column again, with plans made for a friction that is wrong by a little ([step2c0_friction.py](../results/phase2/step2c0_friction.py)). Saved:

| True friction | Pushes | −0.05 | −0.02 | −0.01 | Right | +0.01 | +0.02 | +0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 12 | 8% | 8% | 8% | 100% | 17% | 8% | 8% |
| 0.65 | 23 | 0% | 0% | 13% | 100% | 48% | 30% | 0% |
| 0.8 | 31 | 29% | 35% | 48% | 100% | 71% | 61% | 39% |
| 1.0 | 26 | 23% | 35% | 42% | 100% | 77% | 54% | 35% |
| All | 92 | 17% | 23% | 33% | 100% | 60% | 45% | 24% |

The plans that the search finds ride on the limit of the grip and have nothing to spare. A controller that looks again every 50 ms depends on the friction less, but how much less was not tested.

**The skid gives the friction away.** *Also added, exploratory:* once the push is over, the model of the car can work out from the state and the commands what the yaw rate and the sideslip will be 50 ms later, for each friction. The friction that fits best is the estimate ([step2c0_skid.py](../results/phase2/step2c0_skid.py)). This was only calculated from the recorded signals, no car was driven with it. Error over all 4,195 failed pushes on L1, noise and tires as in [step 2A-1](phase2_step2a1.md):

| | Median, seen until 0.15 s | 90% are within | Median, until 0.20 s | 90% are within |
| --- | --- | --- | --- | --- |
| Exact signals | 0 | 0 | 0 | 0 |
| Small noise | 0.015 | 0.035 | 0.010 | 0.030 |
| Small noise, tires 5% stiffer than assumed | 0.015 | 0.045 | 0.015 | 0.045 |
| Small noise, tires 5% softer than assumed | 0.020 | 0.045 | 0.015 | 0.040 |
| Medium noise | 0.055 | 0.145 | 0.045 | 0.130 |

In ordinary laps, ±0.05 takes 11 s at friction 0.6 and 50 s at 0.8, with small noise. In a skid 50 ms are enough, because both axles use all of their grip. Waiting for it costs little: from 150 ms the search with steering alone saves as many cars as from 100 ms (63%). So the friction has to be known, but not before the push.

**One rule for all.** From the first warning on, a fixed rule takes over the steering until the car is calm again. It has no search, no choice afterwards and does not know the friction. On the drawn cases:

| Steering | Braking at 4 m/s² | Failed pushes saved | Of all, estimated | Friction 0.6 | 0.65 | 0.8 | 1.0 | Safe neighbours lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The controller's steering, + 0.03 s | no | 47 (27%) | 16% [10, 21] | 12% | 23% | 40% | 38% | 14 (10%) |
| The controller's steering, + 0.06 s | no | 39 (23%) | 14% [9, 20] | 10% | 21% | 29% | 34% | 19 (14%) |
| The controller's steering, + 0.1 s | no | 34 (20%) | 13% [8, 19] | 8% | 19% | 24% | 31% | 25 (19%) |
| Wheels where the car is moving | no | 72 (42%) | 27% [21, 33] | 15% | 29% | 64% | 69% | 17 (13%) |
| Wheels where the car is moving, + 0.05 s | no | 34 (20%) | 8% [5, 11] | 4% | 19% | 24% | 38% | 43 (32%) |
| The controller's steering, + 0.03 s | yes | 20 (12%) | 9% [5, 14] | 2% | 4% | 20% | 25% | 55 (41%) |
| The controller's steering, + 0.06 s | yes | 23 (13%) | 9% [5, 15] | 4% | 6% | 20% | 28% | 55 (41%) |
| The controller's steering, + 0.1 s | yes | 21 (12%) | 5% [3, 8] | 4% | 2% | 18% | 31% | 55 (41%) |
| Wheels where the car is moving | yes | 32 (18%) | 11% [7, 15] | 6% | 6% | 27% | 44% | 39 (29%) |
| Wheels where the car is moving, + 0.05 s | yes | 20 (12%) | 6% [3, 10] | 2% | 2% | 20% | 28% | 67 (50%) |

*"+ 0.03 s": that much more angle against the rotation, in rad per rad/s.*

The best setting is the plainest one. It points the front wheels where the car will be moving 0.05 s later. The front tires then push to neither side, and the rear tires can catch the car. All five settings lose with braking. Both halves of the tracks choose this setting for the other half.

On every yaw push on L1, and on the side pushes at 10 m/s, each half of the tracks judged with the setting that the other half has chosen:

| | Pushes | Failed, without → with the rule | Change | Saved | Newly failed | Points |
| --- | --- | --- | --- | --- | --- | --- |
| Yaw pushes, all, without braking | 10,224 | 4,195 → 3,345 | −20% | 1,250 | 400 | −8.3 [−10.8, −5.1] |
| Yaw pushes, SlipMPC, without braking | 2,544 | 1,295 → 950 | −27% | 416 | 71 | −13.6 [−16.2, −10.4] |
| Yaw pushes, Residual, without braking | 7,680 | 2,900 → 2,395 | −17% | 834 | 329 | −6.6 [−9.6, −3.0] |
| Yaw pushes, all, with braking | 10,224 | 4,195 → 5,108 | +22% | 643 | 1,556 | +8.9 [+6.2, +12.1] |
| Yaw pushes, SlipMPC, with braking | 2,544 | 1,295 → 1,306 | +1% | 180 | 191 | +0.4 [−3.4, +4.7] |
| Yaw pushes, Residual, with braking | 7,680 | 2,900 → 3,802 | +31% | 463 | 1,365 | +11.7 [+8.5, +15.3] |
| Side pushes, all, without braking | 2,560 | 133 → 137 | +3% | 24 | 28 | +0.2 [−0.8, +1.3] |
| Side pushes, SlipMPC, without braking | 640 | 85 → 73 | −14% | 21 | 9 | −1.9 [−4.1, +0.5] |
| Side pushes, Residual, without braking | 1,920 | 48 → 64 | +33% | 3 | 19 | +0.8 [−0.1, +2.0] |
| Side pushes, all, with braking | 2,560 | 133 → 134 | +1% | 25 | 26 | 0.0 [−0.8, +0.9] |
| Side pushes, SlipMPC, with braking | 640 | 85 → 73 | −14% | 21 | 9 | −1.9 [−4.1, +0.5] |
| Side pushes, Residual, with braking | 1,920 | 48 → 61 | +27% | 4 | 17 | +0.7 [0.0, +1.5] |

**It removes 20% of the failed yaw pushes, net of new ones.** The mark set beforehand was 25%, so this simple rule is not enough. With braking it makes things worse by 22%.

It works best at low speed. *This split was not planned:*

| Failed yaw pushes, without → with the rule | 8.4 m/s | 10 m/s | 12 m/s | 14 m/s | Today's Phase I (L0, 8.4 m/s) |
| --- | --- | --- | --- | --- | --- |
| SlipMPC | 22 → 8% | 45 → 30% | 66 → 52% | 71 → 60% | 42% |
| Residual | 7 → 4% | 31 → 21% | 54 → 46% | 59 → 53% | 23% |

At 10 m/s it removes a third. The residual then fails about as many of these pushes as today's Phase I on the same tracks, and so does each of its three seeds (21 to 22% against 21 to 23%). What the rule does to normal laps and disturbed starts was not tested.

**The suspected causes, one by one:**

| Suspected cause | What was tried or seen | Verdict |
| --- | --- | --- |
| Too little grip | Full friction saves 66%. But instant steering saves 99% on the same road | Makes it harder, is not the limit |
| Rear tires at their limit | In 86 to 97% of the failed pushes and in 6 to 24% of the safe ones | This is how the car is lost, not why |
| Too much yaw rate | Above 4.5 rad/s when the push ends, all 775 pushes fail and steering alone saves 1 of 20 drawn ones. Below 3.5 rad/s, 7% fail on good roads and 34% on slippery ones | Decides about a fifth of the failed pushes |
| Steering angle too small | Twice the angle saves nothing | No |
| Steering too slow | Without the rate limit 80% are saved | **Yes** |
| Delay of 20 ms | Without it 82% are saved | **Yes** |
| Too little or wrong correction | Another steering command would have saved 68% with the real actuator. The controllers never steer the wrong way and react in the first interval they can, but hold on for too long | **Yes** |
| Tire model of the MPC | Expects 3 to 4 rad/s more effect per interval than the sliding tires have | Likely the reason for holding on. Not tested |
| Too little room | Without walls 6% more are safe on L1 | No, on the lines with room |

### 5. Recovery map: only the pilot

The pilot has 49 states for each of two speeds and two friction levels, on the straight before C7 of Catalunya, which has the most room (0.8 m to the closer wall). The search brings the car back from 46 of 196 states (23%), the better controller from 34 (17%). That is 6 points more. The protocol asks for 10, so **the full grid was not driven**.

![Recovery map of the pilot: the car comes back from up to 23 of 49 states at 8.4 m/s and friction 1.0, and from 1 to 3 at 14 m/s and friction 0.6; the search adds a rim of states around those of the controllers](assets/phase2/step2c0_map.png)

*Coloured: the car comes back and stays safe. An empirical map for this place, these conditions and this search budget, not a region of attraction. A force and a moment during 50 ms bring the car into each state.*

| Comes back | States | SlipMPC | Residual, s0 | Search, steering | Search, steering and acceleration |
| --- | --- | --- | --- | --- | --- |
| 8.4 m/s, friction 0.6 | 49 | 18% | 18% | 22% | 22% |
| 8.4 m/s, friction 1.0 | 49 | 31% | 33% | 35% | 47% |
| 14 m/s, friction 0.6 | 49 | 2% | 6% | 2% | 2% |
| 14 m/s, friction 1.0 | 49 | 10% | 12% | 20% | 22% |

Three things can be seen even so:

- **Speed and friction change the map much more than the controller does.** At 8.4 m/s and friction 1.0 the car comes back from 15 to 23 states, at 14 m/s and friction 0.6 from 1 to 3.
- **Nothing tested saves a state with 0.6 rad of sideslip.** With 0.4 rad it works only at 8.4 m/s and friction 1.0, and only if the nose already turns back towards the line.
- **These states are about room as much as about stability.** 62% of the states that the controllers lose end at a wall, because a car with 0.4 rad of sideslip at 8.4 m/s moves sideways at more than 3 m/s. Of the failed yaw pushes on L1, 38% end at a wall.

### Hypotheses

| | Hypothesis | Result | Shown |
| --- | --- | --- | --- |
| Y1 | The grip and the steering are enough | steering alone saves 117 of 173 (68% [60, 75]) | yes |
| Y2 | The time to act is short | from interval 1: 114, from interval 4: 86 of 173 | no |
| Y3 | Braking adds little | with braking or accelerating 131, steering alone 117 of 173 (+8.1 points) | no |
| Y4 | The controller lacks steering speed, not angle | instant steering saves 172 of 173 (99%), a larger angle 0 | yes |
| Y5 | The line with room does not make the car less stable | spins without walls, L1 against L0: SlipMPC −0.1 [−0.6, +0.5] points, residual +0.5 [−0.5, +1.7] points | yes |
| Y6 | A simple rule is not enough | without braking: 4,195 → 3,345 failed yaw pushes (−20%), side pushes +0.2 points | yes |
| Y7 | The friction need not be known | from interval 2, steering alone, first try: 92 of 173 with all knowledge; 15 believing friction 0.6, 34 believing friction 1.0 | no |

**What follows, by the rules fixed beforehand:**

- **A simple stability rule: no.** It removes 20% of the failed yaw pushes, a quarter was asked for.
- **A stability controller that knows the tire curve: not shown.** It would have needed Y1 and Y7, and Y7 does not hold. The plans need the friction. That the skid itself could deliver it was only looked at afterwards.
- **A learned recovery policy: worth a try.** The search with steering alone saves 66% of the drawn pushes, the best fixed rule 42%. That is 25 points more, 20 were asked for. But the search knows the friction to the last digit. So this is the room there is, not what a policy would reach.

### What to keep in mind

- **Development tracks only.** The drawn cases, the rule and the map come from the four tracks on which the lines and speeds were chosen. The validation tracks were used for none of this, the final test tracks for nothing at all.
- **The drawn cases are not an average of all failures.** Up to 6 were taken from each speed and friction level, so slippery roads and high speeds weigh as much as the rest. Shares of the 173 are for comparing interventions, not failure rates.
- **"Saved" means that a try picked afterwards worked.** Only the fixed rule had to decide by itself. The search knows the push, the friction and the exact model of the car. Its plans have nothing to spare, and a small error in the friction breaks them.
- **"Not found" is not "impossible".** The search is finite. It shows in the numbers: from 50 ms, steering and acceleration together save one push less than steering alone, although they could do everything that steering alone can.
- **The causes are tested only where something was changed.** That faster steering, other steering or no braking saves cars was tried. That the MPC's linear tires make it hold the wheels too long is my reading of the signals; no MPC with another tire model was driven.
- **One simulator.** Single-track car, no load transfer from side to side, no roll, exact measurements. On a real car the same pulse would have to work with noise and a softer chassis.

**Not planned, added on the way:**

- Eight undisturbed laps on L1 at 14 m/s (Austin and Silverstone, SlipMPC and s0, friction 0.6 and 0.8) were driven before the protocol was written, to choose the warning level. SlipMPC spun in one of them. They are missing from "Known before this was written".
- The settings hold two tries that accelerate. The protocol's table does not list them, but Y3 counts them.
- After the results I added: the estimates for all failed pushes, the split by yaw rate at 0.1 s, the grip in use before the push, plans for a slightly wrong friction, the friction from the skid, and the fixed rule by speed. These are exploratory, and no decision rests on them.

### Reproduce

```bash
for part in audit walls limits actions search rule rule_delay rule_all examples; do PYTHONPATH=. uv run python results/phase2/step2c0_run.py $part; done
```

```bash
PYTHONPATH=. uv run python results/phase2/step2c0_run.py map --pilot
```

```bash
PYTHONPATH=. uv run python results/phase2/step2c0_friction.py && PYTHONPATH=. uv run python results/phase2/step2c0_skid.py
```

```bash
PYTHONPATH=. uv run python results/phase2/step2c0_analysis.py
```

The first command takes two to three hours on a laptop with ten cores. The tables of this page are checked against the data by

```bash
uv run python results/phase2/check_step2_reports.py step2c0
```
