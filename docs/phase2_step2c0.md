# Phase II, step 2C-0: what limits recovery from a yaw push?

*Protocol only so far. No intervention has been driven on the drawn cases yet.*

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
