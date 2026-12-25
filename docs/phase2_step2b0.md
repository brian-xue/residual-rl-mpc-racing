# Phase II, step 2B-0: a line with more room to the walls

The [decision summary](phase2_decision_summary.md) proposed a small test. The rule that blocks a higher top speed is about disturbed starts, and most of the extra failures end at a wall the line passes closely. So: does a line with more room let the 10 m/s plan keep Phase I robustness, and what does the room cost?

**Answer: yes, on the four development tracks.**

- **The rule is met.** With at least 35 cm of room wherever the car is fast, the 10 m/s plan stays within every step 1 limit, for the residual with all three seeds and for SlipMPC. It laps 6.1% faster than today's Phase I. The room itself costs 0.3 points.
- **It fails less often than today.** Each residual seed fails 5 of 400 raw disturbed starts. Today's Phase I fails 16 to 19, and the same 10 m/s plan on the Phase I line 25 to 32.
- **Room helps against walls, not against spins.** For a car that is pushed while driving, the new line makes up for the higher speed on average. After a push that turns the car, it still fails more often than today: in 31% of the cases instead of 23% with the residual, on straights and before corners.
- **It is not confirmed.** The idea came from these same tracks, so they cannot confirm it. Phase I stays the baseline. *(The [validation tracks](phase2_step2b0_val.md) have been driven since.)*

![One corner exit with a car on each line, and the room to the closer wall along the lap: the new line keeps at least 35 cm wherever it is required](assets/phase2/step2b0_line.png)

## Protocol

Written before anything was judged. Settings: [configs/phase2_step2b0.yaml](../configs/phase2_step2b0.yaml), code: [`pilot.room`](../pilot/room.py), lines: [benchmarks/phase2_step2b0/](../benchmarks/phase2_step2b0/manifest.json).

**One new line per development track.** It is the Phase I line, moved sideways:

- *Room.* Wherever the 10 m/s plan drives faster than 8.4 m/s, and on the next 10 m, a car on the line could be moved at least 35 cm to either side before it touches a wall. The proposal did not have the 10 m. They are there because a disturbed car hits the wall further on, and they cost nothing.
- *Elsewhere* the new line is never closer to a wall than the Phase I line, unless 35 cm remain.
- *Shape.* Of all lines with that room, it is the one whose curvature changes least against the Phase I line, so corners stay almost as they were.

| | Austin | Catalunya | Silverstone | Spielberg |
| --- | --- | --- | --- | --- |
| Share of the lap that needs the room | 58% | 68% | 78% | 80% |
| … where the Phase I line has less than 35 cm | 61% | 47% | 47% | 52% |
| Least room there, Phase I line → new line | 9 → 37 cm | 23 → 37 cm | 9 → 37 cm | 9 → 37 cm |
| Moved by, largest / mean | 35 / 12 cm | 15 / 6 cm | 29 / 14 cm | 34 / 15 cm |
| Planned lap time at 8.4 m/s, against Phase I | +0.3% | +0.1% | +0.2% | +0.5% |
| Planned time saved at 10 m/s, Phase I line → new line | 4.7 → 4.4% | 5.6 → 5.6% | 7.3 → 7.0% | 7.9 → 7.4% |

The rule was chosen by looking at room and planned lap times of a few variants, before anything was driven on them. A new minimum-curvature line with the same room ([`pilot.line`](../pilot/line.py)) would be planned about 0.6 points slower.

**Everything else is the benchmark.** SlipMPC and the three frozen residual seeds, the 8.4 and 10 m/s plans, the four friction levels, and the starts, disturbed starts, flying laps and timing gates of step 1. Places are fixed on the map: a start moves to the nearest point of the new line, at most 35 cm away. A disturbed start keeps its offsets from the line, its heading and speed errors and its friction. No start breaks the benchmark's rules for valid starts on the new lines.

**Rule.** "Today's Phase I" is the same controller with the Phase I plan on the Phase I line, from the [step 1](phase2_step1.md) runs. The answer is **yes** if the 10 m/s plan on the new line, for the residual with all three seeds,

1. has no more unsafe laps than today's Phase I at any friction level,
2. has at most 4 more failed starts of 400 in P2-screened, and at most 4 more in P2-raw,
3. has no more failed flying-lap runs, and
4. saves at least 3% on flying laps.

SlipMPC is judged in the same way and reported. A yes means that this direction is worth more work. It does not replace the baseline: the idea came from these same four tracks, so they cannot confirm it.

**Expectations**

| | Expectation | Counts as shown if |
| --- | --- | --- |
| R1 | The room costs little time | at 8.4 m/s, flying laps on the new line are at most 0.5% slower than today's Phase I, for every controller |
| R2 | With it, the 10 m/s plan keeps Phase I robustness | the answer above is yes |
| R3 | The room is the reason | with the residual at 10 m/s, at least 80% of the net drop in failed P2-raw starts from the Phase I line to the new line is at starts where the Phase I line is fast (plan above 8.4 m/s) and has a wall within 35 cm in the next 10 m |
| R4 | It also helps a car that is pushed while driving | at 10 m/s, the [step 1.5](phase2_step15.md) pushes on the straight and 10 m before the corner fail less often on the new line than on the Phase I line, by at least 1 point with a 95% interval below zero, for SlipMPC and every seed |

R4 matters because a P2 offset is measured from the line. A line further from the wall moves the disturbed car away from the wall too. A push is the same force at the same place, whatever the line is.

**Diagnostics without a rule.** 16 more undisturbed laps per track at friction 0.6, as in step 1; the pushes at all five places; the [fixed-action screen](phase2_benchmark.md#two-sets-of-disturbed-starts) on both lines, which involves no controller; and the policy inputs outside the training range.

**Cost.** The smoke test drove SlipMPC on Austin (laps, flying laps, disturbed starts) and the pushes at the first corner of each track. It was read for speed and data quality; it also showed that SlipMPC's normal laps on Austin were safe. Expected with 8 workers: about 10 minutes for laps, disturbed starts, flying laps and extra laps, and 15 to 25 minutes for 25,600 pushes.

## Results

384 laps, 3,464 disturbed starts, 128 flying-lap runs, 512 extra laps and 25,600 pushes, 35 minutes in all. The lines, the rule and the analysis were committed before any result was read. Two descriptive tables came later and decide nothing: how pushes end, and pushes by the room of the Phase I line.

"Today's Phase I" is 8.4 m/s on the Phase I line. Residual values are for seeds s0/s1/s2, its lap time is that of the slowest seed.

| Controller, plan, line | Unsafe laps, of 48 | P2-screened, of 400 | P2-raw, of 400 | Failed flying-lap runs, of 16 | Flying laps against today | Within the rule |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC, today's Phase I | 3 | 9 | 24 | 1 | – | – |
| SlipMPC, 10 m/s, Phase I line | 3 | 23 | 44 | 1 | 6.5% faster | no: P2-screened, P2-raw |
| SlipMPC, 8.4 m/s, new line | 0 | 4 | 7 | 0 | 0.3% slower | yes |
| **SlipMPC, 10 m/s, new line** | 0 | 10 | 14 | 0 | 6.2% faster | **yes** |
| Residual, today's Phase I | 0/0/0 | 2/4/5 | 16/19/16 | 0/0/0 | – | – |
| Residual, 10 m/s, Phase I line | 0/0/0 | 6/10/9 | 25/32/30 | 0/0/0 | 6.4% faster | no: P2-screened, P2-raw |
| Residual, 8.4 m/s, new line | 0/0/0 | 1/1/1 | 4/4/4 | 0/0/0 | 0.3% slower | yes |
| **Residual, 10 m/s, new line** | 0/0/0 | 2/2/2 | 5/5/5 | 0/0/0 | 6.1% faster | **yes** |

*The 3% in the rule apply to 10 m/s only. SlipMPC's lap time leaves out Austin at friction 0.6, where today's Phase I crashes.*

![Failed disturbed starts per controller: at 10 m/s the new line has fewer than today's Phase I in P2-raw and about as many in P2-screened, the Phase I line has more in both](assets/phase2/step2b0_failures.png)

- **Residual.** Against today, 12 to 15 starts are saved per seed and one is lost. It is the same one for every seed and for SlipMPC (Catalunya, friction 0.6). The gain is on the better roads: 12 failures of 900 instead of 48 at friction 0.65 and above, 3 of 300 as before at 0.6.
- **SlipMPC passes on the total, not at every friction level.** It saves 18 raw starts and loses 8, and 7 of the 8 are at friction 0.6. There it fails 9 of 100 instead of 4. Five of the eight slide off the line or the track, only three hit a wall.
- **SlipMPC's crash on ordinary laps is gone.** Today it hits the wall at Austin S2 at friction 0.6, in 3 of 48 laps and 9 of the 64 extra ones. On the new line it never does, at either speed. The wall at the exit now begins 26 cm beside a car on the line instead of 14, and the sliding car passes it with 6 to 9 cm to spare. That is narrow.

| | Expected | Found | Shown |
| --- | --- | --- | --- |
| R1 | At 8.4 m/s, at most 0.5% slower | 0.26% slower, slowest controller | yes |
| R2 | The residual meets the rule at 10 m/s | all three seeds | yes |
| R3 | At least 80% of the avoided failures where the Phase I line is fast and near a wall | 88% | yes |
| R4 | Pushes on the straight and before the corner fail less often, by at least 1 point | 10 to 21 points, every interval below zero | yes |

### Where the failures went

Failed raw starts: today's Phase I / 10 m/s on the Phase I line / 10 m/s on the new line.

| The Phase I line at the start | Starts | SlipMPC | Residual, three seeds together |
| --- | --- | --- | --- |
| Fast, wall within 35 cm in the next 10 m | 158 | 12 / 28 / 4 | 30 / 66 / 3 |
| Fast, no wall that near | 44 | 1 / 4 / 3 | 0 / 1 / 0 |
| Not faster than 8.4 m/s | 198 | 11 / 12 / 7 | 21 / 20 / 12 |

With the residual, the higher speed adds failures almost only near walls (30 → 66), and there the new line leaves 3.

Part of this is by design. A disturbed start keeps its offset from the line, so a line further from the wall also moves the start away from it. The 103 saved starts begin 39 cm from the nearest wall instead of 11 cm (median). The fixed-action screen shows it without any controller: at 10 m/s, 3 of the 400 raw starts fail it instead of 26. The rule judges the whole system, and the line is part of it. Still, the pushes are the harder test.

### Pushed while driving

The same push at the same place on the map, on whichever line the car is driving. Failed runs, change in percentage points with the 95% interval over corners.

| Place, controller | Failed today | 10 m/s, Phase I line, against today | 10 m/s, new line, against today | New line against Phase I line, at 10 m/s |
| --- | --- | --- | --- | --- |
| Straight and approach, SlipMPC | 32.4% | +16.7 [+13.3, +20.4] | -3.5 [-12.2, +5.5] | -20.0 [-26.3, -13.7] |
| Straight and approach, s0 | 16.2% | +15.8 [+13.4, +18.1] | +5.5 [+0.2, +10.7] | -10.3 [-14.6, -6.2] |
| Straight and approach, s1 | 18.1% | +11.5 [+8.1, +15.0] | -2.0 [-10.7, +6.2] | -13.4 [-19.9, -7.6] |
| Straight and approach, s2 | 21.9% | +11.8 [+9.6, +14.2] | -9.0 [-17.3, -0.8] | -20.8 [-27.7, -13.8] |
| Corner, SlipMPC | 30.7% | +2.8 [+1.3, +4.6] | -3.8 [-7.5, -0.4] | -6.6 [-10.3, -3.3] |
| Corner, residual, all seeds | 22.9% | +1.4 [+0.7, +2.1] | -3.0 [-5.1, -1.2] | -4.4 [-6.5, -2.4] |
| All five places, SlipMPC | 31.4% | +8.4 [+6.5, +10.4] | -3.7 [-8.3, +1.1] | -12.0 [-15.9, -8.2] |
| All five places, residual, all seeds | 21.2% | +6.0 [+4.8, +7.3] | -2.5 [-5.9, +0.7] | -8.6 [-11.3, -5.9] |

Taken over all places, 10 m/s on the new line is about level with today. One seed is not: s0 fails 5.5 points more often than today on the straight and before the corner.

**What is left are pushes that turn the car.** How the runs end on the straight and before the corner, at a wall / in a spin / off the line or track:

| Push, controller | Today's Phase I | 10 m/s, Phase I line | 10 m/s, new line |
| --- | --- | --- | --- |
| Side, SlipMPC | 22 / 0 / 0% | 33 / 2 / 3% | 4 / 7 / 3% |
| Side, residual | 15 / 0 / 0% | 18 / 0 / 1% | 1 / 0 / 1% |
| Yaw, SlipMPC | 35 / 5 / 3% | 41 / 15 / 4% | 21 / 18 / 7% |
| Yaw, residual | 19 / 2 / 2% | 28 / 11 / 5% | 10 / 15 / 6% |

At the 34 places where the Phase I line comes within 35 cm of a wall in the next 10 m, side pushes now fail 13 to 15 points less often than today. Yaw pushes fail about as often with SlipMPC and 7 points more often with the residual [-0.5, +15.0]. At the 6 places that already had room, the new line changes nothing, and 10 m/s fails 17 to 23 points more yaw pushes than today.

### Ordinary laps

- **Time.** The measured lap times follow the planned ones: within 0.02 points on every track, for every controller.
- **Distance to walls.** On flying laps at 10 m/s with the residual, the closest wall in a sector is 46 cm away instead of 34 (median).
- **Policy inputs.** On the Phase I line, the distance to the left wall is outside the range the policy has seen in training in 10 to 18% of the steps. On the new line it is below 1%. At 10 m/s the speed is still outside that range in 40 to 45% of the steps, on both lines.

### What is still close

Five raw starts fail for all four controllers. Four of them also fail today. They are at Austin C5 and Spielberg C6, where the line passes a wall at 10 cm. The 10 m/s plan is not faster than 8.4 m/s there, so the rule for the line asks for nothing. Austin C5 is now also the tightest place on ordinary laps: 6 cm with the residual and 2 cm with SlipMPC, at friction 0.6. A next version of the line should give those exits room as well.

## Checks

- **A second program.** [step2b0_check.py](../results/phase2/step2b0_check.py) drives 288 disturbed starts again and measures the start and the distance to the walls with its own code. 287 end as in the benchmark. The other one, on the Phase I line, passes a wall with 1 mm to spare. The walls are the same for both lines, every crash ends in contact, and no other run touches a wall.
- **Same program, old line.** All disturbed starts were driven once more through the program of this test, but with the Phase I line (`--old-line`). The failures of step 1 come back: 44 with SlipMPC and 25/32/30 with the residual at 10 m/s. 3,461 of 3,464 starts end the same way, the other three graze a wall in one of the two runs. So the program itself does not make the starts easier.
- **Rule.** The judging code is [tested](../tests/test_phase2.py) at every limit, just met and just missed.
- **Tables.** [check_step2_reports.py](../results/phase2/check_step2_reports.py) compares this page with the [generated tables](../results/phase2/step2b0_tables/).

## What this does not show

- **Other tracks.** All of this comes from the four tracks that suggested it. In step 1, the pattern of failures near walls [did not repeat](phase2_step1.md) on the validation tracks, so the line could help less there.
- **Other room.** 35 cm was set beforehand and is the only value driven. 14 m/s was not driven.
- **Walls in corners.** As in all of Phase I, the simulator has walls along straights and open run-off in corners. The new line needs its room only there.
- **The real world.** Simulation only, one tire model, constant friction within a run, exact state for the controllers.

## Next

The answer is yes, so the direction is worth more work. The next step would be the six validation tracks: lines from the same rule, unchanged, and the same limits. They were already used in step 1, so they can support the result but are not an untouched test. The 14 m/s plan could be driven along with it, because it is faster than Phase I at the same places. After that, the remaining problem is a car that is turned by a hit at high speed. None of this has been started.

## Commands

```bash
uv run python -m pilot.room check
```

```bash
uv run python -m pilot.room run laps p2 stints starts screen pushes --out runs/room
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_analysis.py
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_check.py
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_check.py --old-line
```
