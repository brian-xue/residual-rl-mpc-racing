# Phase II, step 2B-0: the new line on the six validation tracks

On the four development tracks, a line with at least 35 cm of room to the walls let the 10 m/s plan meet every step 1 rule ([step 2B-0](phase2_step2b0.md)). Those tracks had suggested the idea, so they cannot confirm it. This test repeats it on the six validation tracks, with the same rule for the line and the same limits.

**Answer: 10 m/s on the new line meets every rule here too, and by a wide margin. By the definition fixed beforehand it still does not count as confirmed, because that definition included an explanation that turned out too narrow.**

- **The rule (V1) is met.** With all three seeds, the residual stays within every limit and laps 6.7% faster than today's Phase I. It fails 6/5/5 of 600 raw disturbed starts. Today's Phase I fails 21/19/21, and the same 10 m/s plan on the Phase I line 26/25/27.
- **The explanation (V2) is not.** At least 80% of the avoided failures should have been at fast places near a wall. It is 61%. Most of the others are near a wall too, but at places where the car is not faster than today. The room helps there as well.
- **One thing gets worse, on both sets of tracks: hits that turn the car.** On straights and before corners, the residual fails after 33% of them, against 20% today. After pushes to the side it fails less often, 3% against 12%.
- **SlipMPC alone does not meet the rule.** At friction 0.6 it spins at Zandvoort C4, which it does not do with today's Phase I. Room does not help against that.
- **14 m/s was driven for information and comes close.** With the residual it laps 12.4% faster without an unsafe normal lap, but one seed has one failed disturbed start too many.

Phase I stays the baseline.

## Protocol

Written before anything was judged. Settings: [configs/phase2_step2b0_val.yaml](../configs/phase2_step2b0_val.yaml), code: the unchanged [`pilot.room`](../pilot/room.py), pointed to these tracks by [step2b0_validation.py](../results/phase2/step2b0_validation.py), lines: [benchmarks/phase2_step2b0_val/](../benchmarks/phase2_step2b0_val/manifest.json).

**These tracks are not untouched.** Phase I and steps 1, 1.5 and 2A-0 have used them, always with the Phase I line. No other line has been tried here. So this test can support the result, but it is not a final test. The final test tracks stay unused.

**The lines** come from the same code with the same settings, and a [test](../tests/test_phase2.py) compares the two settings files. Every track got a valid line without any change to the rule.

| | Brands Hatch | Monza | Oschersleben | Sakhir | Spa | Zandvoort |
| --- | --- | --- | --- | --- | --- | --- |
| Share of the lap that needs the room | 84% | 91% | 61% | 77% | 76% | 66% |
| … where the Phase I line has less than 35 cm | 26% | 65% | 45% | 67% | 40% | 41% |
| Least room there, Phase I line → new line | 27 → 37 cm | 9 → 37 cm | 9 → 37 cm | 12 → 37 cm | 9 → 36 cm | 9 → 37 cm |
| Moved by, largest / mean | 10 / 4 cm | 33 / 19 cm | 32 / 12 cm | 29 / 15 cm | 31 / 12 cm | 32 / 12 cm |
| Planned lap time at 8.4 m/s, against Phase I | +0.1% | +0.5% | +0.2% | +0.3% | +0.2% | +0.3% |
| Planned time saved at 10 m/s, Phase I line → new line | 6.9 → 6.8% | 11.0 → 10.4% | 3.6 → 3.4% | 6.7 → 6.3% | 8.3 → 8.1% | 5.3 → 5.0% |
| Planned time saved at 14 m/s, Phase I line → new line | 11.2 → 11.0% | 22.0 → 21.4% | 5.8 → 5.7% | 12.9 → 12.5% | 15.6 → 15.2% | 8.7 → 8.4% |

**What is driven.** SlipMPC and the three frozen residual seeds at the four friction levels:

| | 10 m/s, new line | 14 m/s, new line | Compared with |
| --- | --- | --- | --- |
| Laps, P2-screened, P2-raw, flying laps | yes | yes | 8.4 and 10 m/s on the Phase I line, from [step 1](phase2_step1.md) |
| Pushes on the straight and 10 m before the corner, at all 27 corners with a long enough straight | yes | no | 8.4 and 10 m/s on the Phase I line, driven now |
| 16 more undisturbed laps per track at friction 0.6 | yes | no | undisturbed laps at friction 0.6 in step 1 |
| Fixed-action screen, which involves no controller | yes | yes | the same on the Phase I line |

Two parts of the development test are left out to save time. 8.4 m/s is not driven on the new lines: what the room costs is in the table above, and measured and planned times agreed within 0.02 points before. Pushes inside corners are not repeated, because the plans hardly differ in speed there.

14 m/s runs along because it is faster than Phase I at the same places, so the same line serves it. It decides nothing: it has not been driven on the new lines of the development tracks.

**Rule.** "Today's Phase I" is the same controller with the Phase I plan on the Phase I line. The 10 m/s plan on the new line meets the rule if the residual, with each of the three seeds,

1. has no more unsafe laps than today's Phase I at any friction level (72 laps per controller),
2. has at most 6 more failed starts of 600 in P2-screened, and at most 6 more in P2-raw, which is 1 percentage point as before,
3. has no more failed flying-lap runs (24 per controller), and
4. saves at least 5% on flying laps. The development test asked for 3%. The benchmark asks for 5% on validation, so the stricter number counts.

SlipMPC is judged in the same way and reported.

**Meeting the rule is not enough here.** On these tracks, the residual already meets it at 10 m/s on the Phase I line, if only just: 26/25/27 failed raw starts where 27/25/27 are allowed. The test therefore also has to show that the line makes a difference. The result counts as **confirmed on validation** if V1 and V2 are both shown.

| | Expectation | Counts as shown if |
| --- | --- | --- |
| V1 | With the new line, 10 m/s keeps Phase I robustness here too | the residual meets the rule with all three seeds |
| V2 | The line is the reason | at 10 m/s, every seed has fewer failed P2-raw starts on the new line than on the Phase I line, and at least 80% of the net drop is at starts where the Phase I line is fast (plan above 8.4 m/s) and has a wall within 35 cm in the next 10 m |
| V3 | It also helps a car that is pushed while driving | at 10 m/s, the pushes fail less often on the new line than on the Phase I line, by at least 1 point with a 95% interval below zero, for SlipMPC and every seed |
| V4 | SlipMPC alone does not meet the rule | it has more unsafe laps than today's Phase I. In step 1 it spun at Zandvoort C4 at 10 m/s and friction 0.6, and room to a wall does not stop a spin |

**How much there is to win.** Failed raw starts on the Phase I line in step 1, at 8.4 → 10 m/s:

| The Phase I line at the start | Starts | SlipMPC | Residual, three seeds together |
| --- | --- | --- | --- |
| Fast, wall within 35 cm in the next 10 m | 262 | 9 → 21 | 27 → 41 |
| Fast, no wall that near | 59 | 0 → 0 | 0 → 1 |
| Not faster than 8.4 m/s | 279 | 23 → 22 | 34 → 36 |

The new line can prevent failures in the first row. In the last row it asks for nothing, and almost half of the residual's failures are there. The gain should therefore be smaller than on the development tracks.

**Reported without a rule:** failures by track; pushes against today's Phase I, by kind, because pushes that turn the car still failed more often than today on the development tracks; the extra laps; the screen; policy inputs outside the training range; 14 m/s.

**What follows.** Phase I stays the baseline whatever the result is. Replacing it and using the final test tracks are separate decisions.

**Cost.** The smoke test drove SlipMPC on Oschersleben with all three plans, one residual seed for 52 laps, and 192 pushes. It was read for speed and format, but its output also showed that SlipMPC fails 3 of 36 laps and 21 of 315 disturbed starts there, all plans together. After it the test was made smaller, as described above, for time only. The rule and the expectations were written afterwards and do not use these numbers. Expected with 9 workers: 40 to 60 minutes.

## Results

576 laps, 5,056 disturbed starts, 192 flying-lap runs, 384 extra laps and 20,736 pushes, 38 minutes in all. The protocol, the lines and the analysis were committed before any result was read. One table came later and decides nothing: failed starts by the room of both lines.

Residual values are for seeds s0/s1/s2, its lap time is that of the slowest seed.

| Controller, plan, line | Unsafe laps, of 72 | P2-screened, of 600 | P2-raw, of 600 | Failed flying-lap runs, of 24 | Flying laps against today | Within the rule |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC, today's Phase I | 0 | 21 | 32 | 1 | – | – |
| SlipMPC, 10 m/s, Phase I line | 6 | 30 | 43 | 2 | 6.9% faster | no: laps, P2-screened, P2-raw, flying-lap runs |
| **SlipMPC, 10 m/s, new line** | 3 | 17 | 15 | 1 | 6.6% faster | no: laps |
| SlipMPC, 14 m/s, new line | 4 | 50 | 54 | 1 | 12.1% faster | no: laps, P2-screened, P2-raw |
| Residual, today's Phase I | 0/0/0 | 9/7/9 | 21/19/21 | 0/0/0 | – | – |
| Residual, 10 m/s, Phase I line | 0/0/0 | 11/8/12 | 26/25/27 | 0/0/0 | 7.0% faster | yes |
| **Residual, 10 m/s, new line** | 0/0/0 | 6/5/5 | 6/5/5 | 0/0/0 | 6.7% faster | **yes** |
| Residual, 14 m/s, new line | 0/0/0 | 14/14/8 | 17/18/11 | 0/0/0 | 12.4% faster | no: P2-screened |

*14 m/s is held against the same limits but decides nothing. SlipMPC's lap times leave out Monza and Zandvoort at friction 0.6, where one of the two compared runs fails.*

![Failed disturbed starts per controller: at 10 m/s the new line has fewer failures than today's Phase I with every controller, in P2-raw by far and in P2-screened by a few](assets/phase2/step2b0_val_failures.png)

| | Expected | Found | Shown |
| --- | --- | --- | --- |
| V1 | The residual meets the rule at 10 m/s | 6/5/5 failed raw starts, at most 27/25/27 | yes |
| V2 | The line is the reason: every seed fails less often than on the Phase I line, at least 80% of it at fast places near a wall | 20/20/22 fewer, 61% of it at fast places near a wall | no |
| V3 | Pushes on the straight and before the corner fail less often, by at least 1 point | 9 to 19 points, every interval below zero | yes |
| V4 | SlipMPC does not meet the rule, because of unsafe laps | 3 more unsafe laps, all at Zandvoort C4 | yes |

### Where the failures went

Failed raw starts: today's Phase I / 10 m/s on the Phase I line / 10 m/s on the new line.

| The Phase I line at the start | Starts | SlipMPC | Residual, three seeds together |
| --- | --- | --- | --- |
| Fast, wall within 35 cm in the next 10 m | 262 | 9 / 21 / 4 | 27 / 41 / 3 |
| Fast, no wall that near | 59 | 0 / 0 / 0 | 0 / 1 / 1 |
| Not faster than 8.4 m/s | 279 | 23 / 22 / 11 | 34 / 36 / 12 |

The last row is the surprise. The rule for the line asks for nothing there, so the protocol expected these failures to stay. With the residual they fell from 36 to 12. Only the line differs between the runs, so the line prevents them. Sorted by the room of both lines, at any speed, the same starts show how. Residual at 10 m/s, three seeds together:

| Room in the next 10 m | Development: starts | Failed, Phase I line → new line | Validation: starts | Failed, Phase I line → new line |
| --- | --- | --- | --- | --- |
| Phase I line within 35 cm of a wall, new line not | 211 | 74 → 3 | 320 | 55 → 4 |
| Both lines within 35 cm of a wall | 41 | 12 → 12 | 70 | 13 → 4 |
| No wall that near on the Phase I line | 148 | 1 → 0 | 210 | 10 → 8 |

On both sets, 97 to 99% of the avoided failures are where the Phase I line passes a wall within 35 cm. The new line has more room at many of these places even though the rule does not ask for it, because it has to lead into and out of the fast parts. This table was made after the verdict. It explains why V2 failed, it does not repair it. It also says what to change: the rule for the line should ask for room wherever a wall is near, not only where the car is fast.

| Failed raw starts by track | SlipMPC | Residual, three seeds together |
| --- | --- | --- |
| Brands Hatch | 1 / 1 / 1 | 0 / 1 / 1 |
| Monza | 5 / 10 / 0 | 8 / 16 / 0 |
| Oschersleben | 12 / 12 / 5 | 18 / 19 / 5 |
| Sakhir | 7 / 9 / 4 | 17 / 19 / 1 |
| Spa | 3 / 5 / 3 | 4 / 8 / 1 |
| Zandvoort | 4 / 6 / 2 | 14 / 15 / 8 |

No track gets worse than today by more than one failed raw start. In P2-screened, the residual has more failures than today at Zandvoort, 8 instead of 5. All its remaining failures are at friction 0.6 and 0.65.

### Pushed while driving

The same push at the same place on the map, on the straight and 10 m before the corner, on whichever line the car is driving. Failed runs, change in percentage points with the 95% interval over the 27 corners.

| Push, controller | Failed today | 10 m/s, Phase I line, against today | 10 m/s, new line, against today | New line against Phase I line, at 10 m/s |
| --- | --- | --- | --- | --- |
| All, SlipMPC | 28.7% | +15.8 [+13.3, +18.6] | -2.2 [-8.3, +4.0] | -18.0 [-22.6, -13.4] |
| All, s0 | 14.2% | +18.1 [+14.5, +21.5] | +8.9 [+3.7, +13.8] | -9.2 [-12.3, -6.2] |
| All, s1 | 15.1% | +14.0 [+11.1, +17.0] | +2.4 [-4.1, +8.4] | -11.6 [-15.8, -7.6] |
| All, s2 | 18.6% | +13.2 [+11.3, +15.2] | -5.4 [-12.0, +1.0] | -18.6 [-24.0, -13.2] |
| All, residual, all seeds | 16.0% | +15.1 [+12.8, +17.4] | +1.9 [-3.6, +7.4] | -13.1 [-17.0, -9.4] |
| Side, SlipMPC | 17.9% | +13.3 [+10.4, +16.4] | -6.9 [-14.1, +0.2] | -20.2 [-26.1, -14.7] |
| Side, residual, all seeds | 12.1% | +5.6 [+3.7, +7.6] | -9.0 [-14.5, -3.5] | -14.6 [-19.1, -10.2] |
| Yaw, SlipMPC | 39.4% | +18.4 [+15.9, +21.1] | +2.5 [-2.7, +8.0] | -15.7 [-19.5, -11.8] |
| Yaw, residual, all seeds | 19.8% | +24.6 [+21.6, +27.6] | +12.9 [+7.0, +18.7] | -11.7 [-15.1, -8.3] |

- **The line helps every controller (V3),** by 9 to 19 points against the Phase I line at the same speed.
- **Against today it is a trade.** Pushes to the side fail less often, pushes that turn the car more often. Together that is about level with today, except for seed s0, which is worse on both sets of tracks: by 8.9 points here and 5.5 on the development tracks.

How the runs end, at a wall / in a spin / off the line or track:

| Push, controller | Today's Phase I | 10 m/s, Phase I line | 10 m/s, new line |
| --- | --- | --- | --- |
| Side, SlipMPC | 18 / 0 / 0% | 28 / 2 / 2% | 3 / 5 / 3% |
| Side, residual | 12 / 0 / 0% | 16 / 1 / 1% | 1 / 1 / 1% |
| Yaw, SlipMPC | 31 / 5 / 3% | 43 / 12 / 3% | 22 / 15 / 5% |
| Yaw, residual | 16 / 2 / 2% | 26 / 12 / 6% | 10 / 15 / 7% |

Room takes away the wall, not the spin. At the 7 of 54 places where the Phase I line has room already, the residual fails 26 to 28 points more yaw pushes at 10 m/s than today, whichever line it drives.

### All ten tracks

Failed raw starts: today's Phase I / 10 m/s on the Phase I line / 10 m/s on the new line. Each set was judged on its own, the sum is only a summary.

| | Development, of 400 | Validation, of 600 | Together, of 1,000 |
| --- | --- | --- | --- |
| SlipMPC | 24 / 44 / 14 | 32 / 43 / 15 | 56 / 87 / 29 |
| Residual s0 | 16 / 25 / 5 | 21 / 26 / 6 | 37 / 51 / 11 |
| Residual s1 | 19 / 32 / 5 | 19 / 25 / 5 | 38 / 57 / 10 |
| Residual s2 | 16 / 30 / 5 | 21 / 27 / 5 | 37 / 57 / 10 |

With the residual, 10 m/s on the new line fails 2.7 points less often than today, with a 95% interval over the starts of 1.7 to 3.8.

### Normal laps

- **Residual.** No unsafe lap at 10 m/s on the new line: 72 laps, 24 flying-lap runs and 96 extra laps at friction 0.6 per seed.
- **SlipMPC.** At friction 0.6 it loses the car at Zandvoort C4 in all three laps, in the flying-lap run and in 15 of 16 extra laps. At 10 m/s it also did so on the Phase I line. Its three crashes at Monza S4 are gone, but one extra lap hits a wall at Monza S2 and one spins at Oschersleben C1.
- **Time.** At 10 m/s on the new line, the measured gain in lap time is within 0.02 points of the planned one on every track.
- **Distance to walls.** On flying laps with the residual, the closest wall in a sector is 44 cm away instead of 30 (median). The tightest place remains tight: 4 cm at Oschersleben C6, where the line still passes a wall at 9 cm.
- **Policy inputs.** At 10 m/s on the Phase I line, the distance to the left wall is outside the range seen in training in 15 to 21% of the steps, on the new line in about 1%. The speed is outside it in 46 to 52%, on both lines.
- **Fixed-action screen.** At 10 m/s, none of the 600 raw starts fails it on the new line. On the Phase I line 21 do.

### 14 m/s, for information

With the residual, fewer raw starts fail than today (17/18/11 against 21/19/21), and laps are 12.4% faster. P2-screened decides against it: 14/14/8 against 9/7/9, so seed s1 has seven more where six are allowed. One start decides that, and single starts can tip either way (see Checks). SlipMPC is far outside the limits.

This does not make 14 m/s a candidate. It has not been driven on the new lines of the development tracks, and nobody has pushed the car at that speed on them. On the Phase I line, away from walls, 63% of the yaw pushes failed at 14 m/s and 36% at 10 m/s ([decision summary](phase2_decision_summary.md)).

## Checks

- **A second program.** [step2b0_check.py](../results/phase2/step2b0_check.py) with `--val` drives 270 disturbed starts again and measures the start and the distance to the walls with its own code. 268 end as in the benchmark. The other two are close calls on the Phase I line: one now passes a wall by 2 cm, the other was 52 cm off the line in the benchmark, where 50 are allowed, and now stays inside. The walls are the same for both lines, every crash ends in contact, and no other run touches a wall.
- **Same program, old line.** All disturbed starts at 8.4 and 10 m/s were driven once more through the program of this test, but with the Phase I line (`--old-line`). The failures of step 1 come back: 44 with SlipMPC and 25/25/27 with the residual at 10 m/s, instead of 43 and 26/25/27. 5,049 of 5,056 starts end the same way. Of the other seven, five hit a wall in one run and just pass it in the other, and one start at Sakhir, driven at both speeds, leaves the line by 52 cm in one run and 32 cm in the other. So the program itself does not make the starts easier, but single close calls can tip either way.
- **Same rule, same code.** A [test](../tests/test_phase2.py) compares the settings with those of the development test, and another covers what counts as confirmed, each limit just met and just missed. The code of the simulator, the controllers and the line is the one frozen with the lines.
- **Tables.** [check_step2_reports.py](../results/phase2/check_step2_reports.py) compares this page with the [generated tables](../results/phase2/step2b0_val_tables/).

## What this does not show

- **It is not a final test.** These tracks had been used before, including for 10 m/s on the Phase I line.
- **Part of the gain is by design.** A disturbed start keeps its offset from the line, so with the new line it also begins further from the wall: 39 cm instead of 21 (median of the 92 starts that are saved). The pushes do not have this advantage, and they show the trade.
- **Other room.** 35 cm is still the only value driven. 8.4 m/s on the new lines and pushes inside corners were left out here.
- **The real world.** Simulation only, walls along straights only, one tire model, constant friction within a run, exact state for the controllers.

## Next

This is the first configuration that meets the step 1 rules on both sets of tracks. Whether it replaces Phase I is a separate decision. The pushes that turn the car speak against doing that now.

The next step would be the line once more, on the development tracks, with two questions:

- **Room wherever a wall is near, at any speed.** Both sets point there. It should help a little at 10 m/s: of the residual's failed raw starts that remain, 12 of 15 are at places which both lines pass closely on the development tracks, and 4 of 16 here.
- **14 m/s on such a line.** This is where the larger gain would be, about 12% instead of 7%.

What no line solves is a car that is turned by a hit. Of the residual's 16 failed raw starts that remain here, 12 are spins or a car that leaves the line, and faster plans make both more frequent. The final test tracks can be used only once, so they should wait until line and speed are settled. None of this has been started.

## Commands

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_validation.py check
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_validation.py run laps p2 stints starts screen pushes pushes_old --out runs/room_val
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_val_analysis.py
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_check.py --val
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b0_check.py --val --old-line
```
