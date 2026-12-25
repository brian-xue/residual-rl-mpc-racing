# Phase II, step 2B-1: three lines, four top speeds

[Step 2B-0](phase2_step2b0_val.md) gave the 10 m/s plan a line with 35 cm of room where it is fast, and it kept Phase I robustness on ten tracks. Two questions are left. Does the same room help everywhere there is a wall, slow places included? And which top speed is worth its risk: 10, 12 or 14 m/s?

**Answer: with the residual, 12 m/s on either line with room meets every rule on all ten tracks. It laps 9.7 to 10.7% faster than today's Phase I. 35 cm at *every* wall (L2) is not shown to be better than 35 cm where the car is fast (L1).**

- **Speed.** 12 m/s is the fastest speed within the rules. 14 m/s brings only 1.6% more and misses them on the validation tracks: one of three seeds has one (L1) or two (L2) failed disturbed starts too many.
- **Line.** L2 costs at most 0.11 points of lap time and fails 20 fewer raw starts of 9,000 than L1. That is too few to be sure, and for pushes there is no difference. The big step was from L0 to L1.
- **Room does turn crashes into recoveries:** of the wall hits that L2 avoids, 94% (disturbed starts) and 87% (side pushes) end safely. After a push that turns the car it is only 65%, the rest mostly spins.
- **What is left is no longer mainly a wall problem.** By the rules, disturbed starts on slippery roads stop 14 m/s, and most of those cars run wide or spin. Outside the rules, yaw pushes get worse with every step in speed: 7 / 32 / 55 / 61% fail at 8.4 / 10 / 12 / 14 m/s, against 21% today. They get worse in this way on every line.
- **SlipMPC alone** has no configuration that meets the rules on the validation tracks.

Phase I stays the baseline. The final test tracks were not used.

## Protocol

Written before anything new was driven. Settings: [configs/phase2_step2b1.yaml](../configs/phase2_step2b1.yaml), code: [`pilot.families`](../pilot/families.py), lines: [benchmarks/phase2_step2b1/](../benchmarks/phase2_step2b1/manifest.json).

### The lines

| | |
| --- | --- |
| **L0** | The Phase I line |
| **L1** | The frozen line of step 2B-0: 35 cm of room to both sides wherever the 10 m/s plan is faster than 8.4 m/s, and on the 10 m after that |
| **L2** | New: 35 cm wherever there is a wall. The rest is as for L1: of all lines with that room, the one whose curvature changes least against L0 |

"Room" is how far a car standing on the line can be moved sideways before it touches a wall. One line serves all four speeds. All of L2 could be built with the full 35 cm: no place on any of the ten tracks is too narrow, and nothing was relaxed.

"Shift" is the sideways distance to L0. Lowest to highest of the ten tracks; percentages are against L0:

| | L0 | L1 | L2 |
| --- | --- | --- | --- |
| Least room | 9 to 27 cm | 9 to 32 cm | **37 cm** |
| Room, 5th percentile of the lap | 10 to 29 cm | 29 to 37 cm | 37 to 38 cm |
| Share of the lap with less than 35 cm | 23.7 to 61.0% | 0.5 to 6.0% | **0%** |
| Shift from L0, mean | | 4 to 19 cm | 4 to 19 cm |
| Shift from L0, largest | | 10 to 35 cm | 10 to 37 cm |
| Length | | −0.28 to −0.06% | −0.50 to −0.11% |
| Curvature, median (1/m) | 0.009 to 0.056 | 0.008 to 0.054 | 0.008 to 0.052 |
| Curvature, 99th percentile | | +0.9 to +3.8% | +2.1 to +4.9% |
| Curvature, highest | | −0.3 to +4.0% | +0.5 to +8.7% |
| Turning, whole lap | | −0.1 to +2.1% | −0.1 to +2.0% |
| Change of curvature along the line, rms | | −0.1 to +6.4% | +0.3 to +12.3% |
| Change of curvature, largest | | −5.8 to +2.6% | −4.0 to +10.0% |
| Curvature peaks, more or fewer | | −3 to +1 | −3 to +1 |

![Austin around 58 m: L1 and L2 stay in the middle of the fast straight before the corner, L0 runs along its wall; on the short slow straight after the corner only L2 stays in the middle](assets/phase2/step2b1_lines.png)

- **L2 differs from L1 mainly at a few short, slow stretches** with walls. On the development tracks L1 has less than 35 cm on 38 m in total, in pieces of about 5 m or less.
- **No new kinks and no strange corners.** Nowhere does the line touch a wall or leave the track. The largest effect is on Spielberg, where the line bends up to 9% more tightly and changes its curvature 12% faster.
- **Corners** (80 on ten tracks): planned entry speeds drop by 0.06 m/s on average on L2, at most by 0.39. The lowest speeds drop by 0.08, at most by 0.54 (Monza C4, the same on L1). Braking points move by at most 1.2 m. At 8.4 m/s one corner gets a braking zone that it did not have (Monza C5, on L1 too).

Lap time of the *plan* against today's Phase I plan, mean of the tracks. This is what geometry and speed allow, before any car drives:

| Planned gain | 8.4 m/s | 10 m/s | 12 m/s | 14 m/s |
| --- | --- | --- | --- | --- |
| Development, L0 | – | +6.4% | +10.1% | +11.7% |
| Development, L1 | −0.3% | +6.1% | +9.8% | +11.4% |
| Development, L2 | −0.3% | +6.0% | +9.7% | +11.3% |
| Validation, L0 | – | +7.0% | +11.1% | +12.7% |
| Validation, L1 | −0.3% | +6.7% | +10.7% | +12.4% |
| Validation, L2 | −0.3% | +6.6% | +10.7% | +12.3% |

### What is driven

SlipMPC and the three frozen residual seeds, steering only, at top speeds of 8.4, 10, 12 and 14 m/s. Along the track 4 m/s² and in corners the cap of Phase I, as before. Friction 0.6, 0.65, 0.8 and 1.0; normal laps also at 0.55, reported on their own.

| Known before (step) | 8.4 m/s | 10 m/s | 12 m/s | 14 m/s |
| --- | --- | --- | --- | --- |
| L0, development | 1, 1.5 | 1, 1.5 | 1, without flying laps and pushes | 1, 1.5, without flying laps of s0 and s1 |
| L0, validation | 1, 2B-0 | 1, 2B-0 | – | – |
| L1, development | 2B-0 | 2B-0 | – | – |
| L1, validation | – | 2B-0 | – | 2B-0, without pushes |
| L2 | – | – | – | – |

Everything missing is driven now, so that the grid is complete:

- **Normal laps** (3 starts), **flying laps** (5 timed laps), **P2-raw** and **P2-screened** (disturbed starts), as in the [benchmark](phase2_benchmark.md).
- **16 more starts** per track at friction 0.6.
- **Pushes while driving** from [step 1.5](phase2_step15.md): moderate and strong, to the side and turning the car (yaw). At five places per corner on the development tracks, on the straight and 10 m before the corner on the validation tracks.

**Stages.** First the development tracks. Then the list of formal candidates is committed. Then the validation tracks. These have been used in steps 1, 1.5, 2A-0 and 2B-0, so they are not untouched. The final test tracks stay unused.

**Same laps, faster.** The runs use [`pilot.fastmpc`](../pilot/fastmpc.py). It does the arithmetic of the frozen SlipMPC on arrays and gives the same laps to the last digit. It is off everywhere else.

### Rules

"Today's Phase I" is the same controller at 8.4 m/s on L0. A configuration is a line and a top speed. It **meets the rules** if each controller of the family, every seed on its own,

1. has no more unsafe laps than today's Phase I at any friction level (48 laps per controller on the development tracks, 72 on the validation tracks),
2. has at most 1 percentage point more failed starts in P2-screened (4 of 400, 6 of 600),
3. the same in P2-raw,
4. has no more failed flying-lap runs (of 16 and 24), and
5. saves at least 3% on flying laps on the development tracks and 5% on the validation tracks. This does not apply to 8.4 m/s.

These are the rules of step 2B-0. Every controller is also held against the counts of each residual seed on today's Phase I, the **common budget**.

**Formal candidates** are the configurations above 8.4 m/s that meet the rules on the development tracks, for each family. Only they can be selected. All others are driven on the validation tracks for information, whatever they show there.

**Fastest eligible configuration** of a family: of the formal candidates that also meet the rules on the validation tracks, the one with the largest gain of its slowest controller there. Gains within 1 point count as equal. Then fewer failed P2-screened starts decide, then fewer P2-raw, then the lower speed.

**Yaw pushes are a separate question.** They do not enter the rules, as in step 2B-0, but every table says whether a configuration *keeps yaw robustness*: no controller fails more than 1 point more yaw pushes on the straight and before the corner than on today's Phase I.

**Three operating points** for later work, named by rule, not by taste. None of them replaces the baseline.

| | |
| --- | --- |
| Conservative | The fastest configuration of the residual that meets the rules and keeps yaw robustness on both sets of tracks. If none above 8.4 m/s does: 8.4 m/s on the line with the fewest failed yaw pushes |
| Balanced | The fastest eligible configuration of the residual |
| Aggressive | The fastest configuration with which every residual seed drives every normal lap and flying lap safely on both sets, whatever the disturbed starts say |

### Hypotheses

Kept apart from the rules: a configuration can be good while an explanation is wrong. "The residual" means its three seeds together.

| | Hypothesis | Counts as shown if |
| --- | --- | --- |
| H1 | Room everywhere helps beyond L1 | the residual fails fewer raw starts on L2 than on L1 at the same speed: 10, 12 and 14 m/s together, 95% interval below zero, on each set of tracks |
| H2 | It costs almost nothing | flying laps on L2 are at most 0.5 points slower than on L1, for every controller at every speed, on each set |
| H3 | It works through the room | of the net drop in H1, both sets together, at least 80% is at starts where L1 has less than 35 cm in the next 10 m |
| H4 | A wall avoided is a crash avoided | of the runs that hit a wall on L0 and hit none on L2, at least two thirds end safely. Judged for disturbed starts, side pushes and yaw pushes on their own; up to one third counts as "mostly other failures" |
| H5 | 12 m/s is a better trade than 14 | per percent of lap time, the step from 12 to 14 m/s adds more failures than the step from 10 to 12: in P2-raw, P2-screened and yaw pushes, residual, L1 and L2 and all ten tracks together |
| H6 | Yaw robustness is a matter of speed, not of the line | L1 and L2 differ by less than 1 point in failed yaw pushes at the same speed (10, 12 and 14 m/s together), while 8.4 → 14 m/s on L2 adds at least 10 points. Straight and approach, residual, each set |

**L2 is called better than L1** if H1 and H2 are shown and the residual is not worse on L2 in any other category: unsafe laps, failed flying-lap runs, P2-screened, side pushes, yaw pushes. Worse means more laps or runs in total, or at least 1 point more failed starts or pushes with an interval above zero.

Intervals: 95% bootstrap, over the starts within each track and friction level, or over the corners for pushes. All runs of one start or corner stay together. They describe these tracks and these three seeds, nothing more.

**Reported without a rule:** the gain and the extra failures of each step in speed; the rule that is broken first; how failures end on each line, run by run; friction 0.55; the 16 extra starts; sector times; policy inputs outside the training range.

**Cost.** About 90 minutes with 8 workers. Before freezing, L1 at 10 m/s was driven again on the development tracks with the new code: all 2,244 laps, flying laps and disturbed starts agree with the saved ones in every column. On L2, only a handful of runs was driven after freezing and before this page was committed, to check the files, not the results.

## Formal candidates

Set by the rules above on the development tracks, and committed before the validation tracks were driven ([table](../results/phase2/step2b1_tables/candidates.csv)):

| | L0 | L1 | L2 |
| --- | --- | --- | --- |
| **SlipMPC** | none | 10 m/s | 10 m/s |
| **Residual** | none | 10, 12 and 14 m/s | 10, 12 and 14 m/s |

Everything else is driven on the validation tracks for information only.

## Results

4,560 laps, 30,616 disturbed starts, 1,280 flying-lap runs, 6,016 extra laps and 151,808 pushes were driven, the rest is from the steps above. Percentages for lap time are against today's Phase I; "+" is faster.

### Which configurations meet the rules

Development / validation tracks, with the gain of the slowest controller:

| | 10 m/s | 12 m/s | 14 m/s |
| --- | --- | --- | --- |
| SlipMPC, L0 | no / no (+6.5 / +6.9%) | no / no (+10.3 / +10.9%) | no / no (+11.9 / +12.5%) |
| SlipMPC, L1 | yes / no (+6.2 / +6.6%) | no / no (+10.0 / +10.5%) | no / no (+11.6 / +12.1%) |
| SlipMPC, L2 | yes / no (+6.1 / +6.5%) | no / no (+9.9 / +10.5%) | no / no (+11.5 / +12.1%) |
| Residual, L0 | no / yes (+6.4 / +7.0%) | no / no (+10.2 / +11.1%) | no / no (+11.7 / +12.7%) |
| Residual, L1 | yes / yes (+6.1 / +6.7%) | yes / yes (+9.8 / +10.7%) | yes / no (+11.4 / +12.4%) |
| Residual, L2 | yes / yes (+6.0 / +6.6%) | yes / yes (+9.7 / +10.7%) | yes / no (+11.3 / +12.3%) |

![Lap time won against failed starts and pushes, per controller and line: on L1 and L2 the disturbed starts stay near or below today's level up to 12 m/s, on L0 they do not; the yaw pushes climb steeply with speed on every line](assets/phase2/step2b1_frontier.png)

*All ten tracks together. Dotted: the same controller on today's Phase I. The four points of each line are 8.4, 10, 12 and 14 m/s. Where L1 and L2 agree, L2 covers L1.*

- **The fastest eligible configuration is the residual at 12 m/s on L2.** L1 is as fast there (0.1 points faster) and has 3 more failed screened starts on the validation tracks, so the rule picks L2. Each seed also stays within the common budget.
- **14 m/s misses by one seed.** On the validation tracks s1 fails 14 screened starts on L1 and 15 on L2, 13 are allowed. s0 and s2 meet the rules there, so seed by seed the limit is 14 / 12 / 14 m/s.
- **SlipMPC has no eligible configuration.** On the validation tracks it has unsafe laps on L1 and L2 at every speed, even at 8.4 m/s, where it has none on L0. See [below](#slipmpc-on-the-new-lines).
- **Faster, but outside the rules:** L0 from 10 m/s on (the residual at 10 m/s only on the development tracks), 14 m/s on L1 and L2 (validation), and SlipMPC everywhere above 8.4 m/s except at 10 m/s on L1 and L2 of the development tracks.

Which rule breaks first, going up from 8.4 m/s on L1 and L2 and from 10 m/s on L0:

| | L0 | L1 | L2 |
| --- | --- | --- | --- |
| SlipMPC, development | 10 m/s: P2-screened, P2-raw | 12 m/s: P2-screened | 12 m/s: P2-screened |
| SlipMPC, validation | 10 m/s: unsafe laps, P2-screened, P2-raw, flying-lap runs | 8.4 m/s: unsafe laps | 8.4 m/s: unsafe laps |
| Residual, development | 10 m/s: P2-screened, P2-raw | nothing up to 14 m/s | nothing up to 14 m/s |
| Residual, validation | 12 m/s: P2-screened, P2-raw | 14 m/s: P2-screened | 14 m/s: P2-screened |

### What each step in speed brings and costs

Residual, L1 and L2 together, all ten tracks. Failures in points, with 95% intervals:

| | Lap time | P2-raw | P2-screened | Side pushes | Yaw pushes |
| --- | --- | --- | --- | --- | --- |
| 8.4 → 10 m/s | +6.7% | +0.2 [0.0, +0.5] | +0.2 [0.0, +0.5] | +2.9 [+1.8, +4.1] | +25.1 [+23.6, +26.7] |
| 10 → 12 m/s | +3.9% | +0.8 [+0.4, +1.3] | +0.5 [+0.2, +0.8] | +3.4 [+2.5, +4.4] | +22.3 [+20.2, +24.5] |
| 12 → 14 m/s | +1.6% | +0.6 [+0.3, +1.0] | +0.4 [+0.1, +0.7] | +0.6 [+0.3, +1.0] | +6.2 [+4.5, +8.0] |

The same per percent of lap time:

| | P2-raw | P2-screened | Side pushes | Yaw pushes |
| --- | --- | --- | --- | --- |
| 8.4 → 10 m/s | 0.03 | 0.03 | 0.43 | 3.75 |
| 10 → 12 m/s | 0.22 | 0.13 | 0.86 | 5.70 |
| 12 → 14 m/s | 0.38 | 0.26 | 0.39 | 3.81 |

- **10 m/s is the cheap part:** almost two thirds of what 12 m/s brings, for hardly any extra failed starts.
- **12 m/s adds 3.9% and stays within the rules.** 14 m/s adds only 1.6% more, at twice the price in disturbed starts, and that breaks a rule.
- **For yaw pushes there is no sweet spot.** They fail in 7 / 32 / 55 / 61% of the cases at 8.4 / 10 / 12 / 14 m/s, against 21% on today's Phase I. Per percent of lap time the step to 12 m/s is even the most expensive one.
- **SlipMPC pays more.** On L1 and L2, each step above 10 m/s adds 2 to 4 points of failed raw starts, with the residual 0.2 to 1.0.

**Where the time comes from.** Lap time won on straights, in corners (residual, development / validation):

| | 10 m/s | 12 m/s | 14 m/s |
| --- | --- | --- | --- |
| L0 | +6.4, 0.0 / +7.0, 0.0 | +10.2, 0.0 / +11.1, 0.0 | +11.8, 0.0 / +12.7, 0.0 |
| L1 | +6.3, −0.3 / +6.9, −0.2 | +10.1, −0.3 / +11.0, −0.2 | +11.7, −0.3 / +12.6, −0.2 |
| L2 | +6.3, −0.3 / +6.9, −0.3 | +10.0, −0.3 / +11.0, −0.3 | +11.6, −0.3 / +12.6, −0.3 |

All of it is won on the straights. The corners cost 0.2 to 0.3 points on the new lines and nothing on L0. The straights also explain why the gain shrinks. On L2 with the residual, development / validation:

| Top speed | Straights on which the car reaches it | Highest speed, mean (m/s) | Braking begins before the corner (m) | Speed at the corner (m/s) |
| --- | --- | --- | --- | --- |
| 8.4 m/s | 76 / 87 | 8.3 / 8.4 | 3 / 3 | 7.0 / 7.3 |
| 10 m/s | 58 / 62 | 9.4 / 9.6 | 6 / 6 | 7.2 / 7.5 |
| 12 m/s | 39 / 48 | 10.4 / 10.7 | 9 / 9 | 7.3 / 7.7 |
| 14 m/s | 21 / 25 | 11.2 / 11.5 | 11 / 12 | 7.4 / 7.8 |

### Does more room still help?

Failed runs in percent on L0 → L1 → L2, the same starts and pushes at the same speed, all ten tracks:

| | P2-raw | P2-screened | Side pushes | Yaw pushes |
| --- | --- | --- | --- | --- |
| SlipMPC, 8.4 m/s | 5.6 → 1.6 → 1.4 | 3.0 → 1.5 → 1.4 | 19.8 → 0.9 → 0.9 | 40.9 → 20.7 → 20.7 |
| SlipMPC, 10 m/s | 8.7 → 2.9 → 2.5 | 5.3 → 2.7 → 2.5 | 34.1 → 12.0 → 11.8 | 59.0 → 43.6 → 43.5 |
| SlipMPC, 12 m/s | 12.6 → 5.8 → 5.3 | 7.9 → 4.7 → 4.3 | 43.7 → 22.9 → 22.9 | 75.0 → 65.4 → 65.3 |
| SlipMPC, 14 m/s | 15.7 → 8.9 → 8.6 | 10.9 → 7.6 → 7.4 | 49.3 → 30.1 → 30.1 | 79.5 → 70.9 → 70.8 |
| Residual, 8.4 m/s | 3.7 → 0.8 → 0.6 | 1.2 → 0.5 → 0.3 | 13.3 → 0.0 → 0.0 | 21.0 → 7.0 → 7.2 |
| Residual, 10 m/s | 5.5 → 1.0 → 0.8 | 1.9 → 0.7 → 0.5 | 18.2 → 2.8 → 2.9 | 44.5 → 32.1 → 32.3 |
| Residual, 12 m/s | 7.7 → 1.9 → 1.7 | 2.8 → 1.2 → 1.0 | 21.7 → 6.3 → 6.3 | 63.3 → 54.6 → 54.5 |
| Residual, 14 m/s | 8.6 → 2.5 → 2.3 | 3.3 → 1.6 → 1.5 | 23.4 → 6.9 → 6.9 | 69.3 → 60.7 → 60.7 |

**L1 against L0: yes, broadly.** At 10 to 14 m/s the residual fails 323 → 70 of 3,600 raw starts on the development and 332 → 92 of 5,400 on the validation tracks. Side and yaw pushes get better on all ten tracks, disturbed starts on nine (Brands Hatch stays at 11). It is not a matter of a few corners either: of the 45 or 46 sectors in which anything changes, 42 or 43 get better, for each of the three kinds, and the three best ones bring 25 to 40% of the gain.

**L2 against L1: hardly.** 70 → 60 and 92 → 82 failed raw starts. Both intervals reach zero, so it is not shown. Pushes fail as often as before (at most 0.5 points apart at any speed). It costs 0.04 to 0.11 points of lap time, and no category gets worse. So **L2 is not better than L1 by the rule, and not worse either.** The reason is simple: L1 has less than 35 cm at few places, and those are slow. The clearest difference is outside the rules: at friction 0.55 the residual fails 216 / 139 / 108 of 360 laps on L0 / L1 / L2.

**Where the remaining failures are.** Residual at 12 m/s, all ten tracks, by the room of the lines in the next 10 m. Failed runs, in brackets those that end at a wall:

| P2-raw | Runs | L0 | L1 | L2 |
| --- | --- | --- | --- | --- |
| 35 cm on L1 and L2, less on L0 | 1,593 | 188 (183) | 25 (15) | 27 (16) |
| 35 cm on L2 only | 333 | 25 (23) | 16 (14) | 10 (7) |
| 35 cm on every line | 273 | 7 (2) | 5 (1) | 3 (0) |
| no wall within 1.5 m | 801 | 11 (2) | 10 (1) | 10 (1) |

| Yaw pushes | Runs | L0 | L1 | L2 |
| --- | --- | --- | --- | --- |
| 35 cm on L1 and L2, less on L0 | 3,888 | 2,543 (1,511) | 2,146 (784) | 2,140 (777) |
| 35 cm on every line | 384 | 170 (45) | 170 (47) | 169 (45) |
| no wall within 1.5 m | 240 | 144 (10) | 147 (7) | 148 (7) |

- **Disturbed starts:** 24 of the 50 that still fail on L2 end at a wall, although the line is 35 cm away from every wall. 10 of the 50 have no wall within reach at all.
- **Yaw pushes:** they fail in 62% of the cases where there is no wall and in 55% where the new lines make room. Where the walls were never near, the line changes nothing. More room cannot solve this.

**Does an avoided wall hit become a recovery?** Runs that hit a wall on L0 and none on L2, all speeds and tracks. The last column is the share that ends safely at 8.4 / 10 / 12 / 14 m/s with the residual:

| | SlipMPC | Residual | Safe, by speed |
| --- | --- | --- | --- |
| Disturbed starts | 291: 89% safe, 10% spin | 624: 97% safe, 2% spin | 99 / 99 / 96 / 95% |
| Side pushes | 1,659: 74% safe, 21% spin | 2,905: 94% safe, 4% spin | 100 / 97 / 90 / 90% |
| Yaw pushes | 1,198: 67% safe, 25% spin | 3,185: 64% safe, 30% spin | 93 / 69 / 52 / 48% |

For disturbed starts and side pushes, mostly yes. After a yaw push it depends on the speed: at 8.4 m/s nearly all are recoveries, from 12 m/s on half of them spin or run wide instead.

### What limits more speed now

- **By the rules: disturbed starts on slippery roads.** On the validation tracks at 14 m/s on L2, 33 screened starts fail. 14 of these cars run more than 0.5 m wide, 9 spin, 3 leave the track, and only 7 hit a wall. 31 of the 33 are at friction 0.6 and 0.65.
- **Outside the rules: yaw pushes.** Above 8.4 m/s no configuration keeps today's yaw robustness. The best seed (s2) comes close at 10 m/s on the development tracks (+1 point) but not on the validation tracks (+5).

### SlipMPC on the new lines

At friction 0.6 and 8.4 m/s, SlipMPC spins at Oschersleben C1 on L1 and L2, in all 3 normal laps and in 15 to 16 of 16 extra starts. On L0 it does so in 1 of 16. From 10 m/s on it passes that corner in 15 of 16 cases and loses the car at Zandvoort C4 instead, in 14 to 15 of 16, on every line. Its wall hits at Monza S4 on L0 (14 of 16 from 10 m/s on) are gone on L1 and L2. The spins at 8.4 m/s are new: [step 2B-0](phase2_step2b0_val.md) had not driven 8.4 m/s on the new lines of these tracks. On such a road, a small change of line or speed decides in which corner SlipMPC loses the car. The residual has no unsafe normal or flying lap anywhere on this grid. Of 3,840 extra laps on L1 and L2 it loses 4, all with s1 at Zandvoort at 12 and 14 m/s.

### Three operating points

Named by the rules above; none replaces the baseline.

| | Configuration | Lap time, development / validation | |
| --- | --- | --- | --- |
| Conservative | Residual, L1, 8.4 m/s | −0.3 / −0.3% | Nothing faster keeps yaw robustness. Yaw pushes fail in 7% instead of 21%, side pushes almost never instead of in 13% |
| Balanced | Residual, L2, 12 m/s | +9.7 / +10.7% | Within every rule and the common budget. Yaw pushes fail in 54% |
| Aggressive | Residual, L0, 14 m/s | +11.7 / +12.7% | Every normal and flying lap is safe, but it breaks both P2 rules |

The rule for the aggressive point looks at lap time only. L2 at 14 m/s is 0.4 to 0.5 points slower and fails 68 raw starts instead of 259 of 3,000, so it is the better place to explore the limits.

### Hypotheses

| | Found | Shown |
| --- | --- | --- |
| H1 | development: 70 → 60 of 3600, −0.28 [−0.89, 0.08] points; validation: 92 → 82 of 5400, −0.19 [−0.41, 0.00] points | no |
| H2 | largest cost 0.11 points (development, 14 m/s, slip-mpc); mean 0.07 | yes |
| H3 | 18 of the net drop of 20 at starts where L1 has less than 35 cm | yes |
| H4, disturbed starts | 861 of 915 avoided wall hits end safely (94%): mostly recoveries | yes |
| H4, side pushes | 3953 of 4564 avoided wall hits end safely (87%): mostly recoveries | yes |
| H4, yaw pushes | 2840 of 4383 avoided wall hits end safely (65%): both | no |
| H5 | P2-raw: 0.22 → 0.38 points per percent; P2-screened: 0.13 → 0.26 points per percent; yaw pushes: 5.70 → 3.81 points per percent | no |
| H6 | development: L2 against L1 −0.14 [−0.49, 0.19], 8.4 → 14 m/s on L2 +52.6; validation: L2 against L1 +0.13 [−0.19, 0.48], 8.4 → 14 m/s on L2 +54.3 | yes |

H1 fails narrowly, H4 for yaw pushes only, and H5 because yaw pushes go the other way than disturbed starts.

### All numbers

Residual values are for seeds s0/s1/s2, its lap time is that of the slowest seed. "Yaw": points more failed yaw pushes than the same controller on today's Phase I.

**Development tracks** (48 laps, 400 + 400 starts and 16 flying-lap runs per controller):

| | Unsafe laps | P2-screened | P2-raw | Failed flying-lap runs | Lap time | Within the rules | Yaw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC, today's Phase I | 3 | 9 | 24 | 1 | – | – | – |
| SlipMPC, L0, 10 m/s | 3 | 23 | 44 | 1 | +6.5% | no: P2-screened, P2-raw | +18 |
| SlipMPC, L0, 12 m/s | 3 | 32 | 58 | 1 | +10.3% | no: P2-screened, P2-raw | +33 |
| SlipMPC, L0, 14 m/s | 3 | 42 | 67 | 1 | +11.9% | no: P2-screened, P2-raw | +37 |
| SlipMPC, L1, 8.4 m/s | 0 | 4 | 7 | 0 | −0.3% | yes | −21 |
| SlipMPC, L1, 10 m/s | 0 | 10 | 14 | 0 | +6.2% | yes | +3 |
| SlipMPC, L1, 12 m/s | 3 | 19 | 27 | 1 | +10.0% | no: P2-screened | +23 |
| SlipMPC, L1, 14 m/s | 3 | 26 | 35 | 1 | +11.6% | no: P2-screened, P2-raw | +28 |
| SlipMPC, L2, 8.4 m/s | 0 | 3 | 5 | 0 | −0.3% | yes | −21 |
| SlipMPC, L2, 10 m/s | 0 | 9 | 11 | 0 | +6.1% | yes | +3 |
| SlipMPC, L2, 12 m/s | 3 | 17 | 24 | 1 | +9.9% | no: P2-screened | +23 |
| SlipMPC, L2, 14 m/s | 3 | 25 | 33 | 1 | +11.5% | no: P2-screened, P2-raw | +28 |
| Residual, today's Phase I | 0/0/0 | 2/4/5 | 16/19/16 | 0/0/0 | – | – | – |
| Residual, L0, 10 m/s | 0/0/0 | 6/10/9 | 25/32/30 | 0/0/0 | +6.4% | no: P2-screened, P2-raw | +28/+19/+20 |
| Residual, L0, 12 m/s | 0/0/0 | 11/14/12 | 36/40/38 | 0/0/0 | +10.2% | no: P2-screened, P2-raw | +46/+39/+40 |
| Residual, L0, 14 m/s | 0/0/0 | 13/15/13 | 40/42/40 | 0/0/0 | +11.7% | no: P2-screened, P2-raw | +50/+45/+46 |
| Residual, L1, 8.4 m/s | 0/0/0 | 1/1/1 | 4/4/4 | 0/0/0 | −0.3% | yes | −12/−16/−20 |
| Residual, L1, 10 m/s | 0/0/0 | 2/2/2 | 5/5/5 | 0/0/0 | +6.1% | yes | +20/+5/+1 |
| Residual, L1, 12 m/s | 0/0/0 | 5/4/3 | 9/10/7 | 0/0/0 | +9.8% | yes | +40/+28/+26 |
| Residual, L1, 14 m/s | 0/0/0 | 5/4/4 | 10/10/9 | 0/0/0 | +11.4% | yes | +45/+33/+32 |
| Residual, L2, 8.4 m/s | 0/0/0 | 0/0/0 | 3/3/2 | 0/0/0 | −0.3% | yes | −12/−16/−19 |
| Residual, L2, 10 m/s | 0/0/0 | 1/1/1 | 4/4/3 | 0/0/0 | +6.0% | yes | +20/+5/+1 |
| Residual, L2, 12 m/s | 0/0/0 | 4/3/2 | 9/9/5 | 0/0/0 | +9.7% | yes | +40/+28/+25 |
| Residual, L2, 14 m/s | 0/0/0 | 4/3/4 | 9/9/8 | 0/0/0 | +11.3% | yes | +45/+34/+32 |

**Validation tracks** (72 laps, 600 + 600 starts and 24 flying-lap runs per controller):

| | Unsafe laps | P2-screened | P2-raw | Failed flying-lap runs | Lap time | Within the rules | Yaw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC, today's Phase I | 0 | 21 | 32 | 1 | – | – | – |
| SlipMPC, L0, 10 m/s | 6 | 30 | 43 | 2 | +6.9% | no: unsafe laps, P2-screened, P2-raw, flying-lap runs | +18 |
| SlipMPC, L0, 12 m/s | 6 | 47 | 68 | 2 | +10.9% | no: unsafe laps, P2-screened, P2-raw, flying-lap runs | +35 |
| SlipMPC, L0, 14 m/s | 6 | 67 | 90 | 2 | +12.5% | no: unsafe laps, P2-screened, P2-raw, flying-lap runs | +40 |
| SlipMPC, L1, 8.4 m/s | 3 | 11 | 9 | 1 | −0.3% | no: unsafe laps | −19 |
| SlipMPC, L1, 10 m/s | 3 | 17 | 15 | 1 | +6.6% | no: unsafe laps | +3 |
| SlipMPC, L1, 12 m/s | 4 | 28 | 31 | 1 | +10.5% | no: unsafe laps, P2-screened | +25 |
| SlipMPC, L1, 14 m/s | 4 | 50 | 54 | 1 | +12.1% | no: unsafe laps, P2-screened, P2-raw | +31 |
| SlipMPC, L2, 8.4 m/s | 3 | 11 | 9 | 1 | −0.3% | no: unsafe laps | −19 |
| SlipMPC, L2, 10 m/s | 3 | 16 | 14 | 1 | +6.5% | no: unsafe laps | +2 |
| SlipMPC, L2, 12 m/s | 4 | 26 | 29 | 1 | +10.5% | no: unsafe laps | +25 |
| SlipMPC, L2, 14 m/s | 4 | 49 | 53 | 1 | +12.1% | no: unsafe laps, P2-screened, P2-raw | +31 |
| Residual, today's Phase I | 0/0/0 | 9/7/9 | 21/19/21 | 0/0/0 | – | – | – |
| Residual, L0, 10 m/s | 0/0/0 | 11/8/12 | 26/25/27 | 0/0/0 | +7.0% | yes | +30/+22/+22 |
| Residual, L0, 12 m/s | 0/0/0 | 16/16/16 | 38/40/39 | 0/0/0 | +11.1% | no: P2-screened, P2-raw | +47/+42/+40 |
| Residual, L0, 14 m/s | 0/0/0 | 21/21/17 | 46/48/43 | 0/0/0 | +12.7% | no: P2-screened, P2-raw | +54/+47/+46 |
| Residual, L1, 8.4 m/s | 0/0/0 | 5/4/3 | 5/4/3 | 0/0/0 | −0.3% | yes | −7/−13/−17 |
| Residual, L1, 10 m/s | 0/0/0 | 6/5/5 | 6/5/5 | 0/0/0 | +6.7% | yes | +24/+10/+5 |
| Residual, L1, 12 m/s | 0/0/0 | 9/9/7 | 11/10/9 | 0/0/0 | +10.7% | yes | +44/+32/+31 |
| Residual, L1, 14 m/s | 0/0/0 | 14/14/8 | 17/18/11 | 0/0/0 | +12.4% | no: P2-screened | +50/+38/+38 |
| Residual, L2, 8.4 m/s | 0/0/0 | 5/4/1 | 5/4/1 | 0/0/0 | −0.3% | yes | −7/−13/−17 |
| Residual, L2, 10 m/s | 0/0/0 | 5/5/3 | 5/5/3 | 0/0/0 | +6.6% | yes | +25/+10/+5 |
| Residual, L2, 12 m/s | 0/0/0 | 8/10/4 | 10/11/6 | 0/0/0 | +10.7% | yes | +44/+32/+30 |
| Residual, L2, 14 m/s | 0/0/0 | 12/15/6 | 15/19/8 | 0/0/0 | +12.3% | no: P2-screened | +50/+38/+37 |

More tables: [results/phase2/step2b1_tables](../results/phase2/step2b1_tables/), with every comparison by line, speed, track, friction, corner and sector.

### What to keep in mind

- **Simulation, one tire model, three seeds, tracks that were used before.** The validation tracks support the result; they are not a final test. The final test tracks were not used.
- **The pushes are strong.** The yaw moment is above what the front tires can produce at friction 0.6. Their failure rates compare configurations, they are not rates to expect on a lap.
- **The policy drives outside its training range.** From 10 m/s on, 36 to 52% of its speed inputs lie outside it, for s1 already at 8.4 m/s.
- **SlipMPC's lap times leave out** Monza, Zandvoort or Oschersleben at friction 0.6 (one or two of 24 cells) and Austin at 0.6 (one of 16), where one of the two compared runs fails.
- **Added after the development results were known, all without influence on a rule:** the split by walls for pushes, the fastest speed per controller, and the tables that pool both sets.
- **Cost:** 4 hours instead of the 90 minutes that I had estimated. The smoke test had been too small to show how much eight processes slow each other down.

### Reproduce

```bash
uv run python -m pilot.families run dev --out runs/step2b1 --workers 8
```

```bash
uv run python -m pilot.families run val --out runs/step2b1 --workers 8
```

```bash
PYTHONPATH=. uv run python results/phase2/step2b1_analysis.py --runs runs/step2b1 --out runs/step2b1_tables --figures runs
```
