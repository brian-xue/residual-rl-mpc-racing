# Phase II, step 2B-1: three lines, four top speeds

[Step 2B-0](phase2_step2b0_val.md) gave the 10 m/s plan a line with 35 cm of room where it is fast, and it kept Phase I robustness on ten tracks. Two questions are left. Does the same room help everywhere there is a wall, slow places included? And which top speed is worth its risk: 10, 12 or 14 m/s?

*The development tracks are judged, the validation tracks are still to come.*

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
