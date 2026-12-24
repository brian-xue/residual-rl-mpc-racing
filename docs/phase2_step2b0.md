# Phase II, step 2B-0: a line with more room to the walls

The [decision summary](phase2_decision_summary.md) proposed a small test. The rule that blocks a higher top speed is about disturbed starts, and most of the extra failures end at a wall the line passes closely. So: does a line with more room let the 10 m/s plan keep Phase I robustness, and what does the room cost?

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
