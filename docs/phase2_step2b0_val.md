# Phase II, step 2B-0: the new line on the six validation tracks

On the four development tracks, a line with at least 35 cm of room to the walls let the 10 m/s plan meet every step 1 rule ([step 2B-0](phase2_step2b0.md)). Those tracks had suggested the idea, so they cannot confirm it. This test repeats it on the six validation tracks, with the same rule for the line and the same limits.

*Nothing has been driven for the comparison yet. This is the protocol.*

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
