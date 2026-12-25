# Phase II, step 5: the final evaluation

**Status: driven once, on 24 and 25 December 2026. The rules are missed in both groups. 12 m/s on L2 stays an experimental configuration, and Phase I stays the default.**

Phase II has chosen its fastest configuration on ten tracks: 12 m/s, a line with 35 cm of room at every wall, and SlipMPC with the learned steering residual ([step 2B-1](phase2_step2b1.md)). This step drives it once on tracks that had no part in that choice, beside the frozen Phase I baseline. Then Phase II ends ([summary](phase2_summary.md)).

| Question | Answer |
| --- | --- |
| Is it faster? | **Yes, clearly.** 11.7% on the new geometries and 9.1% in the new directions, and every seed gains |
| Is normal driving as safe? | **Not with every seed.** Seeds 1 and 2 have no unsafe lap. Seed 0 loses the car in two corners in reverse at friction 0.6, in 6 of its 168 laps |
| Does it cope with disturbed starts as well? | **Not on the new geometries:** 22 failures instead of 7 in 1,200 screened starts. In the new directions 47 instead of 43 in 3,000, within the limit |
| With a push that turns the car? | **No.** 56 and 53% of them fail, instead of 11 and 18% |
| Is it as consistent? | **Yes.** Five laps in a row differ by 2 to 3 ms |
| Does it need more computing time? | **No.** 1.6 ms per step in the median, and 50 ms are available |
| Should it become the default? | **No.** Phase I stays the default |

Settings and rules: [configs/phase2_step5.yaml](../configs/phase2_step5.yaml). Program: [pilot/final.py](../pilot/final.py). Verdict and tables: [results/phase2/step5_analysis.py](../results/phase2/step5_analysis.py). Record of the freeze: [benchmarks/phase2_step5/protocol.json](../benchmarks/phase2_step5/protocol.json). How to repeat it: [reproducing.md](reproducing.md#repeat-the-final-evaluation-of-phase-ii).

## Protocol

Written, committed and pushed before the final tracks were opened. The maps of Montreal and Shanghai are not even on this computer until then.

**Question.** Does the selected configuration stay as safe as Phase I, and clearly faster, on tracks that played no part in choosing it?

### What is compared

| | Candidate | Reference: today's Phase I |
| --- | --- | --- |
| Top speed | **12 m/s** | 8.4 m/s |
| Line | **L2**, at least 35 cm of room wherever there is a wall | L0, the Phase I line |
| Controller | SlipMPC with the frozen steering residual, seeds 0, 1 and 2 | the same three |
| Acceleration and braking, cornering | 4 m/s², 4.94 m/s² | the same |

Every seed is compared with itself. Nothing is trained, tuned or chosen in this step, and the recovery controllers of steps 2C-0 and 2C-1 are not used.

### Tracks

Two groups. They answer different questions, so they are judged one by one and never averaged.

| Group | Tracks | What is new |
| --- | --- | --- |
| **New geometry** | Montreal and Shanghai, both directions | Everything. No part of this project has seen these maps |
| **New direction** | Budapest, Hockenheim, Melbourne, MexicoCity, MoscowRaceway, Nuerburgring, SaoPaulo, Sepang, Sochi and YasMarina, in reverse | The direction. Phase I drove these tracks forward in its own final test. Phase II has not used them |

The two directions of a map share its corners. So the first group holds two independent tracks, not four.

- **Lines.** Montreal and Shanghai come without a racing line. The generator of [step 0](phase2_benchmark.md#reverse-driving-and-generated-lines) makes their L0 from the map. L2 is then made from L0 by the unchanged rule of step 2B-1. One file per track serves both directions; reverse means the same line driven the other way.
- **Starts, gates and disturbed starts** are made on L0 by the unchanged rules of the [benchmark](phase2_benchmark.md), for each direction on its own, with fixed random numbers. Both arms get the same places on the map, the same friction and the same offsets.
- All of this is made once, from the maps alone, and committed before a controller drives.

### What is driven

| Per seed and arm | New geometry | New direction |
| --- | ---: | ---: |
| Normal laps: 3 starts at friction 0.6, 0.65, 0.8 and 1.0 | 48 | 120 |
| Flying-lap runs: a warm-up lap and five timed laps at each friction level | 16 | 40 |
| Disturbed starts, P2-screened | 400 | 1,000 |
| Disturbed starts, P2-raw | 400 | 1,000 |

### Rules

Those of the validation in step 2B-1. In each group, **every seed on its own** has to meet all five:

1. No more unsafe normal laps than the reference at any friction level. *Safe* means finished, never fully off the track, never more than 0.5 m from the line, and no step without an MPC solution.
2. At most 1 percentage point more failures in P2-screened: 4 of 400, or 10 of 1,000.
3. The same in P2-raw.
4. No more failed flying-lap runs.
5. At least 5% faster on flying laps, over the runs that are safe on both sides, averaged within each track and friction level first.

| Result | Recommendation |
| --- | --- |
| Both groups meet all five rules | **New default** |
| Only rule 3 is missed, in one group or both | A faster option. Phase I stays the default |
| Anything else | An experimental configuration. Phase I stays the default |

The weaker group decides. The counts are empirical limits on a finite sample, not a proof that two systems are equally safe.

**A known weakness is not covered by these rules.** On the ten tracks used so far, 55% of the pushes that turn the car ended in a failure at 12 m/s, against 21% with today's Phase I. That has been outside the rules since step 1.5, and it stays outside now. It is measured again here, and the recommendation has to name it whatever the verdict is.

### Reported without a rule

None of these arms can be selected, whatever it shows.

- **10 m/s on L2,** the more cautious speed for which the plan also asks for the gain.
- **What each part contributes.** *The line helps* counts as shown in a group if the candidate fails fewer raw starts than the same speed on L0, with the 95% interval below zero. *The residual helps* counts as shown if SlipMPC alone fails more raw starts than the residual with the same plan and line, with the interval above zero.
- **Pushes while driving,** moderate and strong, to the side and turning the car, on the straight and 10 m before each corner. *Yaw robustness is kept* if no seed fails more than 1 point more yaw pushes than the reference.
- **Recovery:** a whole lap after the first 20 disturbed starts of each track and direction, against the same lap undisturbed.
- **Consistency:** the spread of the five flying laps, the worst of them, and the spread over the three starts. More than 10 ms of extra spread is flagged.
- **Computing time** of a control step with the normal solver code, one lap after the other with nothing else running.
- Friction 0.55, sector times, places of failures, and policy inputs outside the training range.

Intervals are 95% bootstrap intervals. All runs of one start or corner stay together.

### If something does not work

- If the generator finds no valid line, or a start or a disturbance cannot be made by the frozen code, nothing is repaired and no other track is taken. The group is **incomplete** and cannot pass.
- Where L2 cannot have 35 cm on both sides, it goes to the middle, as its rule says, and the place is reported.
- If the program itself fails, it may be corrected without touching a rule, a setting or a scenario. The part is then driven again from its beginning, and the report says so.
- Every run counts. None is left out after the fact.

### Rehearsal

The whole program was run before the freeze on tracks that Phase II has used before: Silverstone in both directions as if it had no racing line, Monza in reverse, and Spielberg forward. None of this is a result of the evaluation, but it was seen before the freeze, so it is written down here.

- **It drives the same car as the earlier steps.** Spielberg forward gave 3,778 saved runs of steps 1, 1.5 and 2B-1 again, in every column and to the last saved digit.
- **Phase I copes with a generated line.** At Silverstone it has no unsafe normal lap on the supplied line or on the generated one. Each seed fails 4 of 100 raw starts on the generated line, and 5 to 7 on the supplied one.
- **The generator is reliable so far.** With the four tracks of step 0 and the six validation tracks, it has made a valid line for all ten with the supplied one withheld, planned 0.6% faster to 1.0% slower. L2 found its 35 cm everywhere.
- **The candidate has already missed a rule here.** At Silverstone on the generated line it fails 8 / 14 / 5 of 200 screened starts, against 1 / 1 / 1. 19 of these 27 are in reverse, nearly all at friction 0.6 and 0.65, and typically in fast bends that are taken while braking. On Monza in reverse and on Spielberg it met every rule. After yaw pushes it fails in about 50% of the cases, against 25%, as on the tracks before. Nothing was changed because of any of this: not the configuration, not a rule, not a track.
- **The rules are counted correctly.** A second count from the raw files, without the analysis code, gives the same numbers for every seed.
- **Cost.** 22 minutes with 8 workers for these four track directions. The evaluation has fourteen and should take about 75 to 80 minutes.

## Results

### The verdict

In brackets: the same seed with today's Phase I.

| | Unsafe normal laps | Failed P2-screened | Failed P2-raw | Failed flying-lap runs | Faster by | All five rules |
| --- | --- | --- | --- | --- | --- | --- |
| New geometry, s0 | 0 (0) of 48 | 9 (3) of 400 | 9 (5) of 400 | 0 (0) of 16 | 11.7% | **no** |
| New geometry, s1 | 0 (0) of 48 | 10 (3) of 400 | 10 (5) of 400 | 0 (0) of 16 | 11.7% | **no** |
| New geometry, s2 | 0 (0) of 48 | 3 (1) of 400 | 3 (4) of 400 | 0 (0) of 16 | 11.8% | yes |
| New direction, s0 | 6 (0) of 120 | 19 (15) of 1,000 | 21 (27) of 1,000 | 2 (0) of 40 | 9.2% | **no** |
| New direction, s1 | 0 (0) of 120 | 23 (19) of 1,000 | 25 (30) of 1,000 | 0 (0) of 40 | 9.1% | yes |
| New direction, s2 | 0 (0) of 120 | 5 (9) of 1,000 | 6 (23) of 1,000 | 0 (0) of 40 | 9.1% | yes |

Neither group passes. By the table fixed beforehand the result is **an experimental configuration, and Phase I stays the default**.

- **New geometry, seeds 0 and 1: too many failed disturbed starts.** 4 more than Phase I were allowed. In P2-screened, seed 0 has 6 more and seed 1 has 7 more. In P2-raw, seed 1 has 5 more.
- **New direction, seed 0: six unsafe laps.** All at friction 0.6, in one corner at SaoPaulo and one at YasMarina, from every start. Both failed flying-lap runs end in the same corners.
- **Everything else is met:** the lap time everywhere, the disturbed starts in the new directions, and all rules by seed 2 in both groups. That does not change the verdict. The three policies were trained in the same way, and to pick the one that passed would be to choose on the test.

![Per track and direction: lap time won by each seed, and failed disturbed starts of today's Phase I and of the candidate](assets/phase2/step5_result.png)

### Track by track

Three seeds. Gains from the slowest to the fastest seed, "→" from today's Phase I to the candidate. Unsafe laps of 36, disturbed starts of 300.

| | 12 m/s on L2 faster by | Seconds per lap | 10 m/s on L2 faster by | Unsafe laps | Failed P2-raw | Failed P2-screened |
| --- | --- | --- | --- | --- | --- | --- |
| Montreal | 12.4% | 4.7 s | 7.3% | 0 → 0 | 8 → 11 | 5 → 11 |
| Montreal, reverse | 12.4% | 4.7 s | 7.3% | 0 → 0 | 5 → 5 | 1 → 5 |
| Shanghai | 11.1% | 7.6 s | 6.7% | 0 → 0 | 0 → 2 | 0 → 2 |
| Shanghai, reverse | 11.1% | 7.6 s | 6.7% | 0 → 0 | 1 → 4 | 1 → 4 |
| Budapest | 7.2% | 4.0 s | 4.6% | 0 → 0 | 3 → 0 | 3 → 0 |
| Hockenheim | 9.2 to 9.3% | 4.6 s | 5.7 to 5.8% | 0 → 0 | 13 → 6 | 4 → 3 |
| Melbourne | 11.9% | 7.3 s | 7.3% | 0 → 0 | 7 → 9 | 4 → 7 |
| MexicoCity | 11.0% | 5.4 s | 6.6% | 0 → 0 | 11 → 2 | 8 → 2 |
| MoscowRaceway | 5.7 to 5.8% | 2.8 s | 3.4 to 3.5% | 0 → 0 | 6 → 8 | 3 → 8 |
| Nuerburgring | 10.9 to 11.0% | 6.7 s | 6.7 to 6.8% | 0 → 0 | 5 → 2 | 5 → 2 |
| SaoPaulo | 9.5% | 4.5 s | 5.8% | 0 → 3 | 10 → 9 | 7 → 9 |
| Sepang | 9.4% | 6.3 s | 5.9% | 0 → 0 | 3 → 2 | 0 → 2 |
| Sochi | 8.9 to 9.0% | 5.5 s | 5.3 to 5.4% | 0 → 0 | 17 → 10 | 8 → 10 |
| YasMarina | 7.4 to 7.5% | 4.2 s | 4.4 to 4.5% | 0 → 3 | 5 → 4 | 1 → 4 |

| | Faster by | Failed P2-raw | Failed P2-screened |
| --- | --- | --- | --- |
| New geometry, friction 0.6 | 11.7% | 6 → 13 of 300 | 5 → 13 |
| New geometry, friction 0.65 | 11.7% | 2 → 9 of 300 | 2 → 9 |
| New geometry, friction 0.8 | 11.7 to 11.8% | 6 → 0 of 300 | 0 → 0 |
| New geometry, friction 1.0 | 11.8% | 0 → 0 of 300 | 0 → 0 |
| New direction, friction 0.6 | 9.1 to 9.3% | 32 → 36 of 750 | 30 → 31 |
| New direction, friction 0.65 | 9.1% | 23 → 14 of 750 | 8 → 14 |
| New direction, friction 0.8 | 9.1 to 9.2% | 13 → 2 of 750 | 2 → 2 |
| New direction, friction 1.0 | 9.1 to 9.2% | 12 → 0 of 750 | 3 → 0 |

All the time is won on the straights. The corners cost 0.2 to 0.4% of the lap, because L2 is not made for lap time. Nearly all failures are at friction 0.6 and 0.65. At 0.8 and 1.0 the candidate fails in 2 of 2,100 raw starts, and Phase I in 31.

### Why it did not carry over

*Made after the results, to understand them. It changes none of them.* Program: [results/phase2/step5_causes.py](../results/phase2/step5_causes.py).

**1. The new line had less to repair.** The candidate fails about as often everywhere: in 1.7% of the raw starts on the ten tracks used before, 1.8% on the new geometries and 1.7% in the new directions. What differs is Phase I, with 3.7, 1.2 and 2.7%. On the ten tracks used for the choice, its line has less than 35 cm to a wall for 24 to 61% of the lap. On Shanghai it is 3%, on Montreal 18%. The longer this share, the more often Phase I fails (rank correlation 0.6). For the candidate it makes no difference (0.0).

| Share of the lap with less than 35 cm on the Phase I line | Tracks and directions | Failed P2-raw | Failed P2-screened |
| --- | --- | --- | --- |
| Less than a quarter | 6 | 17 → 27 of 1,800 | 7 → 27 of 1,800 |
| A quarter or more | 18 | 189 → 97 of 5,400 | 79 → 73 of 5,400 |

![Failed disturbed starts of today's Phase I and of the candidate on every track of Phase II, against the share of the lap on which the Phase I line is close to a wall](assets/phase2/step5_room.png)

So on the tracks used for the choice, the line saved more cars than the speed lost. Where the old line already has room, only the loss is left.

**2. The remaining risk is in the braking zones.** Failed raw starts of three seeds, by what the 12 m/s plan asks for where the start is. *Braking* means more than 0.5 m/s².

| | Runs | Today's Phase I | 12 m/s on L0 | 12 m/s on L2 | 10 m/s on L2 |
| --- | --- | --- | --- | --- | --- |
| New geometry: braking, planned faster than in Phase I | 159 | 2 | 11 | 11 | 7 |
| New geometry: everywhere else | 1,041 | 12 | 28 | 11 | 6 |
| New direction: braking, planned faster than in Phase I | 468 | 6 | 39 | 28 | 17 |
| New direction: everywhere else | 2,532 | 74 | 114 | 24 | 17 |

Where the car brakes from its new speed, it fails several times as often as Phase I, and the line helps little. Everywhere else it fails no more often than Phase I.

**3. Seed 0 loses the car in two corners.** At 8.4 m/s the plan begins to brake 2 and 3 m before these corners. At 12 m/s it is 14 m before both, where the road already bends. The rear tires reach the limit of their grip, and the rear slides out.

![Speed and slide angle in the two corners in which seed 0 loses the car, for all controllers at 12 m/s and for seed 0 at 10 m/s](assets/phase2/step5_corners.png)

On the same stretch, seed 1, seed 2 and SlipMPC alone slide by at most 9°, 8° and 15° at SaoPaulo and by at most 19°, 14° and 23° at YasMarina, and they get through. (At YasMarina, SlipMPC alone hits a wall later in the lap.) The line is not the cause: on L0, seed 0 fails in the same corners. With 10 m/s the braking begins 7 and 8 m before them, and seed 0 stays on the road. Why this policy loses the car and the others do not was not found. The corrections of all three are small there, at most 0.1 rad.

### What each part contributes

Seeds s0 / s1 / s2.

| | Unsafe laps | P2-screened | P2-raw | Failed flying-lap runs | Faster by |
| --- | --- | --- | --- | --- | --- |
| New geometry: today's Phase I | 0 / 0 / 0 | 3 / 3 / 1 | 5 / 5 / 4 | 0 / 0 / 0 | reference |
| New geometry: 12 m/s on L0 | 0 / 0 / 0 | 9 / 12 / 3 | 14 / 17 / 8 | 0 / 0 / 0 | 12.1 / 12.1 / 12.1% |
| New geometry: 10 m/s on L2 | 0 / 0 / 0 | 5 / 6 / 2 | 5 / 6 / 2 | 0 / 0 / 0 | 7.0 / 7.0 / 7.0% |
| New geometry: **12 m/s on L2** | 0 / 0 / 0 | 9 / 10 / 3 | 9 / 10 / 3 | 0 / 0 / 0 | 11.7 / 11.7 / 11.8% |
| New direction: today's Phase I | 0 / 0 / 0 | 15 / 19 / 9 | 27 / 30 / 23 | 0 / 0 / 0 | reference |
| New direction: 12 m/s on L0 | 6 / 0 / 0 | 26 / 38 / 16 | 51 / 62 / 40 | 2 / 0 / 0 | 9.6 / 9.5 / 9.5% |
| New direction: 10 m/s on L2 | 0 / 0 / 0 | 14 / 15 / 2 | 15 / 16 / 3 | 0 / 0 / 0 | 5.6 / 5.6 / 5.6% |
| New direction: **12 m/s on L2** | 6 / 0 / 0 | 19 / 23 / 5 | 21 / 25 / 6 | 2 / 0 / 0 | 9.2 / 9.1 / 9.1% |

SlipMPC without the residual, on the same plans and lines:

| | Unsafe laps | P2-screened | P2-raw | Failed flying-lap runs | Faster by |
| --- | --- | --- | --- | --- | --- |
| New geometry: today's Phase I | 0 of 48 | 5 of 400 | 7 | 0 of 16 | reference |
| New geometry: 12 m/s on L2 | 3 of 48 | 18 of 400 | 17 | 1 of 16 | 11.7% |
| New direction: today's Phase I | 6 of 120 | 48 of 1,000 | 59 | 2 of 40 | reference |
| New direction: 12 m/s on L2 | 9 of 120 | 65 of 1,000 | 74 | 3 of 40 | 9.2% |

The questions fixed beforehand:

| | Shown? | Points, 95% interval |
| --- | --- | --- |
| New geometry: the line helps | yes | −1.4 [−2.8, −0.2] |
| New geometry: the residual helps | yes | +2.4 [+1.2, +3.8] |
| New geometry: keeps yaw robustness | no | +47.6 [+42.2, +53.5] |
| New direction: the line helps | yes | −3.4 [−4.4, −2.3] |
| New direction: the residual helps | yes | +5.7 [+4.3, +7.1] |
| New direction: keeps yaw robustness | no | +37.4 [+33.6, +41.1] |

For yaw robustness, the number is that of the seed with the largest rise.

- **The line and the residual both do their part,** in both groups. The top speed alone brings all of the lap time.
- **10 m/s on L2 meets all five rules with every seed, in both groups.** It was driven for information, and the protocol rules out choosing it, whatever it shows. It was not the question of this test, so this is a good sign and not a confirmation. In the new directions its gain is close to the limit: 5.6%, and 5% were required.

### Disturbances

Disturbed starts, and pushes while driving on the straights and 10 m before corners. Three seeds together, today's Phase I → candidate. "New / saved": failed by the candidate only, and by Phase I only.

| | Runs | Failed | Share | New / saved | Points, 95% interval |
| --- | --- | --- | --- | --- | --- |
| New geometry: P2-raw | 1,200 | 14 → 22 | 1.2 → 1.8% | 15 / 7 | +0.7 [−0.5, +1.8] |
| New geometry: P2-screened | 1,200 | 7 → 22 | 0.6 → 1.8% | 15 / 0 | +1.2 [+0.5, +2.2] |
| New geometry: side pushes | 1,728 | 51 → 125 | 3.0 → 7.2% | 119 / 45 | +4.3 [+1.0, +7.8] |
| New geometry: yaw pushes | 1,728 | 189 → 970 | 11 → 56% | 810 / 29 | +45.2 [+40.6, +50.2] |
| New direction: P2-raw | 3,000 | 80 → 52 | 2.7 → 1.7% | 34 / 62 | −0.9 [−1.9, 0.0] |
| New direction: P2-screened | 3,000 | 43 → 47 | 1.4 → 1.6% | 32 / 28 | +0.1 [−0.6, +0.8] |
| New direction: side pushes | 4,024 | 368 → 251 | 9.1 → 6.2% | 200 / 317 | −2.9 [−5.6, −0.3] |
| New direction: yaw pushes | 4,024 | 709 → 2,121 | 18 → 53% | 1,542 / 130 | +35.1 [+32.4, +37.9] |

| Yaw pushes by seed | s0 | s1 | s2 |
| --- | --- | --- | --- |
| New geometry | 15 → 61% | 11 → 53% | 6 → 54% |
| New direction | 18 → 55% | 19 → 52% | 16 → 51% |

| By friction | 0.6 | 0.65 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- |
| New geometry: side pushes | 4 → 19% | 3 → 9% | 3 → 0% | 3 → 0% |
| New geometry: yaw pushes | 24 → 87% | 12 → 76% | 5 → 44% | 3 → 18% |
| New direction: side pushes | 11 → 15% | 10 → 8% | 8 → 1% | 7 → 1% |
| New direction: yaw pushes | 32 → 83% | 23 → 73% | 11 → 43% | 5 → 13% |

**A push that turns the car is the clear weakness of the faster car,** as on every track before. More than half of them end in a failure. Good grip helps but does not close the gap. No rule covers this, and it would weigh against a new default even if all rules were met.

### Consistency and recovery

| | Spread of five laps, s0 / s1 / s2 | Largest | Worst lap over the mean | Spread over three starts |
| --- | --- | --- | --- | --- |
| New geometry: 12 m/s on L2 | 2.3 / 2.6 / 1.7 ms | 5 ms | 9 ms | 12 / 12 / 14 ms |
| New geometry: today's Phase I | 1.7 / 2.9 / 2.4 ms | 9 ms | 10 ms | 9 / 8 / 8 ms |
| New geometry: 10 m/s on L2 | 2.5 / 2.1 / 2.5 ms | 7 ms | 9 ms | 7 / 9 / 6 ms |
| New geometry: 12 m/s on L0 | 3.4 / 2.6 / 2.9 ms | 11 ms | 17 ms | 15 / 13 / 16 ms |
| New direction: 12 m/s on L2 | 1.9 / 2.9 / 2.0 ms | 34 ms | 38 ms | 8 / 7 / 7 ms |
| New direction: today's Phase I | 1.8 / 1.7 / 1.8 ms | 5 ms | 8 ms | 7 / 7 / 6 ms |
| New direction: 10 m/s on L2 | 2.0 / 2.0 / 1.8 ms | 5 ms | 6 ms | 5 / 4 / 5 ms |
| New direction: 12 m/s on L0 | 2.1 / 1.9 / 2.1 ms | 11 ms | 18 ms | 7 / 7 / 7 ms |

No seed is flagged. The faster car repeats its laps as well as Phase I does. The largest spread, 34 ms, is seed 1 at YasMarina at friction 0.6, where it slides most.

A whole lap after a disturbed start, against the same lap undisturbed:

| | Runs | No undisturbed lap | Failed | Not back to normal | Back to normal after, median | Time lost, mean |
| --- | --- | --- | --- | --- | --- | --- |
| New geometry: 12 m/s on L2, s0 | 80 | 0 | 1 | 0 | 0.40 s | 3 ms |
| New geometry: 12 m/s on L2, s1 | 80 | 0 | 1 | 0 | 0.35 s | 4 ms |
| New geometry: 12 m/s on L2, s2 | 80 | 0 | 0 | 0 | 0.38 s | 4 ms |
| New geometry: today's Phase I, s0 | 80 | 0 | 1 | 0 | 0.35 s | 3 ms |
| New geometry: today's Phase I, s1 | 80 | 0 | 1 | 0 | 0.35 s | 4 ms |
| New geometry: today's Phase I, s2 | 80 | 0 | 1 | 0 | 0.35 s | 5 ms |
| New direction: 12 m/s on L2, s0 | 200 | 8 | 6 | 0 | 0.40 s | 3 ms |
| New direction: 12 m/s on L2, s1 | 200 | 0 | 3 | 0 | 0.40 s | 4 ms |
| New direction: 12 m/s on L2, s2 | 200 | 0 | 0 | 0 | 0.40 s | 3 ms |
| New direction: today's Phase I, s0 | 200 | 0 | 7 | 0 | 0.35 s | 3 ms |
| New direction: today's Phase I, s1 | 200 | 0 | 7 | 0 | 0.40 s | 3 ms |
| New direction: today's Phase I, s2 | 200 | 0 | 5 | 0 | 0.35 s | 2 ms |

Every car that finishes the lap is back to normal, after 0.4 s in the median, and loses a few milliseconds. Eight runs of seed 0 have no undisturbed lap to be compared with. That lap ends in one of its two corners, and so do these eight.

### Computing time

| | Laps | Median | 99th percentile, worst lap | Slowest step |
| --- | --- | --- | --- | --- |
| SlipMPC, today's Phase I | 14 | 1.5 ms | 3.9 ms | 8.1 ms |
| Residual s2, today's Phase I | 14 | 1.6 ms | 3.7 ms | 7.8 ms |
| SlipMPC, 12 m/s on L2 | 14 | 1.5 ms | 2.1 ms | 34.0 ms |
| Residual s2, 12 m/s on L2 | 14 | 1.6 ms | 1.7 ms | 3.1 ms |

A step has 50 ms. The residual adds about 0.1 ms to it, and the faster plan does not make it harder to solve.

### Friction 0.55

Below the range of training and never judged. Unsafe laps:

| | s0 | s1 | s2 |
| --- | --- | --- | --- |
| New geometry: 12 m/s on L2 | 3 of 12 | 3 of 12 | 0 of 12 |
| New geometry: today's Phase I | 3 of 12 | 0 of 12 | 0 of 12 |
| New direction: 12 m/s on L2 | 14 of 30 | 12 of 30 | 3 of 30 |
| New direction: today's Phase I | 9 of 30 | 6 of 30 | 6 of 30 |

## Limits

- **Two new maps.** Montreal and Shanghai are two independent tracks, each driven both ways. The other ten are new only in their direction.
- **Small numbers.** The new geometries miss by two, three and one failed starts. Other random starts could move a single seed to the other side of the limit. All seeds together point the same way: 15 new failures in P2-screened and none saved.
- **Generated lines.** On the two new maps, Phase I drives a line made by this project's generator, not one supplied with the map. In the rehearsal, too, the candidate missed the rule on screened starts on such a line.
- **The runs are not independent.** The simulator has no noise, and the seeds, starts and laps share the same corners. The intervals describe these tracks and seeds, nothing more.
- **The explanations came afterwards.** They fit the data of all 22 tracks, but no new test has checked them.
- **Simulation only.** No air drag, no sensor noise, no roll or lateral load transfer, and constant friction over a lap. The missing drag matters more at 12 m/s than at 8.4 m/s, so the gain on the straights is probably too high.
- **These tracks are used now.** Another final test needs new ones.

## Deviations

None in the evaluation. Every planned run was driven once, no program failed, and nothing was left out. No frozen file differed before the run, after it, or when this report was written.

- `run.json` says that the working copy was modified during the run. These were unfinished texts in three documentation files.
- The archive of Montreal held one hidden system file (`.DS_Store`) that is not part of the map. It was not unpacked.
- After the run, 14 evaluated laps were driven again to look at the two corners, ten of them for the figure. All 14 repeat the saved result.

## Checks

Run on 25 December 2026, after the evaluation:

- **Phase I drives exactly as before.** The full baseline check drives 352 laps with the packaged controllers and with the original runner: no difference in trajectory, outcome or lap time, and none to the 352 stored reference laps or to the 288 laps saved by the study.
- **The two kernels agree** (Rust and Python) in every step of their comparison.
- **All 142 tests pass,** 19 of them new. One applies the frozen rules to the published runs and has to find the saved verdict.
- **Nothing frozen has changed:** the 33 files of this protocol, and the code, settings and lines of steps 1.5 to 2C-1, by their hashes. Seven program files of step 0 were extended in steps 1 and 1.5, and not since. Every run records that.
- **The verdict was counted a second time** from the raw files, without the analysis code, for 12 and for 10 m/s and every seed. All numbers agree.
- **The tables come out again.** The published analysis, run once more on the published runs, writes the same 18 tables.
- **The reports match their data files** in all 788 checked rows, from step 1.5 to the summary of Phase II and the README.

```bash
uv run python -m pilot.baseline check --full && uv run python -m pilot.kernel_check
```

```bash
uv run python -m unittest discover -s tests && uv run python results/phase2/check_step2_reports.py
```

```bash
uv run python -m pilot.final check
```
