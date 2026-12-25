# Phase II, step 5: the final evaluation

**Status: protocol frozen, nothing driven yet.**

Phase II has chosen its fastest configuration on ten tracks: 12 m/s, a line with 35 cm of room at every wall, and SlipMPC with the learned steering residual ([step 2B-1](phase2_step2b1.md)). This step drives it once on tracks that had no part in that choice, beside the frozen Phase I baseline. Then Phase II ends.

Settings and rules: [configs/phase2_step5.yaml](../configs/phase2_step5.yaml). Program: [pilot/final.py](../pilot/final.py). Verdict and tables: [results/phase2/step5_analysis.py](../results/phase2/step5_analysis.py). Record of the freeze: [benchmarks/phase2_step5/protocol.json](../benchmarks/phase2_step5/protocol.json).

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
