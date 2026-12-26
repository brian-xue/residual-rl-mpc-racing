# Phase IV-A: when does the learned residual help, and when does it hurt?

**Status: protocol fixed, nothing driven yet.**

The controller of Phases I and II is SlipMPC plus a learned steering correction, the residual. [Phase II](phase2_summary.md) ended with a configuration in which the residual saves many cars and loses a few. This step looks at both kinds, with the [branches of Phase III](console.md#branches): the same run, driven again to the last bit up to some moment, and then with another residual. It asks whether a later controller that switches the residual off or down at the right moment, **Phase IV-B**, would be worth building.

It is an analysis. No network is trained, no such controller is built, and no moment for an intervention is searched for. Controllers, policies, vehicle, lines, scenarios and saved results of Phases I to III stay as they are.

Settings: [configs/phase4a.yaml](../configs/phase4a.yaml). Program: [pilot/counterfactual.py](../pilot/counterfactual.py). Analysis: [results/phase4a/analysis.py](../results/phase4a/analysis.py). Cases and record of the freeze: [benchmarks/phase4a/](../benchmarks/phase4a/protocol.json).

## Protocol

Written, and committed together with the analysis program, before the cases were driven.

### Words

| | |
| --- | --- |
| **Configuration** | 12 m/s on L2, the one that Phase II selected. Policies: seeds 0, 1 and 2 |
| **Safe, failed** | by the rules of the benchmarks: no wall, spin or solver failure, always a tire on the track, never more than 0.5 m from the line |
| **Scenario** | track, direction, friction and start; for a push also the corner, the place, the size and the side |
| **Residual off** | SlipMPC goes on alone from the state that it has reached together with the residual |
| **Best fixed seed** | seed 2. It has the fewest failed pushes and disturbed starts on the development tracks |

### Three sets of tracks, never added up

| Set | Tracks | What it is used for |
| --- | --- | --- |
| **Development** | Austin, Catalunya, Silverstone, Spielberg | to find differences, and to fit the one model below |
| **Validation** | BrandsHatch, Monza, Oschersleben, Sakhir, Spa, Zandvoort | to see whether they hold. All rules are judged here |
| **Historical final test** | the fourteen track directions of [step 5](phase2_step5.md) | description only. It has been driven and read, so it is no test any more, and no rule uses it |

The validation tracks have been used in five steps of Phase II. "Holds on the validation tracks" is a second look, not a confirmation on fresh ground.

SlipMPC alone was never pushed on the final tracks at 12 m/s. The pushes there have no partner, so they are left out instead of driving new ones.

### 1. The saved runs, side by side

Every saved run with a residual is put beside the run of SlipMPC alone in the same scenario:

| | Residual safe | Residual failed |
| --- | --- | --- |
| **SlipMPC safe** | both succeed | RL causes failure |
| **SlipMPC failed** | RL rescues | both fail |

Separately for each set, seed and kind of run: normal laps, laps at friction 0.55 (below the training range), 16 more starts, flying-lap runs, P2-raw, P2-screened, and side and yaw pushes of both sizes. "RL causes failure" is a name for a cell of this table. The two cars reach a push in slightly different states, so it is not yet a statement about causes. That needs part 2.

### 2. The same state, another residual

**Cases.** Drawn once with a fixed random number ([cases.csv](../benchmarks/phase4a/cases.csv)):

- **Pushes** (development, validation): at random within each set, kind, size, seed and category, up to 30 for seed 2 and 12 for seeds 0 and 1. Pushes where a car would have failed without the push are left out.
- **Disturbed starts:** all that failed with the residual, all that it rescues, and 25 safe ones per set and seed.
- **Laps:** all that failed with the residual, and up to 10 rescued ones per set and seed. A rescued lap is looked at where SlipMPC alone fails.
- **Matches:** for every failure the most similar safe run of the same seed, at the same friction and with the same push: same track, place and direction if possible, then the closest speed. For a lap it is the same lap with another seed that gets through.

The random part carries weights, so that it stands for all saved runs of its set. Matches carry none. They are closer to failing than an average safe run, so what they lose is more than what all safe runs would lose.

**Branches.** Every case is driven again and has to end as it was saved. Then it is driven with a change that lasts to the end of the run:

| | Change |
| --- | --- |
| As it was | the original residual |
| Off | no residual |
| Half | 50% of it |
| Other seeds | the residual of each of the two other policies |
| *Controls* | 150% of the residual; a nudge of 0.03 rad to the left or right for 0.1 s |

The controls are there because a car on the edge can be saved by luck. In [step 2C-0](phase2_step2c0.md), tiny random changes of the commands saved 24% of the failed pushes. What an intervention brings has to be more than that. The nudge is as large as the residual is on average.

**Moments.** They follow from the event and are not varied to find a better one:

| | Moment | Why |
| --- | --- | --- |
| Push | when it begins | the whole response to the push, from one state |
| Push | 0.1 s later, when it has ended | the first moment at which the car has felt all of it. Only this one could be used by a controller |
| Disturbed start | the start | the offset is there from the beginning |
| Lap | 2 s before the first violation | hindsight: no controller knows it. Judged until 3 s after that violation, and for failed laps from friction 0.6 up also to the finish |

A branch counts only if it is the same as the original to the last bit up to the change.

### 3. Helpful and harmful

From the branch at the begin of the push, every push gets a class. This is about causes, because nothing else differs:

| | Safe with the residual off | Failed with it off |
| --- | --- | --- |
| **Safe as it was** | not needed | **helpful** |
| **Failed as it was** | **harmful** | no difference |

23 numbers describe the first 0.3 s after the push begins, up to the first violation: speed, curvature, friction, distance from the line, rotation that does not belong to the corner, sideslip, sliding of both axles, size and direction of the residual, direction of the MPC's correction, limits of steering, the MPC's own prediction and how wrong it was, how far the three policies disagree on the same inputs, and inputs outside the training range.

Each is compared between harmful and helpful pushes. The measure is how often a harmful one has the larger value (AUC, 0.5 = no difference). A difference counts as **confirmed** if the 95% intervals of the development and of the validation tracks are both on the same side of 0.5. Beside it stands the same number for all failures against all safe runs. A feature that does as well there says that the car is in trouble, not that the residual is to blame.

For the failed pushes, it is also counted which limits were reached before the first violation, and how long before.

### 4. What an intervention could bring

| Level | What it is | What it needs |
| --- | --- | --- |
| **Hindsight** | for every push the better of the branches, chosen after they have ended. It loses no safe car by definition | the future. An upper bound for these options, not a performance |
| **Fixed rule** | always off, always half, or always another seed after a push | only that a push is noticed |
| **Selector** | one choice at 0.1 s between going on, off and half, by a logistic regression on 19 measured or computed numbers. No friction, no tire forces, not told of the push. Fitted on the development tracks, looked up on the validation tracks | a projection from recorded branches. It is not driven, and it is given the moment of the push |

For each: failures saved, safe runs lost, the net change, and the failure rate beside that of the best fixed seed. The selector is one model with one setting. It answers whether the information is there at 0.1 s, and is no proposal for a controller.

### When would Phase IV-B be justified?

Judged on the pushes of the validation tracks with the best fixed seed, branched 0.1 s after the push begins. All three have to be met.

| | Needed |
| --- | --- |
| **Room** | Hindsight with off or half saves at least 25% of the failed pushes, and at least 10 points more than hindsight with the two nudges. 25% was the mark for a simple rule in [step 2C-0](phase2_step2c0.md) |
| **Signal** | The selector removes at least 10% of the failed pushes, net of new ones, and the 95% interval is above zero |
| **No harm** | The selector loses at most 1% of the safe pushes, the margin of Phase II |

If only *room* is met, there is something to gain but no sign that it can be recognized in time, and Phase IV-B is not justified as it was planned. If *room* is missed, switching the residual is the wrong lever.

### Expected

| | Expectation | Counts as shown if |
| --- | --- | --- |
| E1 | The failures that the residual causes can be undone at the push | off at the begin of the push saves at least half of the pushes called "RL causes failure", on each set |
| E2 | Half is the milder off | half loses fewer safe pushes than off and saves fewer failed ones, all seeds together, on each set |
| E3 | The residual hurts where it turns with the skid | it counters the rotation less in harmful than in helpful pushes, confirmed |
| E4 | The policies disagree where one of them is wrong | the disagreement is larger in harmful than in helpful pushes, confirmed |
| E5 | The MPC notices it | the violation of its own slip limit in its plan, or its prediction error, is larger in harmful than in helpful pushes, confirmed |

### Known before

- The reports of Phase II, and with them all totals per controller and set.
- The counts of the pairing on the development and validation tracks. They were needed to choose the sample sizes. So were the numbers of failed runs per seed, from which seed 2 is the best fixed one. The table of part 1 is therefore no surprise.
- The two laps at SaoPaulo and YasMarina in reverse that [Phase III](phase3_summary.md#the-two-demo-failures) had branched, and one yaw push at Spielberg that was branched to measure the computing time (failed with seed 0, safe with off, half, seed 1 and seed 2).
- **Rehearsal** on development cases: 26 of all kinds, then 122 pushes and disturbed starts, to see that the programs work, that branches are the same before the change and that saved rows come out again. Only that, the computing time and the average size of the residual (0.03 rad) were looked at. After it, the nudge was raised from 0.01 to 0.03 rad, and laps at friction 0.55 are no longer driven to the finish.

Intervals are 95% bootstrap intervals over corners or starts. They describe these tracks and these three policies, nothing more.
