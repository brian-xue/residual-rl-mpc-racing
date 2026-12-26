# Phase IV-A: when does the learned residual help, and when does it hurt?

**Status: analysis complete, 26 December 2026. Phase IV-B, switching the residual off or down after a push, is not justified by it.** [In short](#in-short), [recommendation](#recommendation). The later [Phase IV-B](phase4b.md) is another question: how fast the chance to intervene goes away after a push.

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

## Results

28,095 runs were driven from 3,026 cases: 12,340 on the development, 11,795 on the validation and 3,960 on the historical final tracks. Every branch was the same as its original to the last bit up to the change, and every original run that was driven to its end came out as it was saved (largest relative difference 5e-9, as much as the rounding of the saved tables to 9 digits can make). All numbers below are from [results/phase4a/tables/](../results/phase4a/tables/).

### In short

- **The residual helps far more often than it hurts.** With the best fixed seed, it decides 23% of the pushes on the validation tracks: it saves 20% and loses 2.5%. Nine of ten failures of that seed are not caused by the residual: with the residual off from the push on, the car fails as well.
- **Where it does hurt, that can mostly be undone.** Of the pushes called "RL causes failure", 70% on the development and 89% on the validation tracks are safe if the residual is switched off 0.1 s after the push begins (all seeds, weighted).
- **But there are few of them, and switching it off for all costs more than it brings.** The best choice in hindsight between going on, off and half saves 20% of the failed pushes on the validation tracks and 6% on the development tracks. A nudge of 0.03 rad for 0.1 s, chosen in hindsight between left and right, does as well: 19% and 11%.
- **One simple model did not recognize them well enough in time.** The selector brings 5% net on the validation tracks, with an interval from −4 to 13%, and loses 2.1% of the safe pushes.
- **All three rules are missed. Phase IV-B is not justified as it was planned.**

### The saved runs, side by side

![Pairs of runs with and without the residual, per kind, seed and set](assets/phase4a/pairs.png)

Runs with a residual against SlipMPC alone in the same scenario. The three sets are not added up. All kinds and the intervals are in [pairs.csv](../results/phase4a/tables/pairs.csv).

| Set | Kind | Seed | Both succeed | RL rescues | RL causes failure | Both fail | Runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Development | normal laps, friction 0.6 to 1.0 | 0 | 45 | 3 | 0 | 0 | 48 |
|  |  | 1 | 45 | 3 | 0 | 0 | 48 |
|  |  | 2 | 45 | 3 | 0 | 0 | 48 |
|  | normal laps, friction 0.55 | 0 | 2 | 4 | 0 | 6 | 12 |
|  |  | 1 | 2 | 10 | 0 | 0 | 12 |
|  |  | 2 | 2 | 10 | 0 | 0 | 12 |
|  | P2-raw | 0 | 374 | 17 | 2 | 7 | 400 |
|  |  | 1 | 374 | 17 | 2 | 7 | 400 |
|  |  | 2 | 376 | 19 | 0 | 5 | 400 |
|  | all pushes | 0 | 2019 | 414 | 113 | 654 | 3200 |
|  |  | 1 | 2071 | 351 | 61 | 717 | 3200 |
|  |  | 2 | 2093 | 427 | 39 | 641 | 3200 |
| Validation | normal laps, friction 0.6 to 1.0 | 0 | 68 | 4 | 0 | 0 | 72 |
|  |  | 1 | 68 | 4 | 0 | 0 | 72 |
|  |  | 2 | 68 | 4 | 0 | 0 | 72 |
|  | normal laps, friction 0.55 | 0 | 0 | 0 | 3 | 15 | 18 |
|  |  | 1 | 3 | 9 | 0 | 6 | 18 |
|  |  | 2 | 3 | 15 | 0 | 0 | 18 |
|  | P2-raw | 0 | 568 | 22 | 3 | 7 | 600 |
|  |  | 1 | 567 | 22 | 4 | 7 | 600 |
|  |  | 2 | 570 | 24 | 1 | 5 | 600 |
|  | all pushes | 0 | 853 | 268 | 115 | 492 | 1728 |
|  |  | 1 | 931 | 263 | 37 | 497 | 1728 |
|  |  | 2 | 930 | 339 | 38 | 421 | 1728 |
| Historical final test | normal laps, friction 0.6 to 1.0 | 0 | 153 | 9 | 3 | 3 | 168 |
|  |  | 1 | 156 | 12 | 0 | 0 | 168 |
|  |  | 2 | 156 | 12 | 0 | 0 | 168 |
|  | normal laps, friction 0.55 | 0 | 1 | 24 | 0 | 17 | 42 |
|  |  | 1 | 1 | 26 | 0 | 15 | 42 |
|  |  | 2 | 1 | 38 | 0 | 3 | 42 |
|  | P2-raw | 0 | 1305 | 65 | 4 | 26 | 1400 |
|  |  | 1 | 1302 | 63 | 7 | 28 | 1400 |
|  |  | 2 | 1308 | 83 | 1 | 8 | 1400 |

- Over all pushes of a set, every seed rescues at least twice as many as it loses, and seed 2 about ten times as many. With disturbed starts it is at least four times as many. Two kinds of run on the validation tracks go the other way, both with seed 0: moderate yaw pushes (65 rescued, 74 lost), and the laps at friction 0.55, below the training range (none rescued, 3 lost).
- Normal laps from friction 0.6 up are lost to the residual only on the historical final tracks, 3 of 168 with seed 0.
- Of the pushes that SlipMPC alone loses, 55 to 67% are lost with the residual too, depending on seed and set.

### The same state, another residual

![What a change 0.1 s after the push saves and loses](assets/phase4a/branches.png)

All pushes, seed 2, changed 0.1 s after the push begins. The upper five options need no knowledge of the future. The lower three choose the best run after it has ended. Lines are 95% intervals.

| Seed 2, 0.1 s after the push begins | Saves of the failed, development | Loses of the safe | Saves of the failed, validation | Loses of the safe | Net, validation, in % of the failed |
| --- | --- | --- | --- | --- | --- |
| Off | 5% | 14% | 15% | 22% | −46 [−72, −27] |
| Half | 5% | 4% | 19% | 5% | +5 [−5, 14] |
| Residual of seed 0 | 9% | 7% | 8% | 16% | −36 [−55, −20] |
| Residual of seed 1 | 8% | 6% | 12% | 11% | −18 [−33, −6] |
| *150% of it* | 2% | 12% | 2% | 29% | −77 [−104, −57] |

There are about three times as many safe pushes as failed ones, so a small share of them outweighs a larger share of the failed.

**Disturbed starts in this part are P2-raw and P2-screened together, each draw once.** The two sets share most of their draws, and P2-screened replaces those that fail its [fixed-action screen](phase2_benchmark.md). The table of the pairs above shows P2-raw alone, so the numbers from here on are slightly larger:

| Disturbed starts, all seeds | Draws per seed: raw / screened / together | RL rescues: raw / together | RL causes failure: raw / together | Both fail: raw / together |
| --- | --- | --- | --- | --- |
| Development | 400 / 400 / 433 | 53 / 53 | 4 / 4 | 19 / 19 |
| Validation | 600 / 600 / 632 | 68 / 74 | 8 / 9 | 19 / 19 |
| Historical final test | 1,400 / 1,400 / 1,440 | 211 / 215 | 12 / 12 | 62 / 67 |

**By group of the saved runs** (validation, all seeds, driven cases that are safe after the change):

| Group in the saved runs | As it was | Off | Half | Seed 0 | Seed 1 | Seed 2 | Nudge left | Nudge right |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pushes: RL causes failure | 0/116 | 101/116 | 92/116 | 32/75 | 54/79 | 60/78 | 60/116 | 14/116 |
| Pushes: RL rescues | 216/216 | 53/216 | 162/216 | 115/168 | 122/168 | 78/96 | 189/216 | 197/216 |
| Pushes: both fail | 0/169 | 18/169 | 24/169 | 14/121 | 19/121 | 51/96 | 25/169 | 9/169 |
| Pushes: both succeed | 216/216 | 214/216 | 215/216 | 147/168 | 163/168 | 90/96 | 204/216 | 198/216 |
| Disturbed starts, raw and screened: RL causes failure | 0/9 | 9/9 | 4/9 | 3/6 | 1/4 | 8/8 | 1/9 | 1/9 |
| Disturbed starts, raw and screened: RL rescues | 74/74 | 0/74 | 56/74 | 45/50 | 45/50 | 46/48 | 72/74 | 71/74 |

- What the saved runs only suggest holds for more than half of these pushes: from the same state, the car is safe without the residual. Switched off at the *begin* of the push, that is so in 80 of 123 on the development and 65 of 116 on the validation tracks. In the others, the state in which the car arrives matters as well.
- Another seed is not a safe exchange. Seed 2 saves the most of what the others lose, but the others lose much of what seed 2 holds.

**Failures and their most similar safe runs** (all seeds, off at the first moment):

| Set | Kind | Pairs | Failure saved | Safe neighbour lost |
| --- | --- | --- | --- | --- |
| Development | side pushes | 149 | 34 | 49 |
| | yaw pushes | 186 | 50 | 95 |
| Validation | side pushes | 94 | 29 | 59 |
| | yaw pushes | 178 | 46 | 108 |

Close to a failure, off loses about twice as many safe runs as it saves failed ones. With half it is the other way round for yaw pushes (59 to 32, and 88 to 55), and about even or better for side pushes (32 to 19, and 25 to 19).

**Laps.** Two seconds before the first violation, off saves 2 of the 25 failed laps on the validation tracks and none of 6 on the development tracks. Nearly all of these laps are at friction 0.55. Off there also loses 22 of 25 of the laps that another seed gets through at the same place, and seed 2, taken over at that moment, gets through 20 of the 22 laps that another seed and SlipMPC both lose.

**Historical final test** (description only). Off at the start is SlipMPC alone. So for disturbed starts, raw and screened together, it only gives back what the pairs say: it saves the 12 that the residual loses and loses the 215 that it rescues. Half keeps 178 of those 215 and saves 5 of the 12. Of the 67 that fail with the residual and without it, half saves 5, and seed 2 saves 45 of the 58 that belong to the other seeds. Of the 41 failed laps, 35 at friction 0.55, off saves 7 two seconds before the first violation and loses 18 of 32 matching laps. The two laps at SaoPaulo and YasMarina that Phase III had shown are among them.

### Helpful and harmful

By the branch at the begin of the push, in % of all pushes, weighted:

| | Helpful | Harmful | Not needed | No difference: fails either way | Harmful, of all failures |
| --- | --- | --- | --- | --- | --- |
| Development, seed 0 | 10.6 | 3.4 | 65.7 | 20.3 | 14% |
| Development, seed 1 | 8.8 | 1.1 | 67.4 | 22.6 | 5% |
| Development, seed 2 | 11.7 | 1.0 | 67.3 | 20.0 | 5% |
| Validation, seed 0 | 14.7 | 5.3 | 50.2 | 29.8 | 15% |
| Validation, seed 1 | 15.1 | 1.9 | 54.0 | 29.0 | 6% |
| Validation, seed 2 | 20.1 | 2.5 | 53.3 | 24.1 | 9% |

![How well each feature tells harmful from helpful pushes](assets/phase4a/contrasts.png)

Bold: confirmed. Features with a * are known only to the simulator. Eleven of the 23 are confirmed. The clearest:

| In harmful pushes, compared with helpful ones | AUC, development | AUC, validation | The same for failed against safe |
| --- | --- | --- | --- |
| the MPC plans more rear slip than it allows itself | 0.80 | 0.80 | 0.89 and 0.90 |
| the MPC predicts more rear slip | 0.81 | 0.81 | 0.92 and 0.91 |
| the MPC itself steers harder against the rotation | 0.78 | 0.78 | 0.89 and 0.92 |
| the MPC's prediction of the rotation is further off | 0.76 | 0.77 | 0.88 and 0.92 |
| friction is higher * | 0.73 | 0.75 | failures: lower, 0.24 and 0.32 |
| the residual is larger | 0.66 | 0.69 | 0.64 and 0.79 |

- **The MPC's own signals say that the car is in trouble, not that the residual is to blame.** Each of them tells failed from safe pushes better than harmful from helpful ones.
- **Friction is different: it points the other way.** Failures are more frequent at low friction, but failures *through the residual* are relatively more frequent at high friction. At friction 0.6, helpful pushes outweigh harmful ones 437 to 10 on the validation tracks, at 1.0 only 103 to 49. SlipMPC alone needs less help there. The controller does not know the friction.
- **How far the policies disagree is not confirmed** (0.57 and 0.62, and the first interval includes 0.5).

**Before the first violation.** Harmful pushes end later than those that fail either way: the median is 0.85 s against 0.59 s after the push begins on the development tracks, 1.09 s against 0.72 s on the validation tracks. In 64 of the 75 harmful pushes on the validation tracks the MPC plans too much slip before that, at the median 0.7 s before the violation. The servo runs at full speed and the rear slip is above the MPC's limit in all of them, at the median 0.05 s after the push begins. All of this also happens in the other failures ([before_violation.csv](../results/phase4a/tables/before_violation.csv)).

### What an intervention could bring

![Failure rate of the pushes on the validation tracks: fixed seeds, rules without a future, hindsight](assets/phase4a/levels.png)

Failed pushes in % of all, weighted. Changes at 0.1 s after the push begins:

| | | Development | Validation | What it is |
| --- | --- | --- | --- | --- |
| Fixed seeds | seed 0 / seed 1 | 23.7 / 23.8 | 35.1 / 30.9 | driven |
| | **seed 2, the best** | **21.0** | **26.6** | driven |
| Seed 2 with a fixed rule | always off after a push | 30.8 | 38.9 | driven, if the push is noticed |
| | always half after a push | 23.3 | 25.2 | driven, if the push is noticed |
| Seed 2 with the selector | going on, off or half | 21.2 (fitted here) | 25.3 | **projection**, given the moment of the push |
| Seed 2 in hindsight | nudge left or right | 18.7 | 21.4 | not achievable |
| | going on, off or half | 19.8 | 21.2 | not achievable |
| | going on, off, half or another seed | 18.3 | 20.9 | not achievable |

| Against the best fixed seed, validation | Failed pushes saved | Safe pushes lost | Net, in % of the failed |
| --- | --- | --- | --- |
| Hindsight: going on, off or half | 20% [13, 28] | 0 by definition | 20 |
| Selector | 11% | 2.1% [0.4, 4.7] | +5 [−4, 13] |
| Always half | 19% | 5.0% | +5 [−5, 14] |
| Always off | 15% | 22% | −46 [−72, −27] |

- Nothing that works without the future is better than seed 2 on both sets. Always half is 1.4 points better on the validation and 2.3 points worse on the development tracks.
- The selector chooses a change in 14% of the pushes. For all seeds together, it brings 8% net on the validation tracks [2, 15], and the most with seed 0 (13%). Seed 0 with the selector still fails more often (30.6%) than seed 2 without it.
- The choice of the seed is worth more than any of these rules: seed 2 instead of seed 0 removes 24% of the failed pushes on the validation tracks.
- For the saved runs as a whole, choosing in hindsight between SlipMPC and seed 2 would save 38 of 459 failed pushes (8%), and between SlipMPC and all three seeds 97 (21%).

### The rules

Pushes of the validation tracks, seed 2, 0.1 s after the push begins ([verdict.json](../results/phase4a/tables/verdict.json)):

| | Needed | Found | |
| --- | --- | --- | --- |
| **Room** | at least 25%, and 10 points more than the nudges | 20.3%, and 0.9 points more | **missed** |
| **Signal** | at least 10% net, interval above zero | 4.8% [−3.8, 13.3] | **missed** |
| **No harm** | at most 1% of the safe pushes lost | 2.1% [0.4, 4.7] | **missed** |

The counts of the saved runs were known when the rules were written. They showed already that seed 2 has few failures of the kind "RL causes failure", 38 of 459, so a miss of *room* was more likely than not. The branches could still have shown more, because a change after the push can also save cars that fail with and without the residual. It did, but not enough.

### The expectations

| | Result | |
| --- | --- | --- |
| E1 | Off at the begin of the push saves 80 of 123 and 65 of 116 of the pushes called "RL causes failure" | **shown** |
| E2 | Half loses far fewer safe pushes than off (8% against 19% on validation), but it does not save fewer failed ones there (23% against 19%). On development it does (7% against 8%) | **not shown**. Half is better than expected |
| E3 | The residual counters the rotation *more* in harmful pushes, not less (0.62 on both sets) | **not shown**, the opposite for all pushes together. See below, it depends on the kind of push |
| E4 | Disagreement between the policies: 0.57 [0.46, 0.68] and 0.62 [0.54, 0.70] | **not shown** |
| E5 | The MPC plans too much slip (0.80, 0.80) and mispredicts more (0.76, 0.77) | **shown**, but both say more about trouble than about the residual |

### Looked at afterwards

Exploratory, after the results were known ([after.py](../results/phase4a/after.py)). No rule uses it.

**Yaw and side pushes are two different cases.** The classes differ in the kind of push, so a difference can come from there. Within each kind:

| Harmful against helpful, AUC | Yaw, development | Yaw, validation | Side, development | Side, validation |
| --- | --- | --- | --- | --- |
| the residual steers against the rotation | 0.72 | 0.70 | 0.22 | 0.18 |
| the MPC plans too much slip | 0.81 | 0.80 | 0.61 | 0.67 |
| the MPC steers against the rotation | 0.76 | 0.71 | 0.75 | 0.75 |
| the MPC's prediction error | 0.66 | 0.63 | 0.83 | 0.90 |

After a harmful yaw push the residual steers *more* against the rotation than after a helpful one, after a harmful side push less. The one number for all pushes hides this. The MPC's signals point the same way in both kinds.

**The harm is one-sided.** Seed 0 loses 97 yaw pushes to the left on the validation tracks and 1 to the right, and 80 against 16 on the development tracks:

| Yaw pushes, validation, 432 in each direction | Pushed to the left: RL rescues / causes failure | To the right: RL rescues / causes failure | Residual after a push to the left / right (rad) |
| --- | --- | --- | --- |
| Seed 0 | 38 / 97 | 87 / 1 | −0.087 / +0.038 |
| Seed 1 | 57 / 19 | 69 / 2 | −0.048 / +0.025 |
| Seed 2 | 68 / 28 | 83 / 10 | −0.061 / +0.060 |

Seed 0 answers a push to the left more than twice as hard as one to the right, on both sets. For seed 1 the numbers look similar for another reason: it steers 0.03 rad to the right already before the push. The MPC countersteers at the same time. Of the 130 driven pushes to the left that failed, all seeds together, half saves 81, and a nudge to the *left*, against this correction, 61. A nudge to the right saves 5. That fits a correction that is too strong on this side, and with the nudge to the left saving more than the one to the right. It is not shown that the lopsided answer is the reason: seed 2 answers evenly and still loses more on the left. The direction of the curves does not explain it on the validation tracks, where the line is nearly straight at 45 of the 54 places. The room to the walls on both sides was not looked at.

### Limits

- **Four and six tracks, three policies.** The policies come from the same training with other random numbers. All tracks have been used before. The intervals describe these places, not new tracks.
- **The projection of the selector is not a drive.** It is told when the push begins, it decides once, and it is one plain model. A better one may find more. Its upper bound would be the 20% above, unless other changes are allowed.
- **Hindsight depends on the list.** More options always save more. Two arbitrary nudges do as well as off and half, so a part of what off and half save is the luck of cars on the edge.
- **Only one moment that a controller could use was looked at,** as planned. Whether an earlier or a later one is better was not searched for.
- **"Harmful" is about one change:** the residual off from the push to the end of the run. A residual can be wrong for 0.2 s and right afterwards.
- **Pushes** are 0.1 s long and of four kinds. SlipMPC alone was never pushed on the historical final tracks, so nothing is said about pushes there.
- **What was done to the older code:** nothing in controllers, policies, vehicle, lines, benchmarks or saved results. One test of Phase III said that no file directly in `pilot/` may know the debugging tool. [counterfactual.py](../pilot/counterfactual.py) is a study made with that tool, so the test now has this one exception, and it also checks that nothing depends on the study.

### Recommendation

**Phase IV-B, a controller that switches the residual off or down after a push, is not justified.** With the best policy there is little to win: at most a fifth of the failed pushes with perfect hindsight, no more than with a small nudge that is chosen in the same way, and a twentieth in the projection, with more new failures than allowed. About four of five failed pushes of seed 2 are not saved by any of the changes 0.1 s after the push: not by off, not by half, and not by another seed.

- **In this configuration, keep the residual on, and of the three seeds take seed 2.** Switching it off after every push raises the failed pushes on the validation tracks from 27 to 39%. The [recommended controller](phase2_summary.md#recommendation) stays the one of Phase I. Nothing here changes that.
- **No other step follows from this study by itself.** The clearest single weakness that it found is the one-sided harm of seed 0. Whether an even answer to left and right would remove it might be measured without a new network, by mirroring the inputs and outputs of the present ones on the same pushes. But this is about seed 0. Seed 2 answers evenly, and only 5 to 9% of its failures are due to the residual, so there is little to win with it in this way either.
- **Most failed pushes of seed 2 need something else than another residual,** or cannot be saved after 0.1 s. This study does not tell the two apart. [Step 2C-0](phase2_step2c0.md) had looked at what other steering could still save.

### Cases to open in the console

[results/phase4a/console/](../results/phase4a/console/) has 10 experiments. Each holds a run and its branches. They were drawn at random from their class ([console_cases.py](../results/phase4a/console_cases.py)), not picked, except for the two laps that Phase III had shown. They are driven with the solver of the console, and each ended as the study had recorded it.

| File | Set | Run | What to see |
| --- | --- | --- | --- |
| push-harmful | validation | BrandsHatch, friction 1, yaw push, strong, C6 straight, seed 2 | The residual loses the car. Off, half: safe |
| push-helpful | validation | Oschersleben, friction 0.6, side push, moderate, C5 approach, seed 2 | The residual saves the car. Off: wall. Half: safe |
| push-not-needed | validation | Monza, friction 1, yaw push, moderate, C3 approach, seed 2 | Safe with the residual, with half of it and without it. With seed 0: wall |
| push-no-difference | validation | Zandvoort, friction 0.65, side push, strong, C3 straight, seed 2 | Fails with every residual and without one |
| push-harmful-safe-neighbour | validation | BrandsHatch, friction 1, yaw push, strong, C4 straight, seed 2 | The most similar safe run of the first case. Safe without the residual too |
| push-only-another-seed-saves | validation | Sakhir, friction 0.6, yaw push, moderate, C1 approach, seed 2 | Fails with the residual, half of it and without it. Seed 1: safe |
| start-RL-causes-failure | historical final | Melbourne reverse, friction 0.6, disturbed start, seed 1 | 0.55 m from the line with seed 1. Safe with every change |
| lap-RL-rescues | validation | Zandvoort, friction 0.6, lap, seed 0 | SlipMPC alone fails near this place. From 2 s before it, every branch gets through |
| lap-SaoPaulo-reverse | historical final | SaoPaulo reverse, friction 0.6, lap, seed 0 | Spin. Off and half do not help. Seeds 1 and 2 finish safely |
| lap-YasMarina-reverse | historical final | YasMarina reverse, friction 0.6, lap, seed 0 | Wall. Off: hits another wall later. Half and seed 2 finish safely |

```bash
mkdir -p runs/console && cp results/phase4a/console/*.experiment.json runs/console/
```

```bash
uv run python -m pilot.console
```

They are in the panel *Runs and setup* under **Experiments**, all of them behind *All 10 experiments…*. A click drives every run in the file again and says whether it is the same. This needs [the policy](reproducing.md#get-the-policy).

![One harmful and one helpful push](assets/phase4a/example.png)

The first two of them. Top: what the MPC and the residual add to the steering angle of the curve. Below: the same car with the residual and with it switched off from the push on. Grey band: the push. Dashed: the first violation. Dotted: 0.5 m from the line.

### Run it again

Needs [the policy](reproducing.md#get-the-policy). The run takes about 40 minutes with 8 workers on an Apple M4 and refuses to start if settings, cases, code or protocol differ from the freeze.

```bash
uv run python -m pilot.counterfactual run --out runs/phase4a_again
```

```bash
PYTHONPATH=. uv run python results/phase4a/analysis.py --runs runs/phase4a_again --out runs/phase4a_again/tables
```

One case with all its branches, for example the harmful push above:

```bash
uv run python -m pilot.counterfactual show val-pushes-3455
```

Without `--runs` and `--out`, the analysis reads the published runs. [after.py](../results/phase4a/after.py) and [figures.py](../results/phase4a/figures.py) make the later tables and the figures.

**Checked on 26 December:** all 217 tests pass, none skipped. The full baseline check (352 laps), the kernel check, the check of the final evaluation and the check of the Phase II reports pass as before. The settings, cases, code and protocol are those of the freeze ([protocol.json](../benchmarks/phase4a/protocol.json)), and a test compares their checksums. The harmful push above was opened in the console: its trajectory is the saved one.
