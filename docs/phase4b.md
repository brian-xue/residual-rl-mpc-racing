# Phase IV-B: how fast does the chance for an intervention go away?

**Answer: about 40% of what another residual could save is gone within the first 50 ms, before a controller can know that anything has happened. The rest stays about the same for another 100 ms. It is small, and it cannot be recognized well enough. By the rules fixed beforehand Phase IV-C is not justified, and Phase IV should conclude.** Protocol first, then the [results](#results) and the [recommendation](#recommendation).

[Phase IV-A](phase4a.md) found little to gain from switching the learned steering residual off or down 0.1 s after a push. But its tables also held a hint. If the change comes *with* the push, the best choice in hindsight, another seed included, saves clearly more failed pushes. So the residual might matter after all, if only the change came early enough. This step measures how the benefit of an intervention falls with every 50 ms that it comes later, and whether anything is left of it once a controller can know that something has happened.

It is an analysis. No network is trained, no intervention controller is built, no policy is tuned. Controllers, policies, vehicle, lines, benchmarks and saved results of Phases I to IV-A stay as they are.

Settings: [configs/phase4b.yaml](../configs/phase4b.yaml). Program: [results/phase4b/run.py](../results/phase4b/run.py). Analysis: [results/phase4b/analysis.py](../results/phase4b/analysis.py). Cases and record of the freeze: [benchmarks/phase4b/](../benchmarks/phase4b/protocol.json).

## Protocol

Written, and committed together with the programs, before the cases were driven.

### Words

| | |
| --- | --- |
| **Configuration** | 12 m/s on L2, as in Phase IV-A |
| **Baseline** | seed 2, the best fixed policy. Every result is about what a change makes of *its* pushes |
| **Delay** | time from the begin of the push to the change: 0, 50, 100, 150 or 200 ms. The controller decides every 50 ms, so there is nothing in between |
| **Safe, failed** | by the rules of the benchmarks, as in Phase IV-A |
| **Hindsight** | the best of several runs, chosen after they have ended. An upper bound for these options, never a performance |

**0 ms cannot be reached by any controller.** A push begins at a control instant. What the controller measures at that instant is from before the push. The first measurement that contains anything of it comes 50 ms later. So 0 ms only says what somebody could do who knows that the push is coming. Everything that a controller might do begins at **50 ms**. The program checks this for every push: at 0 ms, car, actuators, controller and policy have to be in the same state as in the undisturbed run, to the last bit.

### Pushes

| Set | Tracks | Pushes with seed 2 | What it is used for |
| --- | --- | --- | --- |
| **Development** | Austin, Catalunya, Silverstone, Spielberg | the 395 of Phase IV-A, with their weights | to fit the one model below, and as a first look |
| **Validation** | BrandsHatch, Monza, Oschersleben, Sakhir, Spa, Zandvoort | the 351 of Phase IV-A, with their weights | all rules are judged here |
| **Historical final test** | the fourteen track directions of [step 5](phase2_step5.md) | up to 30 per kind, size and outcome, drawn here: 214 | description only. No rule uses it |

The three sets are never added up. The weights make the drawn pushes stand for all saved ones: 3,160 on the development and 1,728 on the validation tracks. The matches of Phase IV-A have no weight and are left out.

On the historical final tracks Phase IV-A had no pushes, because SlipMPC alone was never pushed there. Here every push is compared with itself, so they can be described.

**Strong yaw pushes** cause most of the failures, and Phase IV-A had drawn only 30 of the 328 and 272 that fail with and without a residual. 100 more of them per set are driven. They are used for the tables of strong yaw pushes only, with weights of their own. The totals and the rules keep the pushes and the weights of Phase IV-A.

### Interventions

From one and the same state, at each of the five delays ([cases.csv](../benchmarks/phase4b/cases.csv), 41 runs per push):

| | From the delay on |
| --- | --- |
| As it was | seed 2 goes on |
| **Changes** | residual off; 50% of it; the residual of seed 0; the residual of seed 1. To the end of the run |
| *Nudges, the controls* | seed 2 goes on, and for 0.1 s 0.03 or 0.06 rad are added to the steering, to the left or to the right |

There are as many nudges as changes, because the best of four runs is better than the best of two, whatever they are. ±0.03 rad is the nudge of Phase IV-A. ±0.06 rad was added to have four, and because a switch to another seed can be a larger step than 0.03 rad. The size of every step is reported. What the changes bring has to be more than what the nudges bring. Otherwise it is the luck of cars on the edge, not the merit of the residual.

A push that breaks a rule before the change could begin counts as failed and **not saved at that delay**. It stays in every denominator. So every delay is judged on the same pushes, and differences between delays are paired.

### When can it be known?

Three questions, each from what the controller has measured or computed itself (exact measurements, as everywhere in this project):

1. **Is there a push?** Five signals: yaw rate that does not belong to the line, its change and that of the sideslip since the last instant, and how far yaw rate and sideslip are from what the MPC had planned for now. The alarm level of each is 1.25 times the largest value that 99% of the undisturbed runs on the development tracks reach, the rule of [step 2C-0](phase2_step2c0.md). False alarms are counted on the undisturbed runs of all sets.
2. **Will this one fail?** and
3. **Which change would help?** The model below, judged by how often it puts the right one of two pushes first (AUC, 0.5 = no better than chance).

### What closes the window?

- **From the command to the car.** For every change: how much the steering command differs, when the wheels stand differently by 0.01 rad (0.6 degrees), and what has come of it after 100 ms. The steering answers 20 ms late and turns at 3.2 rad/s at most. While it turns at full speed anyway, another command changes nothing.
- **State of the car** at each delay: rotation, sideslip, slip of both axles compared with that of the largest side force, grip in use.
- **With a limit lifted** (*physically relaxed*, no controller has this): from the delay on seed 2 drives on unchanged, but without the steering delay, without the rate limit, without both ("instant"), or with full grip. The tools are those of step 2C-0.
- **The best steering of any kind** (*privileged*): from the delay on, a search over steering sequences on the true model of the car, which knows the friction and the push. For the failed pushes. If it saves a car, there was still time. It finds not everything, so it is a lower bound of what can be saved.

### What an online choice could bring

A projection as in Phase IV-A, for each delay from 50 ms on: one logistic regression per option on 22 numbers that the controller has at that instant (the 19 of Phase IV-A, the residuals of seeds 0 and 1, and the direction of the rotation). It chooses once between going on and the four changes. The choices are looked up among the recorded branches. Nothing is driven with them. It may only change something after an alarm.

- **Plain:** the option with the best chance to stay safe.
- **Cautious:** a change only if it promises at least a certain gain. This margin is the smallest of 12 fixed values that keeps the harm on the development tracks at 1% or less.

Fitted on the development tracks, looked up on the others. The numbers for the development tracks themselves come from models that have not seen the track. The same model choosing among the four nudges is the control. It is one plain model with one setting. It tells whether the information is there, and is no proposal for a controller.

### When would Phase IV-C be justified?

Phase IV-C would be an online detection of the risk and a choice of the intervention. It is judged on all pushes of the **validation** tracks. All three have to be met **at one and the same delay of 50 ms or more**.

| | Needed |
| --- | --- |
| **Room** | Hindsight with the four changes saves at least 25% of the failed pushes, and at least 10 points more than hindsight with the four nudges, with the interval of this difference above zero |
| **Signal** | The cautious choice removes at least 10% of the failed pushes, net of new ones, with the interval above zero |
| **No harm** | The cautious choice loses at most 1% of the safe pushes |

The marks are those of Phase IV-A. Four delays are four chances, so the intervals of the rules are 98.75% wide instead of 95%.

- **50 ms preserves a meaningful opportunity** if *room* is met at 50 ms.
- If all three are met somewhere, Phase IV-C is justified, with that delay.
- If only *room* is met, there is an opportunity but no sign that it can be recognized. Phase IV-C is not justified as planned, and the open question is one of sensing.
- If *room* is missed at every delay that a controller can reach, choosing between residuals is the wrong lever, and Phase IV should conclude.

The sample can show large effects, not small ones: in Phase IV-A the 95% intervals of such shares reached about 8 points to either side.

### Expected

| | Expectation | Counts as shown if |
| --- | --- | --- |
| W1 | The chance goes away with time | the four changes save fewer failed pushes in hindsight at 200 ms than at 0 ms, interval above zero, on development and validation |
| W2 | Most of it is gone before anything can be known | they lose more from 0 to 50 ms, interval above zero, than from 50 to 100 ms, on both |
| W3 | Even at 0 ms much of it is luck | at 0 ms the four changes save less than 10 points more than the four nudges, on both |
| W4 | At 50 ms the steering is busy | after yaw pushes, the wheels take 50 ms or more (median) to stand 0.01 rad differently after a change at 50 ms, on both |
| W5 | The steering is the limit, not the choice of the residual | instant steering for the unchanged seed 2 from 100 ms on saves more than the four changes in hindsight, interval above zero, on both |
| W6 | The push is noticed at once, its outcome is not known | at 50 ms at least 95% of the yaw pushes have raised an alarm, and "will this one fail?" is answered better at 200 ms than at 50 ms, on both |
| W7 | At 50 ms the car could still be saved | the search saves at least half of the failed pushes from 50 ms on, on both |

### Known before

- **All results of Phase IV-A.** It had driven off, half and both other seeds at 0 and 100 ms, and ±0.03 rad at 100 ms, for the same pushes. These branches are driven again and have to end in the same way. In hindsight, with seed 2: at 0 ms the four changes save 25% of the failed pushes on the development and 37% on the validation tracks, at 100 ms 13% and 21%. The two nudges at 100 ms save 11% and 19%. So the values at 0 and 100 ms are no news, and W1 is likely. **New** are 50, 150 and 200 ms, every nudge except ±0.03 rad at 100 ms, all pushes on the historical final tracks, and everything under "When can it be known?" and "What closes the window?" for this configuration.
- **Step 2C-0:** on the line L1, at four speeds and with several controllers, the search saved 66% of 173 failed yaw pushes from 50 ms on and 50% from 200 ms on, and instant steering from the push on nearly all. W5 and W7 come from there.
- **Rehearsal:** three pushes each from the development and the historical final set with all branches, to see that branches are the same before the change, that saved rows come out again, and how long it takes. Two development places with the relaxed limits and the search, for the time, and to see that a limit lifted at 0 ms gives what the tool of step 2C-0 gives. No outcome was printed. The analysis was tried on made-up outcomes.

Intervals are bootstrap intervals over corners, 95% if nothing else is said. They describe these tracks and these three policies, nothing more.

## Results

1,160 pushes with 41 runs each were driven, 47,560 runs in all, and 18,920 more with one limit lifted. The search ran 2,330 times. Every branch was the same as its original to the last bit up to the change. At 0 ms every push was in the same state as the undisturbed run. The branches that Phase IV-A had driven already ended in the same way, all 8,206. No push broke a rule earlier than 0.25 s after it began, so none was too late for a change at any of the delays. All numbers below are from [results/phase4b/tables/](../results/phase4b/tables/).

### In short

- **The largest drop comes before a controller can know of the push.** In hindsight, the four changes of the residual save 37% of the failed pushes on the validation tracks if they come with the push, and 23% if they come 50 ms later. On the development tracks it is 25% and 15%. So about 40% of it is gone after 50 ms.
- **What they save at 0 ms is not a merit of the residual.** Four small steering nudges save twice as many at that moment: 77% and 52%. The hint from Phase IV-A had no such control.
- **After that, waiting costs little for a while.** From 50 to 150 ms the changes save about the same. After a yaw push the steering turns at full speed in this time. A change made at 50 ms is felt at the wheels about 120 ms after the push began, when the push is already over.
- **50 ms does not preserve a meaningful opportunity by the rule, though it is close.** 22.8% where 25% were needed. The interval, 15 to 32%, includes the mark.
- **At 50 ms it can be told quite well which pushes will fail, but hardly which change would help** (AUC 0.89 and 0.60 on the validation tracks, 0.5 is chance). The cautious online choice gains nothing at 50 ms (−2% net, 10% needed) and at most 5% later.
- **The rules are missed at every delay. Phase IV-C is not justified, and I recommend to conclude Phase IV.**

### How fast the opportunity goes away

Failed pushes that are saved in hindsight, all pushes, with 95% intervals. Baseline is seed 2, which fails 21% of the pushes on the development, 27% on the validation and 27% on the historical final tracks.

| Set (failed pushes driven) | Best of | 0 ms | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Development (155) | four changes | 25% (16–35) | 15% (9–23) | 13% (7–20) | 13% (7–20) | 10% (5–16) |
| | *four nudges* | 52% (44–61) | 7% (3–13) | 13% (6–21) | 17% (10–24) | 10% (5–16) |
| Validation (111) | four changes | 37% (28–46) | 23% (15–32) | 21% (14–29) | 22% (14–31) | 14% (8–20) |
| | *four nudges* | 77% (66–87) | 10% (5–16) | 29% (21–37) | 34% (22–45) | 30% (19–41) |
| Historical final (94), description only | four changes | 28% (19–38) | 21% (11–32) | 19% (11–31) | 20% (11–31) | 5% (2–10) |
| | *four nudges* | 77% (65–87) | 7% (3–12) | 17% (8–27) | 26% (15–40) | 11% (5–20) |

![Failed pushes that can still be saved, by the time of the change](assets/phase4b/window.png)

Of the pushes that a change saves at 0 ms, 82% on the development and 96% on the validation tracks are also saved by one of the nudges at 0 ms. The figure below shows how that can happen. Seed 1 steers 0.05 rad to the right just when a push to the left begins. It cannot know of the push. It is the right direction by chance, and with that the car is saved. The same switch 50 ms later or more changes nothing: the wheels are on the same ramp as without it.

![One push and the same change at each delay](assets/phase4b/example.png)

### Each change on its own

This is a rule that needs no future: do it after every push. It is what a controller could do without any detection of the risk.

| Net of new failures, share of the failed pushes | 0 ms | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- | --- |
| Residual off, development | −51% | −56% | −47% | −41% | −44% |
| Residual off, validation | −66% | −64% | −46% | −45% | −47% |
| Half, development | −8% | −14% | −11% | −9% | −9% |
| Half, validation | +1% | 0% | +5% | +7% (−2 to 16) | +1% |
| Seed 0, development | −20% | −18% | −19% | −16% | −7% |
| Seed 0, validation | −39% | −38% | −36% | −32% | −13% |
| Seed 1, development | −25% | −17% | −14% | −11% | −14% |
| Seed 1, validation | −27% | −24% | −18% | −15% | −19% |

Only half is ever above zero, only on the validation tracks, and its interval includes zero. **No change that is always made beats the best fixed policy on both sets.** Safe pushes are about three times as many as failed ones, so a small share of them that is lost weighs more than it looks.

![What every change saves and loses](assets/phase4b/single.png)

### Kinds of pushes, strength and friction

Saved in hindsight by the four changes / *by the four nudges*:

| | Failed: dev, val | Development 0 ms | 50 ms | 150 ms | Validation 0 ms | 50 ms | 150 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Yaw, moderate | 49, 56 | 36 / *79* | 26 / *16* | 19 / *26* | 52 / *94* | 50 / *18* | 49 / *49* |
| **Yaw, strong** | 142, 142 | 22 / *59* | 12 / *2* | 11 / *17* | 27 / *75* | 12 / *6* | 12 / *22* |
| Side | 64, 13 | 26 / *13* | 22 / *4* | 19 / *7* | 15 / *8* | 23 / *15* | 15 / *8* |
| Yaw, friction 0.6 | 42, 23 | 17 / *47* | 13 / *12* | 11 / *19* | 6 / *53* | 10 / *2* | 10 / *7* |
| Yaw, friction 0.65 | 26, 35 | 27 / *72* | 8 / *1* | 4 / *10* | 32 / *86* | 19 / *10* | 19 / *28* |
| Yaw, friction 0.8 | 18, 32 | 51 / *97* | 26 / *6* | 26 / *43* | 78 / *94* | 42 / *15* | 42 / *73* |

In percent of the failed ones. For strong yaw pushes the 100 additional ones per set are included.

![The same by kind, strength and friction](assets/phase4b/groups.png)

- **Strong yaw pushes** cause most failures, and there the opportunity is smallest: half of the little that is there at 0 ms is gone at 50 ms. About one in eight is left.
- **Moderate yaw pushes** are the best case. At 50 ms a change saves half of the failed ones on the validation tracks and a quarter on the development tracks. On the validation tracks almost all of that is off or half.
- **Side pushes** do not follow the pattern: hardly any loss with time, and the changes save more than the nudges at every delay on both sets. But only 13 failed ones were driven on the validation tracks. One car more or less changes the share by about 8 points there.
- **Less friction, less to save.** At 0.6, one failed yaw push in ten is saved at 50 ms. At friction 1 only 5 and 8 failed, too few to say anything.

### When it can be known

| | 0 ms | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- | --- |
| Alarm after a yaw push, all sets | 0% | 100% | 100% | 100% | 100% |
| Alarm after a side push, dev / val | 0% | 71 / 50% | 74 / 52% | 74 / 52% | 75 / 55% |
| Will it fail as it is? AUC, dev / val | – | 0.88 / 0.89 | 0.91 / 0.93 | 0.93 / 0.95 | 0.96 / 0.95 |
| Which change would help? Mean AUC of the four, dev / val | – | 0.52 / 0.60 | 0.54 / 0.51 | 0.63 / 0.55 | 0.62 / 0.67 |

False alarms: 0 of 277 undisturbed runs on the development tracks, 9 of 196 on the validation and 8 of 171 on the historical final tracks.

![When the push and its outcome are known](assets/phase4b/known.png)

**Danger is easy to see, the remedy is not.** Which pushes will fail goes with how fast the car turns and how much of the grip at the rear is used. Which residual would be better is close to a guess at 50 and 100 ms, and not much better known later. The numbers of single changes scatter from 0.30 to 0.77 on 34 to 158 pushes that matter, so none of them should be read alone. Measurements are exact here. With sensor noise the alarm would come later or less reliably.

### What closes the window

**The steering is busy.** The first command that answers a yaw push is given at 50 ms. It is so large that the steering reaches its rate limit of 3.2 rad/s in every driven yaw push of all sets, in the control interval from 50 to 100 ms and in the next one ([after_servo.csv](../results/phase4b/tables/after_servo.csv)). Another command does not make it any faster. It can only make it stop earlier or later.

| After yaw pushes, median, dev / val | 0 ms | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- | --- |
| Difference of the command, four changes (rad) | 0.018 / 0.018 | 0.026 / 0.027 | 0.033 / 0.034 | 0.032 / 0.032 | 0.027 / 0.028 |
| Wheels stand 0.01 rad differently after (ms) | 30 / 110 | 70 / 70 | 70 / 80 | 40 / 30 | 50 / 40 |
| So, counted from the push (ms) | 30 / 110 | 120 / 120 | 170 / 180 | 190 / 180 | 250 / 240 |

A change at 50 ms is felt at the wheels about 120 ms after the push has begun, when the push itself is over. One at 100 ms is felt at 170 to 180 ms, and one at 150 ms hardly later than that. So for the first 100 ms after the first sign, a change mostly waits for the steering. That fits how little it matters whether the residual is changed at 50, 100 or 150 ms: of what is saved at 50 ms, 91% on the development and 97% on the validation tracks is still saved at 100 ms.

**The rear axle is at its limit.** At 100 ms the failed cars that no change saves use 98 to 99% of the grip at the rear (median), turn 4.2 to 4.3 rad/s faster than the corner asks for, and at 150 ms their rear tires are past the slip of the largest side force. The failed ones that a change can save turn at 3.1 to 3.2 rad/s, as fast as those that are safe anyway. So they are the ones close to the edge.

**With a limit lifted,** the unchanged seed 2 would save:

| Share of the failed pushes, dev / val | From 0 ms | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- | --- |
| Steering without delay and rate limit | 78 / 97% | 78 / 97% | 73 / 91% | 44 / 70% | 34 / 49% |
| Only without the rate limit | 59 / 93% | 59 / 93% | 47 / 76% | 27 / 61% | 18 / 46% |
| Only without the 20 ms delay | 56 / 70% | 54 / 64% | 22 / 28% | 17 / 22% | 18 / 26% |
| Full grip | 89 / 84% | 88 / 80% | 78 / 71% | 60 / 51% | 38 / 43% |
| *Real car, four changes in hindsight* | *25 / 37%* | *15 / 23%* | *13 / 21%* | *13 / 22%* | *10 / 14%* |

![With one limit lifted](assets/phase4b/limits.png)

With an instant steering from 50 ms on or later, the unchanged policy saves three to six times as many as the best choice between residuals. Side pushes are different: a faster steering saves at most 4% of them, full grip 56 to 100%.

**There is still time, but not for the residual.** The search, which knows the push, the friction and the true model, finds a steering that saves 41% of the failed pushes on the development and 56% on the validation tracks from 50 ms on, and 38% and 54% from 100 ms on. For strong yaw pushes it is 30 and 36% at 50 ms. No controller has this knowledge.

### What an online choice could bring

A projection from the recorded branches, nothing was driven with it.

| Cautious choice, validation | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- |
| Hindsight with the same four changes | 23% | 21% | 22% | 14% |
| Saved by the choice | 0.7% | 1.4% | 4.9% | 3.1% |
| Safe pushes lost | 1.1% | 0.8% | 0.0% | 0.4% |
| **Net gain** (98.75% interval) | **−2.4%** (−7.0 to 0.3) | **−0.7%** (−3.7 to 1.3) | **+4.9%** (0.7 to 12.0) | **+2.0%** (−2.2 to 9.2) |
| Net gain on the development tracks | +0.8% | +0.8% | +0.9% | +1.4% |
| *The same model with the four nudges, net* | *+0.5%* | *+4.2%* | *+8.7%* | *+7.8%* |

The plain choice changes more. It brings −0.1, +2.4, +3.0 and +6.2% net on the validation tracks, also below 10% at every delay, and −8.5, −4.0, −4.3 and +0.2% on the development tracks. From 100 ms on, the same model does better with the nudges on the validation tracks, though not on the development tracks. So the residual is not the better lever here either.

### The rules

Validation tracks, all pushes.

| | Needed | 50 ms | 100 ms | 150 ms | 200 ms |
| --- | --- | --- | --- | --- | --- |
| **Room:** four changes in hindsight | at least 25% | **22.8%** | **21.3%** | **22.3%** | **13.9%** |
| more than the four nudges | at least 10 points, interval above 0 | 12.8 (1.3 to 24.6) | **−7.5** | **−11.6** | **−16.1** |
| **Signal:** net gain of the cautious choice | at least 10%, interval above 0 | **−2.4%** | **−0.7%** | **4.9%** | **2.0%** |
| **No harm:** safe pushes lost | at most 1% | **1.1%** | 0.8% | 0.0% | 0.4% |

Bold is missed. *Room* is missed at every delay that a controller can reach. For this case the protocol says: choosing between residuals is the wrong lever, and Phase IV should conclude.

At 50 ms *room* is missed by 2.2 points, and the sample is too small to tell 22.8 from 25%. The decision does not hang on it. With *room* met, *signal* would still be missed by far, at every delay. And the 12.8 points over the nudges say more about the nudges: a nudge lasts 0.1 s, and at 50 ms the busy steering swallows it. The changes themselves save no more at 50 ms than at 150 ms.

### The expectations

| | | Development | Validation | |
| --- | --- | --- | --- | --- |
| W1 | The chance goes away with time: 0 minus 200 ms | 15.2 points (from 8.2) | 23.0 (from 14.9) | shown |
| W2 | Most of it before anything can be known: 0 to 50 / 50 to 100 ms | 10.1 / 2.2 | 14.2 / 1.4 | shown |
| W3 | Much of it is luck: changes minus nudges at 0 ms | −27 | −40 | shown |
| W4 | At 50 ms the steering is busy: time until the wheels differ | 70 ms | 70 ms | shown |
| W5 | The steering is the limit: instant steering from 100 ms minus four changes | +60 points (from 44) | +70 (from 60) | shown |
| W6 | Yaw pushes noticed at 50 ms; AUC at 50 / 200 ms | 100%; 0.88 / 0.96 | 100%; 0.89 / 0.95 | shown |
| W7 | The search saves half from 50 ms on | 41% | 56% | **not shown** |

W6 holds as it was written, but its title is too strong: the outcome is known quite well at 50 ms already.

### Looked at afterwards

Exploratory, with [after.py](../results/phase4b/after.py), after the results were known. No rule uses it.

- **Which nudge saves at 0 ms?** The one against the push. 0.06 rad against it save 52% of the failed pushes on the development and 75% on the validation tracks and lose 1 and 2% of the safe ones. 50 ms later the same nudge saves 5 and 6%. But the direction would have to be known before the push begins.
- **From 100 ms on it turns around.** Nudges *with* the push, which means less countersteering, then do better than those against it. The best, 0.03 rad for 0.1 s at 150 ms, would bring +11% net on the validation tracks, but only +3% on the development and historical final tracks. One of 20 combinations of nudge and delay is the best one by chance too. It fits what Phase IV-A had seen, that some corrections are too strong, and it is not a result.
- **A comparison that looks like a difference.** The frozen table [against_phase4a.csv](../results/phase4b/tables/against_phase4a.csv) flags 24 and 5 original runs. Phase IV-A had noted their largest deviation over the whole run, this study only from the push on. Outcome, rule, time and length are the same in every one of the 8,206 runs.

### Limits

- **Four and six tracks, three policies from one training,** all used before. The intervals describe these places.
- **The marks of the rules are a choice.** They were taken over from Phase IV-A before the runs. *Room* at 50 ms is too close to its mark to be sure of the sign.
- **The controls are not equal in every way.** Nudges last 0.1 s, changes last to the end. Nudges do not depend on the state. They show how many cars any small difference tips over, and are no proposal.
- **Hindsight depends on the list of options.** Four changes were looked at. Others, such as more than 100% of the residual or a change for a short time, were not.
- **50 ms steps.** Between 0 and 50 ms nothing can be said. A controller that runs faster would know of the push sooner, but this is another controller.
- **Pushes begin at a control instant.** In reality the first measurement would come 0 to 50 ms after the push, so these delays are the worst case for the controller by up to 50 ms. A push that begins shortly before an instant shows sooner, but also less.
- **The projection is one plain model** and was fitted on 395 pushes. A better one may find more, at most the hindsight value.
- **The search finds not everything,** and the lifted limits are not available on any car.
- **Historical final tracks:** description only. They show the same picture and prove nothing new.

### Recommendation

**Do not start Phase IV-C. Phase IV should conclude here.** An online detection would notice the pushes in time and could even tell which ones are dangerous. But it would have nothing good to choose from. By the time it knows, the residuals differ by about 0.03 rad, and the steering is turning at full speed for another 100 ms. From 50 ms on, between 77 and 90% of the failed pushes are lost with every one of them, even in hindsight.

- **Keep seed 2 with its residual on, all the time.** No change of the residual that is always made after a push beats it on both sets. The [recommended controller](phase2_summary.md#recommendation) stays the one of Phase I.
- **Grip and the speed of the steering decide more than the choice of the residual.** What could help lies there: more grip in reserve or more room when a push comes, which is a matter of speed plan and line, or a faster steering, which is a matter of the car. Neither needs a new network. Neither was tested here.
- **Another steering could still save cars, but that is another question than the one of Phase IV.** The search saves about half of the failed pushes from 50 ms on, with knowledge that no controller has. Phase II had built a [recovery controller](phase2_step2c1.md) without this knowledge. On the line L1 it saved 108 and 112 of 173 failed yaw pushes, much more than any change of the residual here, though on other pushes. But it lost 7 and 8 of 134 safe ones, where 6 were allowed, and missed its rule. It was never driven on L2. If work on pushes goes on at all, this is a better start than choosing between residuals. It would need a question, a rule and new tracks of its own.
- **The question of Phase IV has an answer.** The residual helps far more often than it hurts, its harm cannot be recognized in time by what was tried, and it could be undone only for few cars.

### Cases to open in the console

[results/phase4b/console/](../results/phase4b/console/) has 7 experiments. Each holds one push as it was and one change at all five delays. They were drawn at random from their class ([console_cases.py](../results/phase4b/console_cases.py)), not picked. They are driven with the solver of the console, and each run ended as the study had recorded it.

| File | Set | Push | Change | Safe with the change at |
| --- | --- | --- | --- | --- |
| window-closes | validation | Sakhir, friction 0.65, yaw, strong, C1 straight | seed 1 | 0 ms only. The figure above |
| window-open-at-50-ms | validation | BrandsHatch, friction 0.8, yaw, strong, C4 approach | seed 0 | 50 ms only, not even at 0 ms |
| late-change-saves | validation | Spa, friction 0.65, yaw, strong, C2 straight | seed 1 | 50 to 200 ms, but not at 0 ms |
| only-a-nudge-saves | validation | Monza, friction 0.6, yaw, strong, C6 straight | 0.03 rad to the left for 0.1 s | 50 ms only |
| too-late-for-the-residual | validation | BrandsHatch, friction 0.65, yaw, strong, C9 approach | seed 1 | never. The search saves it from 50 ms on |
| change-loses-a-safe-one | validation | Monza, friction 0.65, yaw, moderate, C3 approach | off | safe as it was. Lost if switched off at 0 or 50 ms |
| historical-final | historical final | Hockenheim reverse, friction 0.6, yaw, strong, C7 approach | seed 0 | 0 ms only |

That the second and the third are not saved at 0 ms is typical for cars on the edge: which change tips them over is hard to predict.

```bash
mkdir -p runs/console && cp results/phase4b/console/*.experiment.json runs/console/
```

```bash
uv run python -m pilot.console
```

They are in the panel *Runs and setup* under **Experiments**. A click drives every run in the file again and says whether it is the same. This needs [the policy](reproducing.md#get-the-policy).

### Run it again

Needs [the policy](reproducing.md#get-the-policy). The runs take about an hour with 9 workers on an Apple M4 and refuse to start if settings, cases, code or protocol differ from the freeze. Without `--out`, `run` and `limits` write over the recorded runs.

```bash
PYTHONPATH=. uv run python results/phase4b/run.py run --workers 9
```

```bash
PYTHONPATH=. uv run python results/phase4b/run.py limits --workers 9
```

From the recorded runs, without the policy and in a few seconds:

```bash
PYTHONPATH=. uv run python results/phase4b/analysis.py
```

```bash
PYTHONPATH=. uv run python results/phase4b/after.py
```

```bash
PYTHONPATH=. uv run python results/phase4b/figures.py
```

One push with all its branches, as text:

```bash
PYTHONPATH=. uv run python results/phase4b/run.py show val-pushes-14654
```

The tests, about a minute and a half:

```bash
uv run python tests/run.py -k phase4b
```
