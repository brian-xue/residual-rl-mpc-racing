# Phase IV-B: how fast does the chance for an intervention go away?

**Status: protocol fixed, nothing driven yet.**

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
