# Phase II: steering planned anew while the car skids, and whether to conclude

*Added on 25 December: the final evaluation has been done since, see [step 5](phase2_step5.md) and the [summary of Phase II](phase2_summary.md). The rest of this page is as it was written before.*

What [step 2C-1](phase2_step2c1.md) says and what follows from it. It continues the [second summary](phase2_decision_summary_2.md). Phase I stays the official baseline. Nothing was trained, and the final test tracks were not used.

## Recommendation

**Conclude Phase II. The evidence justifies neither more work on a model-based recovery controller nor training a learned one.** The protocol had fixed this conclusion beforehand for the result that came out: the criterion is missed, and there is no room for learning.

| Option | For it | Against it | By the rule |
| --- | --- | --- | --- |
| Further model-based recovery control | With a friction that is wrong by 0.05 it saves 108 and 112 of 173 failed pushes, and 94 were asked for. It is in time and needs no training | It loses 7 and 8 of 134 safe neighbours, and 6 were allowed. With SlipMPC it spoils 3 of 128 normal laps | Not justified |
| Learned recovery | It might treat safe cars more gently. Nobody has tested that | Only 4 points more of the failed pushes are left to save, and 20 were asked for. It needs training, a new reward and a sense of the friction | Not justified |
| **Concluding Phase II** | The residual with 12 m/s on L2 meets every frozen rule on ten tracks and laps about 10% faster than today's Phase I | Its weakness stays: of the pushes that turn the car, 55% end in a failure at 12 m/s and 32% at 10 m/s, against 21% today (ten tracks, both lines with room) | **Justified** |

## The three questions

**1. Is further model-based recovery control justified?**
By the rule, no, because of the cars that were safe before. The part that was in doubt has worked: looking again every 50 ms makes up for a wrong friction. With an error of 0.05 the controller still saves 91 and 96% of the cars that it saves with the right one, and nearly as many as the search that knew everything (115). But it does harm as well, and both had to hold.

For the residual, the speed decides:

| | Failed pushes saved, friction −0.05 and +0.05 | Safe neighbours lost | All yaw pushes that fail: now | Projected with the controller | Today's Phase I |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 m/s | 20 and 20 of 24 | 1 and 2 of 22 | 31% | 10 and 14% | 23% |
| 12 m/s | 11 and 14 of 24 | 2 and 4 of 20 | 54% | 44 and 41% | 23% |

*L1 on the development tracks. The projection was made after the results and has wide intervals (2 to 25% at 10 m/s and 28 to 54% at 12 m/s). It has not been driven.*

**2. Is a learned recovery policy justified?**
No, and this is the clearer of the two answers. It was proposed because the search saved 25 points more than the best fixed rule. A controller without any training has now closed that gap to 4 points. Even if every car counts that any steering command has ever saved, in step 2C-0 or here, it is 128 of 173, only 12 points more. One thing the rule does not cover: a policy might lose fewer safe cars. That alone is little to train for.

**3. Is concluding Phase II justified?**
Yes. The speed question is answered: 12 m/s is the fastest plan within the rules. 14 m/s adds only 1.6% and breaks one of them. The one weakness outside the rules has been studied from its cause to a countermeasure, and that did not pass. Going further would need a changed controller and new pushes, which is a study of its own.

## My own view

This goes beyond the rule and does not change it.

- **The miss is narrow.** It is one and two cars. Three of the 15 losses count only because the MPC had no solution at a single instant, and those cars drove on. Without these three the criterion would have been met. The sample cannot tell on which side of the limit the true share lies. So this does not show that the approach cannot work. It also gives no reason to count it as passed: the limit and the definition of a failed run were fixed, and the spoiled laps of SlipMPC are real.
- **At 12 m/s I would not go on with it.** Even without a single new failure, 31 to 40% of the yaw pushes would still fail by the same projection, more than today's 23%.
- **At 10 m/s it may be worth coming back to,** for a game in which cars hit each other. That would be a step of its own: first a change that loses fewer safe cars, then a new test on new pushes, because these have been looked at. It need not hold up the end of Phase II.

## What concluding means

The last step of the plan is still open: [freeze one system and evaluate it once](phase2_plan.md#step-5--freeze-and-evaluate-once) on the final test tracks, beside Phase I. Only that can make it the new default.

- **By the rules, the system to freeze is the residual with the 12 m/s plan on L2.** The new recovery controller is not part of it.
- **The alternative is 10 m/s on L1,** if hits matter more than the last 4% of lap time. The choice has to be made before, because these tracks can be used only once.
- **The yaw pushes belong in that report** as a known weakness, whatever is chosen.

Nothing of this has been started.

## What this does not show

- Simulation only. The recovery controller plans with the simulator's own car model, and only the friction in it is wrong. Measurements are exact.
- It was given its friction. Where a good estimate would come from before the push is open.
- It was driven on the four development tracks only, on 307 drawn yaw pushes and in normal laps. Side pushes, disturbed starts and the validation tracks are not covered.
- The neighbours are the safe pushes closest to failing. So 5 and 6% lost is more than the share to expect among all safe pushes.

## Checks

Run on 24 December 2026, after the last frozen case was driven:

- **Phase I drives exactly as before.** The full baseline check drives 352 laps with the packaged controllers and with the original runner: no difference in trajectory, outcome or lap time, and none to the 352 stored reference laps or to the 288 laps saved by the study.
- **The two kernels agree** (Rust and Python) in every step of their comparison.
- **All 123 tests pass,** 16 of them new. Some of these check that the new controller is causal: two pushes that are the same up to some instant give the same commands, to the last bit, until the difference can be measured.
- **Nothing frozen has changed:** the new controller, its settings, the rule and the runner, and the code, settings and lines of the earlier steps, by their hashes.
- **The verdict was counted a second time** from the raw file, without the analysis code.
- **All 642 checked table rows** of the Phase II reports from step 1.5 on match their data files.
- **Neither the final test tracks nor the validation tracks** appear in the new data.

```bash
uv run python -m pilot.baseline check --full && uv run python -m pilot.kernel_check
```

```bash
uv run python -m unittest discover -s tests && uv run python results/phase2/check_step2_reports.py
```
