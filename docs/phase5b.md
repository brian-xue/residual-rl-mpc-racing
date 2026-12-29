# Phase V-B: the QP of the MPC solved faster

**Answer: yes, by a lot. If the MPC first tries its problem without the limits, and asks OSQP only when a limit matters, a lap with the recommended controller is computed 2.75 times as fast as after [Phase V-A](phase5a.md) with the policy in NumPy, 2.47 times with SB3, and 3.02 times without the residual.** With NumPy the median control step takes 0.26 instead of 0.94 ms. In 55,414 replayed problems everything the attempt accepted was the exact solution up to rounding, and all correctness criteria are met. The twelve laps and the 352 laps of Phase I end the same. Of 6,814 recorded hard cases one ends differently, a failure both times.

**It does not make the slowest steps faster.** Where a limit matters, OSQP has to work as before, and the single slowest step of the twelve laps takes 26 to 28% longer than today. By the rule fixed before the measurements, that makes it an **optional backend and not the default**. Moving OSQP's start on by one stage gains 1.26 times alone and nothing on top of it.

|  |  | Step, median, µs | p95 | p99 | largest that comes back | A lap of about a minute | Laps against A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | A: FastSlipMPC | **890** | 915 | 1,547 | 21,062 | 0.90 s |  |
| MPC only | B: shifted start | **561** | 726 | 1,387 | 24,366 | 0.71 s | **1.28×** |
| MPC only | C: without limits first | **206** | 218 | 1,554 | 26,579 | 0.29 s | **3.02×** |
| MPC only | D: C with a shifted start | **206** | 219 | 1,563 | 26,567 | 0.28 s | **3.04×** |
| with the residual, NumPy | A: FastSlipMPC | **944** | 964 | 1,110 | 4,216 | 0.97 s |  |
| with the residual, NumPy | B: shifted start | **617** | 776 | 1,109 | 3,765 | 0.78 s | **1.26×** |
| with the residual, NumPy | C: without limits first | **262** | 271 | 1,028 | 5,369 | 0.35 s | **2.75×** |
| with the residual, NumPy | D: C with a shifted start | **261** | 272 | 968 | 5,544 | 0.34 s | **2.74×** |

*Twelve laps with friction 1.0, with friction 0.65 and with pushes, Rust plant, policy 2, one process on an Apple M4, five fresh processes each. "Largest that comes back": the largest of the medians that each step has over the processes, so without single interruptions by the computer. Laps: mean over the twelve laps of the ratio of the medians.*

**Recommendations**, by the [rule of the plan](../configs/phase5b.yaml):

| Candidate | | Why |
| --- | --- | --- |
| **C: without limits first** (`equality`) | **Suitable as an optional performance backend** | All correctness criteria met, laps 2.5 to 3.0 times as fast. Not the default, because the largest step gets more than 5% longer |
| **B: shifted start** (`shifted`) | **Suitable as an optional performance backend** by its numbers, but there is no reason to choose it over C | All criteria met, laps 1.25 to 1.28 times as fast. C is twice as fast as B, and B changes one safety verdict |
| **D: both** (`equality-shifted`) | **Not worth pursuing** | 1.00 times as fast as C. In steps with a limit it is slower, and it changes one safety verdict |

Nothing drives differently unless it is asked to: `fast` stays the default.

## What was built

Three solvers in two new files, [pilot/optin.py](../pilot/optin.py) and [pilot/riccati.py](../pilot/riccati.py). FastSlipMPC, SlipMPC and the default are as they were.

|  | `mpc_backend` | What it does |
| --- | --- | --- |
| A | `fast` | FastSlipMPC of [Phase V-A](phase5a.md), the default. OSQP begins where it stopped the last time |
| B | `shifted` | OSQP begins with its last solution moved on by one stage: states, inputs, slacks, and all five blocks of multipliers |
| C | `equality` | first the problem without its limits. If the result is proven to be the solution, that is the answer. Otherwise OSQP gets the whole problem and begins with the solution of the last step |
| D | `equality-shifted` | C, and OSQP begins with that solution moved on by one stage |

All four solve the same problem, with the same numbers. With both ideas switched off, the new class gives the bits of FastSlipMPC (tested). OSQP keeps all its settings, including polishing.

### When the solution without limits is the solution

Leave out all limits, set all slacks to zero, and keep only the dynamics. That problem has one solution. If it keeps every limit of the original problem, it is also the only solution of the original problem:

- Every other point that keeps the constraints satisfies the dynamics too, so without the slack terms its cost is not lower.
- The slack terms can only add to it, because both penalties are positive and slacks cannot be negative.

The size of the penalties plays no part, only their sign. And the test cannot be made cleverer: if no limit has a multiplier in the solution, this attempt finds it, and only the margin below makes it give some away. The proofs are in the [plan](phase5b_plan.md#when-the-solution-without-limits-is-the-solution).

A computer finds that solution only up to rounding. So an attempt is accepted only if all of this holds, and otherwise OSQP solves the whole problem:

| Check | Limit | Why this is enough |
| --- | --- | --- |
| Every number is finite | – | the comparisons are written so that a NaN rejects |
| The dynamics, evaluated again from the matrices | 1e-12 | the states belong to the inputs |
| Norm of the gradient of the cost in the inputs | 1e-9 | the cost curves by at least 1 in every direction, so the inputs are at most this far from the exact ones |
| Room to each of the limits, in all 20 stages | 1e-4 | more than 30 times as much as an input error of 1e-9 can move any limit |

**The margin had to be raised.** The plan began with 1e-6 and a rule: ten times the largest gain from an input to a limit, times 1e-9, or more. In the 6,814 recorded hard cases that gain is up to 2,976, for the slip angle of a sliding car. That needs 3e-5, and the next power of ten is 1e-4. It costs almost nothing: 11 of 7,851 rejected attempts in the replay were right and only too close to a limit.

### How the attempt is computed

| Way to compute the attempt | Whole attempt, checks included, µs | Largest error of the inputs | Largest gradient | Accurate enough |
| --- | --- | --- | --- | --- |
| dense KKT system (the reference) | 853 | – | – | – |
| banded KKT system, LAPACK | 124 | 2.4e-14 | 1.3e-07 | no |
| condensed, NumPy and LAPACK | 154 | 2.6e-09 | 7.8e-08 | no |
| Riccati recursion, NumPy | 308 | 1.5e-14 | 2.4e-11 | yes |
| Riccati recursion, compiled with Numba | 5.33 | 2.2e-14 | 4.0e-11 | yes |

*Median of three rounds over every 10th problem of four laps, driven with and without the residual. Errors: largest over 37,610 problems, against the dense system.*

The rule of the plan was: the fastest one that is accurate enough, and one without compiling if it needs at most 1.2 times as long. **The compiled recursion is more than 20 times as fast as the next one.** It goes backwards through the 20 stages, and forwards again, with plain loops over 7 states and 2 inputs. The two ways that solve one large system are not accurate enough in sliding cars: their gradient does not stay below 1e-9, so they would reject good solutions. Numba is no new dependency: the simulator needs it anyway. It compiles once, when the controller is made and never in a control step.

### Where OSQP begins

| Where OSQP begins | All steps | Steps with a limit: laps, MPC only | laps with the residual | hard cases |
| --- | --- | --- | --- | --- |
| where OSQP stopped (A) | 103 | 190 | 133 | 306 |
| shifted, last stage repeated (B) | 88.3 | 168 | 130 | 341 |
| shifted, last stage rolled out | 89.2 | 168 | 131 | 347 |
| last solution, not shifted (C) | – | 184 | 141 | 318 |
| last solution, shifted (D) | – | 177 | 158 | 356 |
| the same, last stage rolled out | – | 184 | 158 | 357 |
| the attempt that was rejected | – | 198 | 161 | 372 |

*Mean iterations. The last five are asked only after a rejected attempt.*

- **The new last stage:** copying the old one is as good as rolling the model out. The simpler one was taken.
- **After a rejected attempt** the plan let D choose between the shifted solution and the rejected attempt. The shifted one won. But neither beats C, which does not shift.
- **Shifting helps where OSQP has little to do.** In the laps it nearly halves the iterations over all steps. In the steps with a limit it saves little there, and in the hard cases it costs iterations.

**When something goes wrong.** After a failed solve nothing is carried over: the last command is repeated, as today, and OSQP gets no start. A new lap makes a new solver. Every fallback gives OSQP all numbers of the problem again, so a pause of many accepted steps leaves nothing old behind but its step size ρ. That decides how long a solve takes, not where it ends. All of this is tested.

## Is it the same driving?

Asked at three levels, each compared with A. None of this was timed.

### The same problems, offline

55,414 QPs were recorded while A drove the twelve laps with and without the residual, and one in 20 of the hard cases. Each solver got its own copy of each QP, and the copies were compared afterwards: 0 of 221,656 had changed. The exact solution comes from dense linear algebra.

| The accepted solutions of the replay against the exact ones |  |
| --- | --- |
| Accepted | 47,563 |
| of them false: a limit matters in the exact solution | 0 |
| Largest error of a command | 2.2e-14 |
| of the whole solution | 4.0e-14 |
| Largest KKT residual, multipliers included | 6.6e-13 |

**No accepted attempt was wrong,** and the accepted commands are exact to the last digits. The steps that go to OSQP are a different matter:

| The same QPs | A: FastSlipMPC | B: shifted start | C: without limits first | D: C with a shifted start |
| --- | --- | --- | --- | --- |
| QPs | 55,414 | 55,414 | 55,414 | 55,414 |
| solved without limits | – | – | 47,563 | 47,563 |
| not solved | 0 | 0 | 0 | 0 |
| Iterations of OSQP per QP | 87.6 | 68.9 | 42.9 | 47.8 |
| Solutions whose polishing failed | 118 | 126 | 124 | 128 |
| OSQP stopped at its limit of 4,000 iterations | 9 | 12 | 11 | 17 |
| Steering command more than 1e-6 rad from the exact one | 124 | 133 | 129 | 135 |
| Largest error of the steering command, rad | 8.4e-04 | 3.3e-04 | 3.6e-04 | 4.7e-04 |
| of the acceleration command, m/s² | 6.4e-02 | 4.2e-02 | 5.4e-02 | 3.7e-02 |
| Largest violation of a constraint | 1.7e-04 | 2.3e-04 | 2.5e-04 | 3.0e-04 |
| Largest residual of stationarity | 2.1e-03 | 2.1e-03 | 2.3e-03 | 2.1e-03 |
| of complementarity | 1.9e-02 | 1.8e-02 | 1.8e-02 | 2.5e-02 |
| Largest steering difference from A, rad | 0 | 1.0e-03 | 5.7e-04 | 1.0e-03 |

- **OSQP itself is not always exact, not even today.** In 124 of the 55,414 problems A's own command is more than 1e-6 rad off, by up to 8e-4 rad. In 123 of them polishing had failed or OSQP had stopped at its limit of 4,000 iterations, and 115 are in the hard cases. The existing code takes such a solution, and so do the new solvers.
- **Which steps those are depends on where OSQP begins.** B, C and D begin elsewhere, so they are partly inexact in other steps than A: C shares 89 of A's 124 and has 40 of its own. All are inexact about as often as A, and by no more. This is the only way in which the four differ, and everything below follows from it.

### Whole laps, and the hard cases

| Runs | Residual |  | Compared | Outcome or failure | Verdict | Solver failures | Steps | End time | Lap time | Steering by > 1e-4 rad | Steering difference, p99, rad | largest | Largest distance, m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| twelve laps | none | B | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 1.7e-04 | 1.7e-04 | 6.0e-05 |
| twelve laps | none | C | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 6.7e-03 | 7.5e-03 | 2.3e-03 |
| twelve laps | none | D | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 6.7e-03 | 7.5e-03 | 2.3e-03 |
| twelve laps | SB3 | B | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 2.6e-04 | 2.9e-04 | 1.3e-04 |
| twelve laps | SB3 | C | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2.3e-04 | 2.9e-04 | 4.3e-05 |
| twelve laps | SB3 | D | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 2.7e-04 | 2.9e-04 | 1.4e-04 |
| twelve laps | NumPy | B | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 2.6e-04 | 2.9e-04 | 1.3e-04 |
| twelve laps | NumPy | C | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2.3e-04 | 2.9e-04 | 4.3e-05 |
| twelve laps | NumPy | D | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 2.7e-04 | 2.9e-04 | 1.4e-04 |
| 352 laps of Phase I | none | B | 88 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 4.0e-04 | 8.2e-04 | 1.3e-03 |
| 352 laps of Phase I | none | C | 88 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 3.9e-04 | 9.3e-04 | 4.8e-04 |
| 352 laps of Phase I | none | D | 88 | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 3.9e-04 | 8.3e-04 | 1.3e-03 |
| 352 laps of Phase I | SB3 | B | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 2.6e-04 | 1.4e-02 | 4.9e-03 |
| 352 laps of Phase I | SB3 | C | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 1.2e-03 | 1.4e-02 | 4.9e-03 |
| 352 laps of Phase I | SB3 | D | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 1.3e-03 | 1.4e-02 | 4.9e-03 |
| 352 laps of Phase I | NumPy | B | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 2.6e-04 | 1.4e-02 | 4.9e-03 |
| 352 laps of Phase I | NumPy | C | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 1.2e-03 | 1.4e-02 | 4.9e-03 |
| 352 laps of Phase I | NumPy | D | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 1.3e-03 | 1.4e-02 | 4.9e-03 |
| recorded hard cases | none | B | 318 | 0 | 0 | 0 | 1 | 4 | 0 | 76 | 7.6e-03 | 1.2e-02 | 3.6e-02 |
| recorded hard cases | none | C | 318 | 0 | 0 | 0 | 1 | 1 | 0 | 36 | 2.0e-03 | 1.6e-02 | 1.8e-02 |
| recorded hard cases | none | D | 318 | 0 | 0 | 0 | 0 | 3 | 0 | 71 | 2.0e-03 | 1.1e-02 | 2.9e-03 |
| recorded hard cases | SB3 | B | 6,496 | 3 | 1 | 0 | 24 | 47 | 1 | 1072 | 7.2e-03 | 7.3e-01 | 3.4e-01 |
| recorded hard cases | SB3 | C | 6,496 | 1 | 0 | 0 | 20 | 34 | 1 | 721 | 6.4e-03 | 2.3e-01 | 2.1e-01 |
| recorded hard cases | SB3 | D | 6,496 | 2 | 1 | 0 | 24 | 48 | 0 | 1128 | 8.9e-03 | 6.0e-01 | 4.9e-01 |
| recorded hard cases | NumPy | B | 6,496 | 3 | 1 | 0 | 23 | 46 | 0 | 1071 | 7.2e-03 | 7.3e-01 | 3.4e-01 |
| recorded hard cases | NumPy | C | 6,496 | 0 | 0 | 0 | 18 | 33 | 1 | 722 | 6.4e-03 | 2.3e-01 | 2.1e-01 |
| recorded hard cases | NumPy | D | 6,496 | 2 | 1 | 0 | 25 | 50 | 0 | 1125 | 8.7e-03 | 6.0e-01 | 4.9e-01 |

*Each run against A with the same policy backend. "Recorded hard cases": the 6,814 of Phase II that failed or came close. The 318 without the residual are the same for both policy backends and were driven once.*

- **All twelve laps and all 352 laps of Phase I end the same:** same outcome, verdict, number of solver failures and control steps, and the same lap time.
- **A itself is the driving of Phase V-A.** In all 6,814 runs with SB3 and in all 6,496 with NumPy it gives the saved results again, and in the 352 laps it gives the bits of the original experiment.
- **No solver fails more often than A,** which never fails here.

### Every changed outcome

**Four of the 6,814 cases end in another way with at least one of the new solvers,** and one of them changes its safety verdict. An end in bold is not the one that the exact solutions give:

| Hard case | Friction | Residual | Every QP solved exactly | A | B | C | D |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L2-pushes-3789 | 0.65 | SB3 | spin, 3.38 s | spin, 3.38 s | **safe** | spin, 3.38 s | **safe** |
| L2-pushes-3789 | 0.65 | NumPy | spin, 3.38 s | spin, 3.38 s | **safe** | spin, 3.38 s | **safe** |
| L2-pushes-7876 | 0.6 | SB3 | spin, 3.38 s | spin, 3.38 s | spin, 3.38 s | **wall collision, 3.97 s** | spin, 3.38 s |
| L2-pushes-8858 | 0.65 | SB3 | spin, 4.88 s | spin, 4.88 s | **off track** | spin, 4.94 s | **off track** |
| L2-pushes-8858 | 0.65 | NumPy | spin, 4.88 s | spin, 4.88 s | **off track** | spin, 4.94 s | **off track** |
| L2-pushes-9239 | 0.6 | SB3 | wall collision, 2.94 s | wall collision, 2.94 s | **spin, 2.95 s** | wall collision, 2.94 s | wall collision, 2.94 s |
| L2-pushes-9239 | 0.6 | NumPy | wall collision, 2.94 s | wall collision, 2.94 s | **spin, 2.95 s** | wall collision, 2.94 s | wall collision, 2.94 s |

*Friction: against the friction that the MPC assumes.*

- **The changed verdict, `L2-pushes-3789`.** A push turns the car at friction 0.65. At 2.25 s it slides at 17°, and OSQP gets the QP from all four solvers. A and C solve it exactly, both after 375 iterations. For B and D polishing fails after 1,525 and 1,650 iterations, and their steering command is 2.5e-4 rad off. A quarter of a second later the slip angles are 0.001 rad apart. A spins at 3.38 s, B and D catch the car. **That the car is saved is luck, not merit:** with exact solutions it spins.
- **`L2-pushes-8858`** is the same story: three steps between 3.10 and 3.25 s in which B and D stop at 4,000 iterations, at a slip angle of 25 to 28°. A spins, B and D leave the track. C has one such step and spins like A, 0.06 s later.
- **`L2-pushes-7876`:** polishing fails twice for C, at slip angles of 21 and 42°. A spins, C hits the wall 0.6 s later. With NumPy instead of SB3 the same run does not change.
- **`L2-pushes-9239`:** here A is off as well, by 2.9e-4 rad, and B by 5.8e-4 rad, both at the iteration limit. C and D are exact and end like A. The car reaches the limit for a spin at the same moment as the wall, 0.01 s apart.

All four are pushes at friction 0.60 or 0.65, and all four begin in a car that slides at 16° or more, with 8 to 20 slip limits active in the horizon. Wherever OSQP stopped at the iteration limit in them, it reported a successful polish all the same, so that report is no proof of an exact solution. The two policy backends agree in all but `L2-pushes-7876`.

### What sets a run apart

82 of the 6,814 cases change in any way: outcome, verdict, number of steps, time at the end or lap time. Each was driven again, had to come out exactly as before, and was driven a fifth time with every QP solved exactly:

| 157 runs in 82 cases | A | B | C | D |
| --- | --- | --- | --- | --- |
| Ends otherwise than with exact solutions | 0 | 6 | 1 | 4 |
| Another verdict | 0 | 2 | 0 | 2 |
| Another time at the end | 48 | 95 | 65 | 78 |
| Steps with an inexact steering command | 196 | 299 | 241 | 297 |
| A solver sets the run apart from A | – | 129 | 114 | 136 |
| ... because A is inexact | – | 15 | 18 | 30 |
| ... because the other one is | – | 64 | 39 | 71 |
| ... because both are | – | 50 | 57 | 35 |
| ... in a step that was solved without limits | – | 0 | 0 | 0 |

*An inexact command: more than 1e-6 rad from the exact one. "Sets apart": the first step in which the two commands are further apart than the exact solutions of their two problems, by more than ten times.*

- **It is always OSQP.** In every run that a solver sets apart, polishing had failed or the iterations had run out, in A, in the other one, or in both.
- **It mostly happens while the car slides.** The slip angle at that moment is 14° in the median.
- **It is never the attempt without limits.** All 250 splits of C and D are in steps that OSQP solved. The runs that no solver sets apart end like A, except one of C and one of D that end 0.01 s earlier or later.
- **A ends all of these runs as the exact solutions do, C all but one.** B and D miss more, and have more inexact steps. That fits the offline choice above: in sliding cars a shifted start is a worse start.

**For comparison: noise of the size of a rounding error in the policy changes as much.** In Phase V-A, noise of 6e-8 in the actions changed the end of 1 of the 6,496 cases with the residual, and so did NumPy in place of SB3. C changes 1 with SB3 and none with NumPy.

### Far apart, but the same end

*Added for the review.* The section above leaves out runs that end alike, however far apart the cars were on the way. In 36 of them, from 12 cases, the car was more than 3 cm from that of A at the same control step. They were driven again, had to come out as saved, and then parts of the solver were exchanged for the exact solution. The five largest, over 10 cm:

| Hard case |  | Farthest apart, m | Steering, rad | Inexact steps: A | the other | Largest error in one step, rad | at | Slip there | Iterations there: A | the other | This one step alone, m | All accepted attempts, m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2-pushes-11469 | D | **0.492** | 0.595 | 2 | 2 | 2.6e-04 | 2.80 s | 20° | 2,150 | 4,000 | 0.092 | 2.8e-06 |
| L2-pushes-9924 | D | **0.366** | 0.105 | 0 | 6 | 5.5e-04 | 2.20 s | 21° | 1,400 | 4,000 | 0.022 | 1.4e-07 |
| L2-pushes-7236 | C | **0.214** | 0.227 | 0 | 3 | 4.7e-04 | 2.20 s | 22° | 1,275 | 4,000 | 0.214 | 2.1e-08 |
| L2-pushes-7236 | D | **0.209** | 0.217 | 0 | 3 | 4.6e-04 | 2.20 s | 22° | 1,275 | 4,000 | 0.207 | 5.3e-08 |
| L0-pushes-702 | B | **0.126** | 0.090 | 0 | 2 | 1.4e-04 | 2.15 s | 12° | 150 | 150 | 0.127 | – |

*Of the two policy backends the one with the larger distance. "This one step alone": every QP solved exactly, only in that step once A's solution and once the other one. "All accepted attempts": the attempts as they were, everything that OSQP solved replaced by the exact solution, against exact solutions everywhere.*

**`L2-pushes-7236`, C against A.** A push at friction 0.65; both cars spin at 3.85 s.

- **Where they part:** at 2.20 s. Until then the cars are less than 1e-11 m apart. The car slides at 22°, the attempt is rejected, and OSQP gets the same QP from both. A's solution is exact after 1,275 iterations. C's stops at the limit of 4,000, reported as polished, with the steering 4.7e-4 rad and the acceleration 0.034 m/s² off.
- **What that one answer does:** with exact solutions in every other step it makes 0.2141 of the 0.2142 m. The distance is below 1 mm for half a second, 1 cm after 0.85 s and 21 cm after 1.6 s, just before the spin. Two more inexact answers, at 3.70 and 3.80 s, come too late to matter.
- **The 0.227 rad** are at 3.55 s, when the slide swings back. C steers back from full lock about one control step later than A.
- **The accepted attempts** have no part in it: 42 of C's 77 steps, and together they move the car by less than 1e-7 m.

So the cause is the fallback, one inexact answer of OSQP, and the sliding car and its controller make it large. The same holds for all 36 runs:

- **All begin with an inexact answer of OSQP,** not polished or stopped at the limit, in A or in the other one. None begins in an accepted step. Before that the cars are at most 4e-9 m apart.
- **The accepted attempts alone** move the car by at most 5e-6 m, over a whole run.
- **One single answer** makes the whole distance, within 5%, in 18 of the 36. In the others there are several, as in `L2-pushes-9924` with six.
- **A is not always the better one:** in 10 of the 36, A was further from the run with exact solutions than the other one.
- **It is not only low friction.** `L2-pushes-1999` (9 cm) has full friction, `L2-pushes-3230` (7 cm) 0.8.

None of this changes a criterion: those ask for the end of a run, and these ends are the same. But "the same end" does not mean "the same path" where OSQP is asked in a sliding car.

## What it gains

|  |  | Laps | single laps | single rounds | Step, median | p95 | p99 | p99 that comes back | largest that comes back |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | B against A | **1.28×** | 1.16 to 1.38 | 1.27 to 1.29 | 1.59× | 1.26× | 1.12× | 1.12× | 0.86× |
| MPC only | C against A | **3.02×** | 2.03 to 3.51 | 3.02 to 3.03 | 4.32× | 4.20× | 1.00× | 0.99× | 0.79× |
| MPC only | D against A | **3.04×** | 2.03 to 3.54 | 3.03 to 3.05 | 4.33× | 4.19× | 0.99× | 0.99× | 0.79× |
| MPC only | D against C | **1.00×** | 0.98 to 1.04 | 1.00 to 1.01 | 1.00× | 1.00× | 0.99× | 1.00× | 1.00× |
| with the residual, NumPy | B against A | **1.26×** | 1.18 to 1.34 | 1.26 to 1.27 | 1.53× | 1.24× | 1.00× | 1.00× | 1.12× |
| with the residual, NumPy | C against A | **2.75×** | 2.28 to 2.99 | 2.74 to 2.77 | 3.61× | 3.56× | 1.08× | 1.08× | 0.79× |
| with the residual, NumPy | D against A | **2.74×** | 2.21 to 2.98 | 2.73 to 2.75 | 3.61× | 3.54× | 1.15× | 1.15× | 0.76× |
| with the residual, NumPy | D against C | **1.00×** | 0.97 to 1.01 | 0.99 to 1.00 | 1.00× | 1.00× | 1.06× | 1.06× | 0.97× |
| with the residual, SB3 | B against A | **1.25×** | 1.17 to 1.32 | 1.24 to 1.25 | 1.49× | 1.23× | 1.01× | 1.00× | 1.13× |
| with the residual, SB3 | C against A | **2.47×** | 2.12 to 2.66 | 2.46 to 2.48 | 3.13× | 3.08× | 1.07× | 1.07× | 0.78× |
| with the residual, SB3 | D against A | **2.47×** | 2.06 to 2.66 | 2.45 to 2.48 | 3.13× | 3.07× | 1.14× | 1.14× | 0.76× |
| with the residual, SB3 | D against C | **1.00×** | 0.97 to 1.01 | 0.99 to 1.00 | 1.00× | 1.00× | 1.06× | 1.07× | 0.97× |

*"Comes back": every step counts with its median over the processes.*

- **A step without limits takes 206 µs instead of 890, or 261 instead of 944 with the residual.** The attempt itself takes 5.8 µs with all its checks.
- **The laps are all faster:** C gains at least 2.0 times in each single lap, B at least 1.16.
- **With SB3 the gain is smaller,** 2.47 times, because the network then takes a larger part of a step.
- **The slow steps stay.** With C the 99th percentile is 7% shorter with the residual and the same without it. The largest step gets longer.

<details>
<summary>All control steps, intervals and laps</summary>

| Rust plant, µs |  | Step, median | mean | p95 | p99 | largest | p99 that comes back | largest that comes back | Interval, median | Lap, median | Real time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | A | **890** | 773 | 915 | 1,547 | 21,110 | 1,544 | 21,062 | 907 | 0.90 s | 63× |
| MPC only | B | **561** | 600 | 726 | 1,387 | 25,247 | 1,384 | 24,366 | 579 | 0.71 s | 85× |
| MPC only | C | **206** | 251 | 218 | 1,554 | 26,696 | 1,554 | 26,579 | 222 | 0.29 s | 210× |
| MPC only | D | **206** | 250 | 219 | 1,563 | 26,686 | 1,560 | 26,567 | 222 | 0.28 s | 212× |
| with the residual, NumPy | A | **944** | 811 | 964 | 1,110 | 4,240 | 1,104 | 4,216 | 963 | 0.97 s | 60× |
| with the residual, NumPy | B | **617** | 637 | 776 | 1,109 | 3,777 | 1,110 | 3,765 | 637 | 0.78 s | 77× |
| with the residual, NumPy | C | **262** | 282 | 271 | 1,028 | 5,384 | 1,021 | 5,369 | 281 | 0.35 s | 174× |
| with the residual, NumPy | D | **261** | 284 | 272 | 968 | 5,571 | 963 | 5,544 | 281 | 0.34 s | 173× |
| with the residual, SB3 | A | **1,002** | 870 | 1,024 | 1,170 | 4,294 | 1,163 | 4,275 | 1,019 | 1.04 s | 56× |
| with the residual, SB3 | B | **674** | 693 | 832 | 1,163 | 3,827 | 1,165 | 3,799 | 692 | 0.84 s | 71× |
| with the residual, SB3 | C | **320** | 341 | 332 | 1,094 | 5,490 | 1,091 | 5,467 | 338 | 0.41 s | 145× |
| with the residual, SB3 | D | **320** | 342 | 333 | 1,029 | 5,638 | 1,022 | 5,618 | 338 | 0.41 s | 144× |

</details>

### Friction and pushes

|  | Laps | Accepted by C | Laps: B against A | C | D | Step, p99, µs: A | B | C | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | friction 1.0 | 99.7% | 1.32× | 3.36× | 3.37× | 926 | 716 | 222 | 223 |
| MPC only | friction 0.65 | 98.9% | 1.30× | 3.20× | 3.21× | 959 | 899 | 900 | 764 |
| MPC only | pushes, friction 0.8 and 1.0 | 91.0% | 1.23× | 2.51× | 2.54× | 2,524 | 2,206 | 2,241 | 2,364 |
| with the residual, NumPy | friction 1.0 | 99.9% | 1.28× | 2.88× | 2.87× | 974 | 779 | 278 | 279 |
| with the residual, NumPy | friction 0.65 | 99.9% | 1.28× | 2.87× | 2.87× | 976 | 688 | 278 | 289 |
| with the residual, NumPy | pushes, friction 0.8 and 1.0 | 94.5% | 1.23× | 2.51× | 2.48× | 1,608 | 1,454 | 1,616 | 1,941 |

*With the residual: policy 2, the released one.*

With pushes more steps need a limit, and C gains 2.5 instead of 2.9 to 3.4 times. How often a limit matters also depends on who drives: C accepts 98.1% of the steps with policy 2, 96.9% with policy 0 and 90.8% with policy 1. Only policy 2 was timed.

### Steps that OSQP has to solve

| Control step, µs | Attempt |  | Steps | median | mean | p95 | p99 | largest | Iterations | Mean against the same steps of A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| twelve laps, MPC only | rejected | A | 463 | 1,213 | 1,554 | 3,178 | 6,379 | 21,062 | 176 | – |
| twelve laps, MPC only | rejected | B | 463 | 1,069 | 1,421 | 2,701 | 4,059 | 24,366 | 156 | -9% |
| twelve laps, MPC only | accepted | C | 12,899 | 206 | 206 | 210 | 214 | 246 | – | -72% |
| twelve laps, MPC only | rejected | C | 463 | 1,224 | 1,495 | 2,853 | 3,927 | 26,579 | 165 | -4% |
| twelve laps, MPC only | accepted | D | 12,899 | 205 | 206 | 210 | 214 | 250 | – | -72% |
| twelve laps, MPC only | rejected | D | 463 | 1,078 | 1,476 | 2,705 | 3,428 | 26,567 | 162 | -5% |
| twelve laps, with the residual, NumPy | rejected | A | 255 | 1,107 | 1,270 | 1,983 | 2,905 | 4,216 | 125 | – |
| twelve laps, with the residual, NumPy | rejected | B | 255 | 1,111 | 1,228 | 2,421 | 3,007 | 3,765 | 117 | -3% |
| twelve laps, with the residual, NumPy | accepted | C | 13,067 | 261 | 262 | 265 | 269 | 305 | – | -67% |
| twelve laps, with the residual, NumPy | rejected | C | 255 | 1,113 | 1,294 | 2,580 | 2,917 | 5,369 | 126 | +2% |
| twelve laps, with the residual, NumPy | accepted | D | 13,067 | 261 | 262 | 266 | 270 | 307 | – | -67% |
| twelve laps, with the residual, NumPy | rejected | D | 255 | 967 | 1,353 | 2,920 | 3,585 | 5,544 | 135 | +7% |
| recorded hard cases | rejected | A | 7,094 | 1,923 | 2,458 | 6,015 | 12,409 | 26,715 | 306 | – |
| recorded hard cases | rejected | B | 7,094 | 2,113 | 2,720 | 6,328 | 12,078 | 26,687 | 345 | +11% |
| recorded hard cases | accepted | C | 21,269 | 262 | 257 | 268 | 278 | 306 | – | -68% |
| recorded hard cases | rejected | C | 7,094 | 1,942 | 2,546 | 6,027 | 13,310 | 26,693 | 317 | +4% |
| recorded hard cases | accepted | D | 21,270 | 263 | 258 | 269 | 279 | 305 | – | -68% |
| recorded hard cases | rejected | D | 7,094 | 2,134 | 2,823 | 6,531 | 13,608 | 26,866 | 358 | +15% |

*"Rejected": the steps that C and D both gave to OSQP, for A and B the same steps. Medians over the processes.*

- **A rejected attempt costs 6 µs,** less than half a percent of such a step. That is not what makes the largest step longer.
- **It is the number of iterations.** Between two rejected steps C solves without OSQP, so OSQP continues from another point and with another step size than in A. In most steps that hardly matters: they take between 4% less and 4% more time on average. In single steps it does. The slowest one, without the residual, needs 3,150 iterations with A, 3,650 with B, and with C and D it stops at the limit of 4,000. With the residual, the slowest step of C needs 750 where A needs 200.
- **A better start was not found.** D was meant to make these steps faster. In the hard cases they take 11% longer than with C.

### Hard cases

| One in 20 recorded hard cases, NumPy | Runs | Computing time, all runs | mean of the runs | Runs slower than A | Step, median, µs | p95 | p99 that comes back | largest that comes back | Steps over 10 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: FastSlipMPC | 341 |  |  | 0 | 951 | 3,220 | 6,510 | 26,715 | 100 |
| B: shifted start | 341 | **1.17×** | 1.17× | 54 | 621 | 3,736 | 6,832 | 26,687 | 101 |
| C: without limits first | 341 | **1.85×** | 1.93× | 21 | 264 | 3,407 | 6,564 | 26,693 | 131 |
| D: C with a shifted start | 341 | **1.75×** | 1.86× | 28 | 265 | 3,930 | 7,237 | 26,866 | 143 |

*341 of the recorded hard cases, three processes per solver, each run counted with its median.*

A quarter of the steps need a limit here, and C still gains 1.85 times over all runs. **Its longest steps are those of A:** all four solvers reach the limit of 4,000 iterations in a few steps, which takes about 27 ms. Steps over 10 ms: 100 with A, 131 with C, of 28,365. That is within the 50 ms of a control step back to back. **In real time it might not be:** there, steps take four to nine times as long (below). No step at the iteration limit was timed in real time, with any solver, so this is an open point of today's controller as well.

### In real time

| One lap with pushes, NumPy, µs | back to back: median | back to back: p95 | back to back: p99 | in real time: median | in real time: p95 | in real time: p99 |
| --- | --- | --- | --- | --- | --- | --- |
| A: FastSlipMPC | 770 | 969 | 1,287 | 4,418 | 5,450 | 6,323 |
| B: shifted start | 618 | 940 | 1,327 | 4,062 | 4,952 | 6,450 |
| C: without limits first | 261 | 282 | 1,662 | 2,368 | 2,813 | 7,084 |
| D: C with a shifted start | 261 | 281 | 1,478 | 2,381 | 2,883 | 7,022 |

*One lap of 60 s in real time, asleep between the steps, four processes. Different from Phase V-A, the medians of the processes are within 4% of each other this time.*

The median step is 1.87 times as fast. The slowest 1% are not: with C they take 7.1 ms, with A 6.3. The largest step of all took 12 ms, with A.

### The start

| Fresh process, median | A | D | Nothing compiled yet: A | D |
| --- | --- | --- | --- | --- |
| Loading, until the first control step | 1.74 s | 1.74 s | 6.88 s | 7.76 s |
| First control step | 2.4 ms | 1.9 ms | 2.4 ms | 1.9 ms |
| Second control step | 0.69 ms | 0.32 ms | 0.70 ms | 0.33 ms |
| Memory after a lap | 388 MB | 389 MB | 523 MB | 564 MB |

An installed program starts as fast as before, and its first two control steps are shorter. The very first start after an installation takes 0.9 s longer, because Numba compiles the recursion once (measured with D, which compiles the same as C).

## What takes the time now

![Mean computing time per control interval](assets/phase5b/interval.png)

| Mean, µs | A |  | B |  | C |  | D |  | C, steps with a rejected attempt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Control interval** | 836 | 100.0% | 660 | 100.0% | 305 | 100.0% | 308 | 100.0% | 1,322 |
| **Control step** | 815 | 97.5% | 639 | 96.8% | 285 | 93.2% | 287 | 93.3% | 1,302 |
| Attempt without limits | 0 | 0.0% | 0.160 | 0.0% | 5.89 | 1.9% | 5.91 | 1.9% | 5.77 |
| Linearise and discretise 20 stages | 142 | 17.0% | 141 | 21.3% | 139 | 45.5% | 140 | 45.4% | 141 |
| Build the QP | 36.4 | 4.4% | 42.1 | 6.4% | 4.65 | 1.5% | 4.67 | 1.5% | 44.0 |
| OSQP: solve | 448 | 53.6% | 263 | 39.9% | 17.5 | 5.7% | 18.6 | 6.0% | 915 |
| OSQP: update | 65.3 | 7.8% | 68.2 | 10.3% | 1.33 | 0.4% | 1.35 | 0.4% | 69.6 |
| Delay compensation | 44.7 | 5.3% | 45.1 | 6.8% | 43.2 | 14.2% | 43.4 | 14.1% | 45.1 |
| Rest of the MPC | 20.6 | 2.5% | 21.4 | 3.2% | 16.9 | 5.5% | 16.9 | 5.5% | 22.3 |
| Residual: observation | 43.0 | 5.1% | 43.1 | 6.5% | 41.5 | 13.6% | 41.7 | 13.6% | 43.8 |
| Residual: network | 6.71 | 0.8% | 6.79 | 1.0% | 6.66 | 2.2% | 6.69 | 2.2% | 6.77 |
| Residual: clip, scale, add | 5.80 | 0.7% | 5.89 | 0.9% | 5.78 | 1.9% | 5.77 | 1.9% | 5.98 |
| Rest of the control step | 2.19 | 0.3% | 2.28 | 0.3% | 2.27 | 0.7% | 2.28 | 0.7% | 2.33 |
| Plant, in Rust | 9.38 | 1.1% | 9.36 | 1.4% | 9.38 | 3.1% | 9.35 | 3.0% | 8.79 |
| Simulation loop, log | 11.6 | 1.4% | 11.7 | 1.8% | 11.2 | 3.7% | 11.3 | 3.7% | 12.0 |

*Twelve laps with marks, policy in NumPy, three processes. Last column: only the steps that OSQP solved after a rejected attempt.*

- **The solver is no longer the bottleneck.** OSQP and the attempt take 8% of the time instead of 61%: 25 instead of 513 µs per control interval.
- **Linearising and discretising is now the largest part,** 46%. Its time has not changed: 139 µs. Then come the delay compensation and the observation of the residual, 14% each.
- **If it took no time at all, laps would be at most 1.84 times as fast.** That is arithmetic, not a measurement, and no proposal.
- **Building the QP takes 5 instead of 36 µs,** because an accepted step does not need OSQP's matrices.

### What makes slow steps slow

|  |  | Typical step, µs | Slowest 1%, µs | OSQP's share of the difference | Iterations, typical | Iterations, slowest 1% |
| --- | --- | --- | --- | --- | --- | --- |
| MPC only | A | 848 | 2,767 | 100% | 68 | 361 |
| MPC only | B | 563 | 2,502 | 100% | 25 | 320 |
| MPC only | C | 208 | 2,605 | 98% | 0 | 332 |
| MPC only | D | 208 | 2,613 | 98% | 0 | 335 |
| with the residual, NumPy | A | 919 | 1,575 | 100% | 70 | 170 |
| with the residual, NumPy | B | 619 | 1,529 | 100% | 25 | 162 |
| with the residual, NumPy | C | 264 | 1,641 | 96% | 0 | 178 |
| with the residual, NumPy | D | 265 | 1,769 | 96% | 0 | 197 |

*The slowest 1% against the steps in the middle, laps with marks.*

![How many control steps take longer than a given time](assets/phase5b/tail.png)

**Slow steps are still OSQP's.** For a shorter tail, OSQP has to need fewer iterations when limits matter, or something else has to solve those steps. Neither was tried here.

### Setup, update and solve

| µs | MPC only: A | B | C | D | with the residual: A | B | C | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Setup, in the first step of a lap | 564 | 574 | 569 | 561 | 568 | 570 | 561 | 569 |
| Attempt without limits, checks included | – | – | 5.79 | 5.79 | – | – | 5.83 | 5.88 |
| Update of OSQP, per call | 64.8 | 65.1 | 65.6 | 65.6 | 65.0 | 65.0 | 66.0 | 65.9 |
| Start of OSQP, per call | – | 2.88 | 2.08 | 3.00 | – | 2.92 | 2.12 | 3.04 |
| Solve, median of the calls | 584 | 244 | 900 | 754 | 585 | 244 | 735 | 585 |
| mean | 463 | 284 | 1,175 | 1,150 | 448 | 263 | 915 | 970 |
| largest that comes back | 20,785 | 24,115 | 26,355 | 26,140 | 3,858 | 3,371 | 4,998 | 5,173 |
| **All of the solver, mean of all steps** | 528 | 353 | 48.9 | 48.1 | 513 | 332 | 24.7 | 25.8 |
| Calls of OSQP in the twelve laps | 13,362 | 13,362 | 463 | 463 | 13,322 | 13,322 | 255 | 255 |
| Iterations per call | 56.9 | 30.8 | 165 | 162 | 54.6 | 27.8 | 126 | 135 |
| per control step | 56.9 | 30.8 | 5.73 | 5.63 | 54.6 | 27.8 | 2.41 | 2.58 |
| largest | 3,150 | 3,650 | 4,000 | 4,000 | 575 | 500 | 750 | 775 |

*Setup happens once per lap, in the first step, also with C and D: otherwise the first step that needs a limit would pay for it.*

### Solver time in the first step

**The solver time that the log reports, `solve_ms`, was too small in one step per lap. That is corrected.** Where C or D accepted the attempt of the first step, OSQP was still set up in that step, but after the solver's clock had stopped. `FastSlipMPC` counts the setup. Now C and D do too, and the assembly of the matrix is left out, as there. A rejected first step and all later steps were right before.

| First step of a lap, solver time | A | C and D as measured | C and D now |
| --- | --- | --- | --- |
| Median, µs | 1,185 | 9 | about 500 |

*A and "as measured": the timed laps. "Now": a short check of 18 starts, not a new measurement; A took 1,080 µs in it.*

- **The saved measurements stay as they are.** In `steps.csv.xz` and `hard_steps.csv.xz` the column `solve` lacks the setup in step 0 of C and D where `code` is 0: all timed laps, and 909 of the 1,023 timed runs of hard cases.
- **No number in this report changes.** The solver times here leave out the first step, or come from the marks, where the setup always was a stage of its own (569 and 561 µs above). With these values removed, every table and every verdict comes out the same.
- **Control steps, intervals and laps were always complete:** their clocks run around the whole step.
- **The controller computes the same.** Only the place where the clock is read moved.

### Projected and measured

|  | Projected in the [baseline](performance_baseline.md) | Measured |
| --- | --- | --- |
| Shifted start | 1.18× | **1.26×** |
| Without limits first | 1.65× | **2.75×** |

Both projections were too low. For the second one the attempt was taken to cost 69 µs, and it costs 5.8. The projection also left out that OSQP's update and most of its matrices are no longer needed. The upper bound of the plan, 2.6 times, forgot the matrices too.

## Criteria and expectations

Committed before anything was implemented ([configs/phase5b.yaml](../configs/phase5b.yaml)). The part of the file above the line is unchanged, and a test compares it.

| Criterion | Limit | B | C | D |
| --- | --- | --- | --- | --- |
| Accepted, though a limit matters | 0 | – | 0 of 47,563 | 0 of 47,563 |
| Largest error of an accepted command | 1e-09 | – | 2.2e-14 | 2.2e-14 |
| Largest KKT residual of an accepted solution | 1e-08 | – | 6.6e-13 | 6.6e-13 |
| QPs that only A solves | 0 | 0 | 0 | 0 |
| Inexact steering commands, against A | 1.5× | 1.07× (133 and 124) | 1.04× (129 and 124) | 1.09× (135 and 124) |
| Largest error of a steering command, rad | 0.001 | 3.3e-04 | 3.6e-04 | 4.7e-04 |
| Inputs changed by a solver | 0 | 0 of 221,656 | 0 of 221,656 | 0 of 221,656 |
| Twelve laps: other outcome, verdict, failures, steps or lap time | 0 | 0 of 84 | 0 of 84 | 0 of 84 |
| 352 laps of Phase I: the same | 0 | 0 of 616 | 0 of 616 | 0 of 616 |
| Recorded runs with another outcome or verdict | 0.1% | 0.04% SB3, 0.05% NumPy | 0.01% SB3, 0.00% NumPy | 0.03% SB3, 0.03% NumPy |
| Recorded runs with more solver failures | 0 | 0 | 0 | 0 |

*Laps of Phase I: 352 with SB3 or without a policy, and 264 of them again with NumPy.*

|  | Expected | Measured |  |
| --- | --- | --- | --- |
| H1 | starting OSQP from the shifted solution (B) makes the laps 1.10 to 1.25 times as fast. The baseline projected 1.18 | 1.26 times, MPC only 1.28 | **does not hold** |
| H2 | the attempt without limits (C) makes them at least 1.65 times as fast, the projection of the baseline, and at most 2.6 times, which is what is left if a step without limits cost nothing in the solver | 2.75 times, MPC only 3.02 | **does not hold** |
| H3 | C accepts at least 98% of the steps with the residual and 96.5% of those without it in the twelve laps, but less than 90% in the recorded hard cases | 98.1% with policy 2, 95.3% with all three, 96.5% MPC only, 74.7% in the hard cases | **does not hold** |
| H4 | slow steps do not get faster with C. Its 99th percentile is within 5% of A's, and a step with a rejected attempt takes at most 5% longer than the same step with A | p99 -7%, MPC only +0%; rejected steps +2% and -4% | **does not hold** |
| H5 | a better start (D) makes the steps with a rejected attempt at least 1.10 times as fast as with C, on average | 0.90 times | **does not hold** |
| H6 | with pushes C gains less than on calm laps, but at least 1.5 times | 2.51 with pushes, 2.87 at least without | holds |
| H7 | no safety verdict changes in any of the 6,814 recorded runs, and at most 3 runs end with another outcome, for each of B, C and D and each policy backend | 4 verdicts; other outcomes: B, numpy 3, C, numpy 0, D, numpy 2, B, sb3 3, C, sb3 1, D, sb3 2 | **does not hold** |
| H8 | with C, OSQP takes less than 10% of the control interval, and linearising and discretising is the largest part with more than 35% | OSQP 6%, linearising 46% | holds |
| H9 | in real time, asleep between the steps, the median step with C is at least 1.5 times as fast as with A | 1.87 times | holds |

**Six of nine expectations do not hold.** H1, H2 and H4 because the gain is larger than expected. H3 because the other two policies need limits more often than the released one. The other two matter:

- **H5:** a shifted start does not help the steps that need OSQP. It helps where OSQP had little to do anyway, and those steps no longer reach OSQP.
- **H7:** no changed safety verdict was expected. B and D change one, in the same run with both policy backends.

### How the recommendations follow

| The rule | B | C | D |
| --- | --- | --- | --- |
| All correctness criteria met | yes | yes | yes |
| ... the margin of the attempt too | – | yes | yes |
| Times stable: the processes of both sides at most 5% apart | yes: 0.7% | yes: 1.1% | yes: 1.1%, C included |
| Laps, smallest gain of the three (MPC only, NumPy, SB3) | 1.25× | 2.47× | 2.47× |
| p99 and largest step at most 5% longer than with A: needed for the default | no: largest +16% (MPC only) | no: largest +26 to +28% | no: largest +26 to +32% |
| Adds at least 1.02 to C | – | – | no: 1.00 to 1.00 |
| | optional | optional | not worth pursuing |

**Two readings that have to be named.**

- **The last clause of the rule could be applied to B as well.** It says that a candidate is not worth pursuing if it adds less than 1.02 to a better one that has to be chosen instead. It was written for D. Shifting adds nothing to C, so with C in the repository B has no use either. The table gives B the result of its own numbers. The advice is to use C.
- **The largest step is one step.** C misses the default because of single steps in the laps with pushes. The rule was fixed for this case and is not changed now that the numbers are known. Whether 27 instead of 21 ms in one of 13,000 steps (5.4 instead of 4.2 ms with the residual) weighs more than laps that are 2.5 to 3 times as fast is a decision for a review, not for this report.

### What changed after the plan was committed

- **The margin to the limits** was raised from 1e-6 to 1e-4 by the rule of the plan, before the driving and the timing. The choice and the replay were run again with it.
- **The comparison with Phase I** drove the original program once per lap instead of four times. A is compared with it, and B, C and D with A.
- **The look at the changed runs** was run a second time after the timed run, because a column with the slip angle was empty. All other values came out the same.
- **The analysis** got two tables after the timed run: what makes slow steps slow, and the acceptance per policy. The programs that were timed are those that were committed before.

### What was corrected after the review

- **The program for the recommendations** did not look at two things that the plan asks for: the margin of the attempt, and whether the times are stable. A missed margin now counts as a missed criterion of C and D. Times that are not stable, of a candidate or of what it is compared with, give "no verdict", since the plan uses them for none. The rules are the same, and so are the three recommendations: the margin is met, and no time was unstable.
- **The solver time in the first step** of C and D, [above](#solver-time-in-the-first-step).
- **Runs that end alike but drove apart** were looked at, [above](#far-apart-but-the-same-end).

Nothing was timed again. All saved measurements are unchanged; `deviations.csv` and `deviation_steps.csv.xz` are new.

*Background work:* in 80 of the 1,008 timed laps other programs used more than one and a half cores. They are spread over all solvers, and their times are the same in the median. All times in this report are medians over processes, or percentiles with thousands of steps.

## Limits

- **One computer.** All times are from one Apple M4. Whole laps and hard cases were compared on Apple Silicon only. On Linux the automatic checks compare what C and D accept with the exact solution, and drive short stretches.
- **"Exact" is a program too:** dense linear algebra with the limits that OSQP finds at a tolerance of 1e-11, checked by its own residuals. It is far more accurate than the differences discussed here, but it is not a proof.
- **The hard cases are not a sample of normal driving.** They were picked because they failed or came close. Their changed ends say how sensitive such a run is, not how often it happens in normal laps.
- **The proof is about one QP.** A solver that finds the same solution in every step drives the same lap up to rounding, and the hard cases show that rounding can be enough to end differently. This is why the driving was compared as well.
- **The console, the studies and `pilot.baseline` do not offer the new names.** Only `pilot.demo` and programs that ask for them do.
- **The policies were trained with the frozen MPC.** Nothing here was trained again.

## Repeat it

The offline part, about 6 minutes with 9 processes: how much room the checks need, the choices, the replay.

```bash
PYTHONPATH=. uv run python results/phase5b/replay.py gains --out runs/phase5b
```

```bash
PYTHONPATH=. uv run python results/phase5b/replay.py choose --out runs/phase5b
```

```bash
PYTHONPATH=. uv run python results/phase5b/replay.py replay --out runs/phase5b
```

The driving, about an hour with 9 processes. The SB3 policies have to be [there](reproducing.md#get-the-policy):

```bash
PYTHONPATH=. uv run python results/phase5b/driving.py laps --out runs/phase5b
```

```bash
PYTHONPATH=. uv run python results/phase5b/driving.py phase1 --out runs/phase5b
```

```bash
PYTHONPATH=. uv run python results/phase5b/driving.py recorded --policy sb3 --out runs/phase5b
```

```bash
PYTHONPATH=. uv run python results/phase5b/driving.py recorded --policy numpy --out runs/phase5b
```

Then the closer look at every hard case that ends differently:

```bash
PYTHONPATH=. uv run python results/phase5b/afterwards.py --out runs/phase5b
```

And at the runs that end alike but were far apart, about 6 minutes:

```bash
PYTHONPATH=. uv run python results/phase5b/deviations.py --raw runs/phase5b
```

The times, on a Mac: the measuring programs use functions of macOS. First what the solvers do in each step, which is not timed. Then about 70 minutes in which the computer should do nothing else:

```bash
PYTHONPATH=. uv run python results/phase5b/timing.py notes --out runs/phase5b
```

```bash
env -u PYTHONDONTWRITEBYTECODE PYTHONPATH=. uv run python results/phase5b/timing.py run --out runs/phase5b
```

The tables of your own run, printed only:

```bash
PYTHONPATH=. uv run python results/phase5b/analysis.py --raw runs/phase5b
```

Tables and figures of this report, from the [saved raw results](../results/phase5b/README.md):

```bash
PYTHONPATH=. uv run python results/phase5b/analysis.py && PYTHONPATH=. uv run python results/phase5b/figures.py
```

To drive with one of the new solvers:

```bash
uv run python -m pilot.demo --track Austin --controller slip-rl --mu-scale 0.65 --mpc-backend equality
```
