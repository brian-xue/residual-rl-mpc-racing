# Performance baseline: where does the time go?

**Answer: the controller is fast enough, and the largest gain is already in the repository. One control step of today's controller (SlipMPC with the steering residual) takes 1.6 ms of its 50 ms, and 99% of the steps take less than 2 ms. FastSlipMPC drives the same laps, to the last bit, in 1.0 ms per step. Whole laps become 1.65 times faster, but it is off by default. What is left then is mostly the solver, OSQP: more than half of a lap, and nearly all of what makes slow steps slow. Most of this work looks avoidable. In 98% of the steps no limit of the MPC matters, and one linear system gives the same command up to rounding.**

This phase only measured. No file of the stack was changed, nothing was optimised, and the frozen baselines are as they were. What to do comes first, then [how it was measured](#how-it-was-measured) and the results.

|  | SlipMPC + residual: drives today | FastSlipMPC + residual: exists, off by default |
| --- | --- | --- |
| Control step, median and 99th percentile | 1.57 ms, 1.94 ms | 1.00 ms, 1.33 ms |
| A lap of about a minute | 1.73 s | 1.04 s |
| The three largest parts, on average | 40% linearising and discretising, 30% OSQP solve, 9% building the QP | 50% OSQP solve, 16% linearising and discretising, 7% OSQP update |
| What makes the slowest 1% slower than a typical step | 98% iterations of OSQP | 100% iterations of OSQP |
| Residual: observation and network | 8% | 12% |
| Plant, in Rust | 0.6% | 0.9% |

![Mean computing time per control interval](assets/performance/interval.png)

## What to do with it

Ranked by gain, effort and risk together. **Measured** gains come from driven laps. **Projected** ones take an assumed share out of every measured step ([how](#what-could-be-gained)). All are for laps with the residual. From the second on they come on top of FastSlipMPC.

| | Candidate | A lap becomes faster by | Effort | Numerical risk |
| --- | --- | --- | --- | --- |
| 1 | **Use FastSlipMPC by default** | **1.65×, measured** (1.73× without the residual) | very low: one switch. Used and tested since [step 2B-1](phase2_step2b1.md) | none seen: the same bits in all laps here, and in the tests on GitHub's Macs. It has not been compared on Linux |
| 2 | **Solve without limits first**, and ask OSQP only if that solution breaks one | 1.65×, projected. Slow steps stay slow | medium: a new linear solve, with tests | low: the same commands up to rounding (1.3e-15 rad), but not the same bits. All saved laps have to be compared again |
| 3 | **Start OSQP from the last plan, moved on by one step.** The small version of 2 | 1.18×, projected | very low: a few lines | very low: when the same QPs are solved again, laps without pushes give the same bits. With pushes, single commands differ by up to 2e-4 rad |
| 4 | **Call the network without SB3 around it** | 1.05× with PyTorch, 1.07× with NumPy, projected from measured calls | low | PyTorch: none seen, the same bits. NumPy: rounding, up to 1.2e-7 of the full residual. It would also start 0.8 s earlier and need 200 MB less |
| 5 | **Compute the distances to the walls when the track is loaded** | nothing on average. But the first step would take about 3 ms instead of 95 ms (projected). It is the only step that is always over the period | very low | none: the same numbers, only earlier |
| 6 | Analytic Jacobian, and a cheaper matrix exponential, in FastSlipMPC and in the delay compensation | 1.09× and 1.07×, projected | medium | low: the linearisation changes by the error of the finite differences |
| 7 | Observation written into one array | 1.03×, projected | low | none, if the operations stay the same |
| 8 | The control step in Rust or C++, with OSQP | 1.66×, projected, and 1.72× at most. Together with 2: 4.8× | high | medium: everything is written anew. The bits will hardly stay the same |
| 9 | Another QP solver for the steps with limits | not tried. The only one that would shorten the slow steps | very high | high: other answers where a problem is nearly undecided, and new ways to fail |

**Recommendation: do 1.** 4 (with the PyTorch layers) and 5 are small, but they are cheap and change no bit either. 2 is the only other large gain. It pays off if many more laps are planned, or a control rate far above 20 Hz, and it needs a validation of its own. 3 is a cheap first step towards it. 6 to 9 are not worth their effort today. For driving in real time something else matters more: [the processor must not go to sleep](#in-real-time) between the steps.

**Not worth it:**
- **The plant.** In Rust it is about 1% of a lap or less.
- **Avoiding allocations for its own sake.** Asking for memory takes 1% of the processor time, copying and clearing it 3 to 4%. Garbage collection takes 0.003%. FastSlipMPC already avoids the one large array.
- **OSQP without polishing.** It saves 70 µs per step. But polishing is what makes the answers exact, and independent of where OSQP started.
- **More threads.** A step takes as long with the default threads as with one.

## How it was measured

Settings, criteria and hypotheses were committed before the run: [configs/performance.yaml](../configs/performance.yaml). Program: [bench.py](../results/performance/bench.py). Tables: [analysis.py](../results/performance/analysis.py) from the raw data ([files and units](../results/performance/README.md)). What was added afterwards, and one mistake, are listed [at the end](#criteria-and-hypotheses).

**Computer:** MacBook Air with Apple M4 (4 performance and 6 efficiency cores, 16 GB, no fan), macOS 27.2.1, mains power. Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1 with Apple's Accelerate, OSQP 1.1.3 with its own linear solver (QDLDL), PyTorch 2.15.0 on the processor, Stable-Baselines3 2.9.2. One process, one car, one thread for every library. All versions and settings: [machine.json](../results/performance/raw/machine.json).

### Words

| | |
| --- | --- |
| **Control step** | one decision of the controller, every 50 ms of simulated time: `act` with everything in it. `pilot.closedloop` logs it as `act_ms`. (The logged `solve_ms` is only the part inside OSQP) |
| **Control interval** | control step, five physics steps of the plant, loop and log |
| **Typical step** | mean of the steps between the 45th and the 55th percentile |
| **Residual** | the steering correction of Arm R, seed 2: observation, network, clipping, adding |
| **Back to back** | the next step begins as soon as the last one has ended, as in every simulation. All times are like this, except in [real time](#in-real-time) |

### Two vehicle models

They are easy to mix up in a profile, because both are single-track models and both are integrated.

| | Plant: the simulated car | Prediction model: what the MPC expects |
| --- | --- | --- |
| Tires | Pacejka, true friction | linear, nominal friction |
| State | position, steering angle, speed, yaw, yaw rate, sideslip | lateral and heading error, sideslip, yaw rate, speed; held steering and acceleration |
| Integration | RK4 at 100 Hz | linearised with finite differences at 20 points of the plan, exact zero-order hold (`expm` of an 8 × 8 matrix) |
| Evaluations per interval | 20 | 168 (21 linearisations: 20 stages and the delay compensation) |
| Code | Gym-Khana with [tires.py](../pilot/tires.py) in Python, or [pilot_core](../pilot_core/) in Rust | [mpc.py](../pilot/mpc.py) in loops, [fastmpc.py](../pilot/fastmpc.py) on arrays. Both Python |

### Laps

Twelve laps of about a minute: Austin, Catalunya, Silverstone and Spielberg, each with friction 1.0, with friction 0.65, and with a push every 20 to 40 m (35 N to the side or 2.2 N m of yaw, the moderate sizes of [step 1.5](phase2_step15.md)). They were chosen so that every controller finishes them. They say nothing about how robust a controller is, and nothing about the steps of a car that spins.

Every controller drove them in five fresh processes, after a lap to warm up. That makes 60 laps and about 67,000 steps per controller without marks, and as many with them. The Python plant and the detailed marks were measured on four of the laps, in three processes. The first step of a lap, in which OSQP is set up, is not in the statistics. It is reported with the [cold start](#cold-start-and-memory).

### Marks

The files of the stack were not touched. [marks.py](../results/performance/marks.py) compiles copies of some functions in memory, with a mark before chosen statements. A mark notes the clock and which stage begins. So every moment belongs to exactly one stage, and the stages add up to the lap. If a statement is not found exactly once, the program stops.

Each lap was driven without marks and with them, in random order in the same process. Statistics of whole control steps come from laps **without** marks, everything about their parts from laps with them. The marks make a lap less than 0.5% longer, the detailed ones up to 2.5%.

**All 756 laps are the same laps.** For each of the twelve laps, with and without the residual, the log is the same to the last bit in every process, with and without marks, with both plants, and with SlipMPC and FastSlipMPC (all columns but the two with times). The laps without pushes also equal the reference laps of Phase I in outcome, lap time and all other saved metrics.

## End to end

| Rust plant, µs | Step, median | mean | SD | p95 | p99 | p99.9 | largest | largest that comes back | Whole interval, median | Lap, median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | **1,460** | 1,358 | 374 | 1,518 | 2,286 | 4,581 | 22,226 | 21,772 | 1,479 | 1.61 s |
| SlipMPC + residual | **1,573** | 1,460 | 354 | 1,627 | 1,939 | 3,751 | 66,375 | 4,872 | 1,594 | 1.73 s |
| FastSlipMPC | **889** | 776 | 365 | 928 | 1,557 | 3,984 | 21,144 | 21,017 | 909 | 0.92 s |
| FastSlipMPC + residual | **1,002** | 875 | 201 | 1,033 | 1,334 | 2,459 | 7,443 | 4,289 | 1,021 | 1.04 s |

*Largest that comes back:* every step was measured in five processes. This is the largest median of these five. What goes beyond it came from the computer, not from the program. The same statistics for whole intervals and laps are in [latency.csv](../results/performance/tables/latency.csv).

![How many steps take longer than a given time](assets/performance/latency.png)

| Control step, µs | Laps | median | p95 | p99 | p99.9 | largest | largest that comes back |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | friction 1.0 | 1,464 | 1,509 | 1,639 | 2,914 | 4,604 | 2,479 |
| SlipMPC | friction 0.65 | 1,461 | 1,498 | 1,714 | 2,889 | 7,189 | 2,610 |
| SlipMPC | pushes, friction 0.8 and 1.0 | 1,312 | 1,794 | 3,102 | 7,098 | 22,226 | 21,772 |
| SlipMPC + residual | friction 1.0 | 1,575 | 1,611 | 1,636 | 1,769 | 2,843 | 1,928 |
| SlipMPC + residual | friction 0.65 | 1,576 | 1,639 | 1,888 | 4,955 | 66,375 | 1,926 |
| SlipMPC + residual | pushes, friction 0.8 and 1.0 | 1,447 | 1,660 | 2,281 | 3,537 | 11,127 | 4,872 |
| FastSlipMPC | friction 1.0 | 891 | 919 | 1,002 | 1,757 | 3,249 | 1,900 |
| FastSlipMPC | friction 0.65 | 890 | 921 | 1,032 | 1,727 | 2,103 | 2,034 |
| FastSlipMPC | pushes, friction 0.8 and 1.0 | 727 | 1,200 | 2,513 | 6,465 | 21,144 | 21,017 |
| FastSlipMPC + residual | friction 1.0 | 1,004 | 1,028 | 1,053 | 1,285 | 2,052 | 1,342 |
| FastSlipMPC + residual | friction 0.65 | 1,003 | 1,032 | 1,096 | 1,978 | 6,658 | 1,344 |
| FastSlipMPC + residual | pushes, friction 0.8 and 1.0 | 855 | 1,056 | 1,806 | 2,974 | 7,443 | 4,289 |

- **Lower friction hardly matters, pushes do.** With pushes the median is lower, because many of these steps need fewer iterations, and the tail is longer.
- **One of 266,840 steps took longer than the period:** 66 ms, with SlipMPC + residual on Catalunya. The same step took 1.6 ms in all nine other measurements. So it was the computer.
- **The slowest step that comes back** is on Catalunya with pushes, without the residual: 3,150 iterations and 21 to 22 ms, every time.
- **The solver cannot use up the period here.** OSQP stops after 4,000 iterations at the latest. At 6.6 µs each that is 26 ms.

**Whole laps with both plants.** The config of Phase I says Rust. With the Python plant the same laps take 28 to 49% longer:

| The four laps driven with both | Interval, Rust plant: median / p99, µs | Python plant | Mean lap, Rust | Python | Plant's share of the interval, Rust | Python |
| --- | --- | --- | --- | --- | --- | --- |
| SlipMPC | 1,349 / 2,500 | 1,736 / 2,864 | 1.55 s | 2.02 s | 0.6% | 23% |
| SlipMPC + residual | 1,590 / 2,239 | 1,976 / 2,464 | 1.65 s | 2.11 s | 0.6% | 22% |
| FastSlipMPC | 753 / 1,895 | 1,145 / 2,279 | 0.90 s | 1.34 s | 1.1% | 33% |
| FastSlipMPC + residual | 1,018 / 1,510 | 1,402 / 1,899 | 1.01 s | 1.45 s | 0.9% | 31% |

## Where the time of a control interval goes

| Mean per control interval, µs (share) | SlipMPC | SlipMPC + residual | FastSlipMPC | FastSlipMPC + residual |
| --- | --- | --- | --- | --- |
| **Control interval** | 1,376 (100%) | 1,484 (100%) | 797 (100%) | 895 (100%) |
| &nbsp;&nbsp;&nbsp;&nbsp;**Control step** | 1,357 (99%) | 1,465 (99%) | 779 (98%) | 876 (98%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**MPC** | 1,355 (98%) | 1,349 (91%) | 776 (97%) | 764 (85%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Delay compensation | 46.3 (3%) | 46.9 (3%) | 46.0 (6%) | 46.4 (5%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Reference preview, warm start, state | 21.8 (2%) | 21.9 (1%) | 16.0 (2%) | 16.2 (2%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Linearise and discretise 20 stages | 591 (43%) | 596 (40%) | 142 (18%) | 144 (16%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*model evaluations for the differences* | 345 (25%) | 348 (23%) | 18.2 (2%) | 18.4 (2%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*copies for the differences* | 52.2 (4%) | 51.7 (3%) | 6.53 (0.8%) | 6.74 (0.8%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*affine system* | 32.7 (2%) | 33.4 (2%) | 43.4 (5%) | 43.6 (5%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*ZOH: augmented matrix, exponential* | 132 (10%) | 133 (9%) | 70.4 (9%) | 71.1 (8%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*stage matrices, loop* | 29.5 (2%) | 29.9 (2%) | 3.90 (0.5%) | 3.92 (0.4%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;QP: bounds, cost, constraint matrix | 129 (9%) | 130 (9%) | 36.5 (5%) | 37.0 (4%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;OSQP update | 94.3 (7%) | 95.1 (6%) | 65.7 (8%) | 66.1 (7%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*read the entries of the matrix* | 28.9 (2%) | 29.1 (2%) | 0.800 (0.1%) | 0.818 (0.1%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*native: scale and factorise* | 59.9 (4%) | 60.2 (4%) | 59.7 (7%) | 59.8 (7%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*Python wrapper* | 5.54 (0.4%) | 5.80 (0.4%) | 5.22 (0.7%) | 5.53 (0.6%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;OSQP solve | 465 (34%) | 450 (30%) | 465 (58%) | 449 (50%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*native: iterations* | 387 (28%) | 372 (25%) | 387 (48%) | 371 (41%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*native: polishing* | 70.1 (5%) | 70.2 (5%) | 70.0 (9%) | 69.7 (8%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;*Python wrapper* | 7.76 (0.6%) | 8.32 (0.6%) | 7.78 (1%) | 8.04 (0.9%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Read the solution | 7.26 (0.5%) | 7.57 (0.5%) | 5.06 (0.6%) | 5.20 (0.6%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Residual** | – | 113 (8%) | – | 110 (12%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Observation | – | 44.4 (3%) | – | 43.3 (5%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Network (SB3 predict) | – | 63.6 (4%) | – | 61.6 (7%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Clip, scale, add | – | 5.26 (0.4%) | – | 5.06 (0.6%) |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Command** | 2.49 (0.2%) | 2.49 (0.2%) | 2.34 (0.3%) | 2.31 (0.3%) |
| &nbsp;&nbsp;&nbsp;&nbsp;**Plant, 5 physics steps** | 8.44 (0.6%) | 8.61 (0.6%) | 8.41 (1%) | 8.49 (0.9%) |
| &nbsp;&nbsp;&nbsp;&nbsp;**Simulation loop, log** | 10.6 (0.8%) | 10.5 (0.7%) | 10.4 (1%) | 10.3 (1%) |

*Italics:* divided with the detailed marks, or with OSQP's own clock. Everything is a mean over all steps of the twelve laps.

- **SlipMPC spends most of its time in Python loops**, calling the prediction model 168 times and copying its inputs. FastSlipMPC evaluates all points at once: 142 instead of 591 µs for the 20 stages.
- **It also builds the QP faster**, in 37 instead of 129 µs. SlipMPC fills a dense matrix of 340 × 200 numbers in every step, and only 1,831 of them can be other than zero.
- **FastSlipMPC spends most of its time in OSQP:** 531 of 779 µs without the residual.
- **The delay compensation is the same scalar code in both:** 46 µs.

**Python itself.** What is outside OSQP is not one hot spot, but many small calls. FastSlipMPC needs a third of them:

| Per control step | SlipMPC | SlipMPC + residual | FastSlipMPC | FastSlipMPC + residual |
| --- | --- | --- | --- | --- |
| Calls of Python functions | 1,029 | 1,368 | 306 | 645 |
| Calls from Python into C | 1,518 | 1,980 | 460 | 922 |
| Time outside native OSQP, mean µs | 841 | 962 | 262 | 375 |

Allocating memory is cheap. The large array of SlipMPC takes 7 µs to allocate and clear, but 77 µs with everything that is written into it in Python, and 27 µs to read it again:

| One call | µs | In |
| --- | --- | --- |
| A dense array of 340 × 200 zeros (544 kB): allocate and clear | 7.22 | SlipMPC |
| The same with the constraint matrix filled in | 77.3 | SlipMPC |
| Read its 1,831 entries for OSQP | 27.3 | SlipMPC |
| `np.r_` of 12 pieces, as in the observation | 5.73 | residual |
| `np.concatenate` of 3 pieces | 0.392 | FastSlipMPC |

<details>
<summary>The same by library, from samples of the processor every millisecond</summary>

| Processor time by library (sampled every ms) | SlipMPC + residual | FastSlipMPC + residual |
| --- | --- | --- |
| OSQP: iterations | 24.2% | 39.8% |
| Python | 26.1% | 20.5% |
| NumPy | 22.6% | 13.7% |
| OSQP: polishing | 4.6% | 7.5% |
| OSQP: new matrix | 4.1% | 6.3% |
| math | 6.0% | 1.1% |
| memory: copy, clear | 3.7% | 2.7% |
| BLAS and LAPACK | 1.8% | 2.4% |
| other | 2.1% | 0.8% |
| torch | 1.3% | 1.5% |
| memory: malloc | 1.1% | 1.0% |
| OSQP: new step size | 0.7% | 1.0% |
| SciPy | 0.5% | 0.8% |
| plant in Rust | 0.4% | 0.5% |
| system calls | 0.4% | 0.3% |

</details>

## The two vehicle models

**Plant.** The Rust plant takes 8.5 µs per control interval, the Python plant 410 µs. There is nothing left to gain.

| Plant, one call, µs | per | Python | Rust | Ratio |
| --- | --- | --- | --- | --- |
| Tire forces (Pacejka) | state | 2.33 | 0.0543 | 43× |
| State derivative, tire forces included | state | 2.69 | 0.0616 | 44× |
| RK4 step, 4 derivatives | physics step | 14.8 | 0.332 | 44× |
| Track limits and walls | physics step | 20.3 | 0.536 | 38× |
| Projection on the line | physics step | 3.05 | 0.131 | 23× |
| Planned speed | call | 0.922 | 0.0106 | 87× |

<details>
<summary>The Python plant in a lap: less than a quarter of its time is physics</summary>

| Python plant in a lap | µs per interval | Share |
| --- | --- | --- |
| Track limits and walls | 140 | 34% |
| RK4 with the tire model | 93.3 | 23% |
| Simulator: collisions, poses, time to collision | 47.8 | 12% |
| Projection on the line, progress | 46.3 | 11% |
| Servo, speed command | 25.7 | 6% |
| Simulator: command buffers | 23.3 | 6% |
| Simulator: lidar scan | 22.2 | 5% |
| Push, acceleration metrics | 10.2 | 2% |
| Verdict on the step | 1.92 | 0% |
| Loop | 0.383 | 0% |
| Call, rest | 0.111 | 0% |
| **All** | **411** | 100% |

</details>

**Prediction model.** This is where vehicle dynamics cost something, inside the MPC and in Python:

| Prediction model of the MPC, one call | µs | per control step |
| --- | --- | --- |
| `SlipMPC.f`, one state | 1.50 | 168 calls in SlipMPC, 8 in FastSlipMPC (delay) |
| `FastSlipMPC._f_all`, 160 states at once | 14.0 | 1 in FastSlipMPC |
| `expm`, one 8 × 8 matrix | 4.18 | 21 in SlipMPC, 1 in FastSlipMPC (delay) |
| `expm`, 20 matrices in one call | 63.2 | 1 in FastSlipMPC |
| `SlipMPC._disc`, one stage | 26.8 | 21 in SlipMPC |
| **20 stages, one after the other** | **540** | SlipMPC |
| **20 stages at once** | **129** | FastSlipMPC |
| Delay compensation as it is | 28.1 | 1 in both |
| Delay compensation through the batched code (only here) | 29.7 | – |

**One stage after the other, or all at once.** On arrays, a call costs about 23 µs whatever the number of stages, and then 5 µs per stage instead of 27. That pays off from two stages on. It gains nothing for the delay compensation, which is a single stage.

| Stages | 1 | 2 | 5 | 10 | 20 | 40 |
| --- | --- | --- | --- | --- | --- | --- |
| Batched, µs | 28.1 | 33.8 | 49.6 | 75.8 | 129 | 231 |
| One after the other, µs | 26.8 | 53.7 | 134 | 268 | 537 | 1,073 |

In FastSlipMPC, half of the time for the 20 stages goes into the matrix exponential, 30% into the affine system, and only an eighth into the model itself. So an analytic Jacobian saves less there than one might expect.

## The solver and the slow steps

**Time is iterations.** OSQP looks every 25 iterations whether it is done, so their number is a multiple of 25. Each takes 6.6 µs. Iterations and changes of the step size explain more than 99.9% of the variation of OSQP's time.

| Iterations | Steps | Native iterations, median µs | Step, SlipMPC + residual | Step, FastSlipMPC + residual | Of the slowest 1% | No limit matters | Slip angle at its limit | Pushed in the last 0.5 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 39% | 168 | 1,247 | 669 | 0% | 100% | 0% | 1% |
| 50 | 7.9% | 331 | 1,414 | 833 | 0% | 97.2% | 3% | 19% |
| 75 | 52% | 511 | 1,591 | 1,013 | 0% | 99.1% | 1% | 3% |
| 100 | 0.4% | 661 | 1,751 | 1,165 | 13% | 4% | 96% | 94% |
| 125 to 200 | 0.7% | 994 | 2,081 | 1,497 | 70% | 1% | 99% | 88% |
| 225 to 500 | 0.2% | 1,639 | 2,718 | 2,146 | 16% | 0% | 100% | 95% |
| more than 500 | 0.01% | 3,784 | 4,849 | 4,288 | 1% | 0% | 100% | 100% |

![Iterations, and what slow steps are made of](assets/performance/tail.png)

**The slowest 1% of the steps are slow because of these iterations, and almost nothing else.** Here every step counts once, with its median over the five processes:

| µs | SlipMPC + residual: typical step | slowest 1% | Share of the difference | FastSlipMPC + residual: typical step | slowest 1% | Share of the difference |
| --- | --- | --- | --- | --- | --- | --- |
| OSQP solve | 555 | 1,207 | 98% | 555 | 1,208 | 100% |
| OSQP update | 93.8 | 93.9 | 0% | 65.6 | 65.7 | 0% |
| Linearise, discretise | 590 | 593 | 1% | 143 | 143 | 0% |
| QP matrix and vectors | 128 | 129 | 0% | 36.6 | 36.7 | 0% |
| Delay compensation | 45.9 | 46.2 | 0% | 45.8 | 46.0 | 0% |
| Preview, warm start, rest of the MPC | 31.0 | 31.4 | 0% | 23.4 | 23.5 | 0% |
| Residual | 110 | 111 | 0% | 108 | 109 | 0% |
| **Control step** | **1,553** | **2,216** | **100%** | **977** | **1,634** | **100%** |

**Many iterations mean that a limit matters.** In 98% of the steps with 100 iterations or more, the solution touches a limit of the MPC. It is always a limit of the slip angles, and in three of four cases the car was pushed less than half a second before. OSQP then has to find out which of these limits hold. The three longest solves (3,150, 2,425 and 2,250 iterations) come in the first step after a push, when the limit for the change of the steering is touched as well. All three are in laps without the residual.

**In all other steps the iterations only find out that no limit matters.** This can be checked directly: solve the QP without any limits, which is one linear system. If the result keeps all limits, it is the solution of the QP, because the slacks only cost. So it is in

| Steps in which no limit matters | SlipMPC | SlipMPC + residual |
| --- | --- | --- |
| friction 1.0 | 99.7% of 4,455 | 99.9% of 4,441 |
| friction 0.65 | 98.9% of 4,459 | 99.9% of 4,448 |
| pushes, friction 0.8 and 1.0 | 91.1% of 4,460 | 94.5% of 4,445 |
| **all twelve laps** | 96.6% of 13,374 | 98.1% of 13,334 |

These steps still take 25 to 75 iterations, with few exceptions, and 362 µs on average. That is the largest piece of time that could go away.

**The commands of today are exact.** At the end OSQP polishes its solution: it takes the limits that seem to hold and solves one linear system with them. Where that succeeds, in all but 10 of the 26,684 steps, the command is the exact solution of the QP up to rounding (1.3e-15 rad, 5.8e-14 m/s²). In those 10 it is off by up to 3e-4 rad. This is why other ways to the same solution carry little numerical risk.

**A better start helps on average, but not in the slow steps.** SlipMPC lets OSQP begin with the last plan as it is. One control step later this plan belongs one step further on. The same QPs of four laps, solved again offline in their order:

| The same QPs with other settings | Iterations, mean | Native solve, mean µs | Change | p99, µs | Steering command differs by, p99 | at most |
| --- | --- | --- | --- | --- | --- | --- |
| As it is | 58.9 | 520 | – | 1,486 | 0 | 0 |
| Look every 5 iterations instead of 25 | 48.0 | 486 | -7% | 1,533 | 0 | 4e-05 rad |
| Start from the last solution, shifted by one step | 34.7 | 358 | -31% | 1,260 | 0 | 2e-04 rad |
| Both | 29.7 | 348 | -33% | 1,295 | 0 | 2e-04 rad |
| Without polishing | 58.9 | 453 | -13% | 1,393 | 2e-04 rad | 3e-04 rad |

- Moved on by one step, almost a third of the native time goes away. In the two laps without pushes the commands are the same, bit for bit.
- The longest solve becomes longer: 3,650 instead of 3,150 iterations.
- This is a replay. Every QP is the one of the driven lap, and nobody has driven with these settings.

## The residual

It costs 110 µs per step: 8% with SlipMPC, 12% with FastSlipMPC.

**Observation:** 44 µs for 38 numbers. No single part stands out.

| Observation from the inside | µs |
| --- | --- |
| Curvature and speed ahead (`np.interp`) | 11.6 |
| Distances to the walls | 10.4 |
| Car, errors, last commands (`np.r_`) | 9.74 |
| Planned acceleration | 4.21 |
| Command of the MPC, join | 4.18 |
| Clip, float32 | 1.54 |
| Call, rest | 0.286 |
| **All** | **42.0** |

**Network:** two layers of 128, 21,762 parameters. Measured one observation at a time, on all 13,300 observations from driving for each of the three released policies:

| One observation, µs | median | mean | SD | p95 | p99 | largest | Largest difference from SB3 | Laps the same, bit for bit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SB3 `predict` (what drives) | **49.0** | 49.5 | 8.23 | 51.5 | 57.5 | 861 | 0 | – |
| SB3 policy without `predict` | **30.2** | 30.4 | 1.19 | 31.1 | 36.3 | 4,096 | 0 | – |
| PyTorch layers, `inference_mode` | **15.0** | 14.9 | 0.800 | 15.5 | 15.8 | 456 | 0 | 36 of 36 |
| NumPy, float32 | **5.29** | 5.26 | 0.382 | 5.50 | 5.62 | 142 | 1.2e-07 | 0 of 36 |

- **The network itself takes 5 µs. The other 44 µs are what is around it.** PyTorch's layers alone take 15 µs and give the same bits. `predict` adds checks, conversions and a probability distribution that a deterministic action does not need.
- **In a lap `predict` takes 62 µs**, a quarter more than in a loop that does nothing else.
- **NumPy differs by rounding**, at most 1.2e-7 of the full residual. The 36 laps driven with it are not the same to the last bit, but outcome and lap time are the same in all of them. In the laps of the cold start, the median step of SlipMPC + residual falls from 1.58 to 1.52 ms.
- **Clipping, scaling and adding** take 5 µs.

These other ways to evaluate the policy exist in the benchmark only ([actors.py](../results/performance/actors.py)).

## Cold start and memory

Ten fresh processes each, and three with empty caches, as after an installation:

| Median, ms | SlipMPC | + residual, SB3 | + residual, NumPy (only here) | + residual, SB3, empty caches |
| --- | --- | --- | --- | --- |
| Start of Python | 44.1 | 41.6 | 27.8 | 17.2 |
| `import numpy` | 31.9 | 32.0 | 28.3 | 130 |
| `import scipy` | 67.7 | 68.2 | 67.2 | 270 |
| `import pilot` (with Gym-Khana, numba) | 510 | 506 | 509 | 1,319 |
| Read the config | 2.85 | 2.86 | 2.87 | 2.93 |
| `Track`: map, line, geometry | 496 | 498 | 497 | 507 |
| `import torch` | – | 422 | – | 980 |
| `import stable_baselines3` | – | 7.14 | – | 34.2 |
| Load the NumPy weights | – | – | 0.811 | – |
| Controller, policy file | 0.101 | 387 | 0.274 | 1,405 |
| Simulation: car, plan | 537 | 506 | 538 | 4,200 |
| **Until the first control step** | 1,690 | 2,475 | 1,674 | 8,877 |
| First control step | 2.61 | 94.9 | 94.9 | 94.2 |
| Second control step | 1.21 | 1.48 | 1.38 | 1.45 |
| Rest of the lap | 1,662 | 1,799 | 1,725 | 1,797 |
| **Whole process** | 3,356 | 4,371 | 3,497 | 10,774 |
| Memory at the end (footprint), MB | 388 | 586 | 389 | 716 |

- **The first control step with the residual takes 95 ms**, almost two periods. The table of distances to the walls is computed when it is first needed, and that is in this step. Without the residual it takes 2.6 ms.
- **PyTorch costs 0.8 s and 200 MB** at the start: 0.42 s to import it, 0.39 s to load the policy for the first time. Another policy after that takes 3.5 ms.

**Every further lap** in the same process costs a few milliseconds more than its steps:

| Once per lap, median ms | SlipMPC | SlipMPC + residual | FastSlipMPC | FastSlipMPC + residual |
| --- | --- | --- | --- | --- |
| New simulation, start state, plan and MPC | 1.14 | 1.18 | 1.14 | 1.16 |
| OSQP setup, in the first step | 0.73 | 0.74 | 0.58 | 0.59 |
| *of this native* | 0.13 | 0.13 | 0.13 | 0.13 |
| First control step | 2.45 | 2.69 | 2.17 | 2.41 |
| Summary and table after the lap | 1.98 | 2.01 | 1.93 | 1.99 |

## In real time

A simulation never waits. A controller on a car computes for a millisecond or two and then sleeps until the next 50 ms. The plan had one lap like this for both controllers with the residual, in two processes each. **A median step then took 6.7 ms with SlipMPC and 5.2 ms with FastSlipMPC, five and six times as long as back to back.** 99% took less than 10.4 and 7.6 ms, the longest 14.6 and 17.5 ms.

To find the reason, four ways to wait were compared afterwards, on the first 20 s of that lap and of the lap with the longest solve:

| First 20 s of the lap, in real time | Waiting for the next 50 ms | Step, median ms | p99 | longest | Steps on efficiency cores | Fixed piece of work, median µs | Late, median ms | Last end after the period began, ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FastSlipMPC + residual, Spielberg pushes | asleep, as in the plan | 5.07 | 7.47 | 8.17 | 86% | 269 | 5.0 | 13.2 |
| FastSlipMPC + residual, Spielberg pushes | asleep, declared *user interactive* | 4.98 | 7.42 | 8.79 | 82% | 268 | 5.0 | 13.8 |
| FastSlipMPC + residual, Spielberg pushes | asleep, real-time thread | 4.78 | 7.25 | 7.45 | 81% | 266 | 0.0 | 7.49 |
| FastSlipMPC + residual, Spielberg pushes | awake | 1.01 | 1.34 | 2.48 | 0% | 33.9 | 0.0 | 2.48 |
| FastSlipMPC, Catalunya pushes | asleep, as in the plan | 3.97 | 8.56 | 40.3 | 87% | 266 | 5.0 | 43.3 |
| FastSlipMPC, Catalunya pushes | asleep, declared *user interactive* | 4.19 | 8.44 | 31.0 | 92% | 268 | 5.0 | 35.7 |
| FastSlipMPC, Catalunya pushes | asleep, real-time thread | 3.66 | 6.97 | 40.5 | 83% | 267 | 0.0 | 40.5 |
| FastSlipMPC, Catalunya pushes | awake | 0.736 | 1.91 | 20.6 | 0% | 33.7 | 0.0 | 20.6 |
| SlipMPC, Catalunya pushes | asleep, as in the plan | 5.86 | 10.4 | 38.5 | 65% | 266 | 5.0 | 43.5 |
| SlipMPC, Catalunya pushes | asleep, declared *user interactive* | 5.67 | 9.06 | 44.1 | 75% | 263 | 7.6 | 54.1 |
| SlipMPC, Catalunya pushes | asleep, real-time thread | 5.74 | 9.01 | 43.9 | 67% | 264 | 0.0 | 43.9 |
| SlipMPC, Catalunya pushes | awake | 1.30 | 2.28 | 21.0 | 0% | 32.9 | 0.0 | 21.0 |

- **It is not the program.** Awake between the steps, a step takes as long as back to back. After sleeping, macOS runs it mostly on efficiency cores and with a low clock: a fixed piece of work takes eight times as long.
- **A higher priority does not help.** A real-time thread wakes up in time instead of 5 to 10 ms late, but computes just as slowly.
- **Ordinary steps have room enough, the longest solve does not.** It took 31 to 44 ms when asleep. In one of the six laps the program had also woken up 10 ms late, and that step ended 54 ms after its period had begun. Awake it takes 21 ms.

So if this stack has to drive in real time on such a computer, it should not sleep between the steps. That gains more than any candidate above and does not touch the controller. On other computers this has to be measured again.

## Compared with the report of November

[performance_profile.md](performance_profile.md) looked at the whole project of that time: kinematic MPC, training, evaluation. Its programs still run. The same measurements today:

| µs, where no other unit | Report of 20 November | Same program today | Change | Nearest number of this baseline |
| --- | --- | --- | --- | --- |
| lap of S-E (SlipMPC, Python plant), per control step | 1,980 | 1,796 | -9% | 1,813 |
| lap of RL δa+wall (kinematic MPC), Rust, per control step | 193 | 191 | -1% | – |
| lap of RL δa+wall (kinematic MPC), Python, per control step | 837 | 699 | -16% | – |
| SlipMPC.solve, median | 1,488 | 1,479 | -1% | 1,459 |
| SlipMPC.solve, p95 | 1,646 | 1,589 | -3% | 1,516 |
| SlipMPC.solve, p99 | 2,025 | 2,391 | +18% | 2,142 |
| SlipMPC.solve, max | 5,630 | 5,523 | -2% | 21,757 |
| discretisation (_disc, 21 calls), median | 615 | 608 | -1% | 634 |
| OSQP solve, median | 584 | 585 | +0% | 584 |
| OSQP iterations, median | 75.0 | 75.0 | +0% | 75.0 |
| correlation of solve time and iterations | 0.86 | 0.82 | -5% | 0.99 |
| Python plant, 5 physics steps, median | 416 | 401 | -4% | 411 |
| Rust plant, 5 physics steps, median | 7.83 | 7.83 | -0% | 8.17 |
| SB3 predict in a lap, median | 55.4 | 53.8 | -3% | 61.5 |
| network alone: SB3 predict, median | 49.6 | 48.5 | -2% | 49.0 |
| network alone: torch, policy without predict, median | 28.1 | 28.1 | -0% | 30.2 |
| network alone: NumPy, median | 6.40 | 6.49 | +1% | 5.29 |

- **The medians of SlipMPC, OSQP and the network are the same as then, within 3%.** The tail is less reproducible.
- **Laps with the Python plant are 9 and 16% faster than then.** The reason was not looked for.
- **The README's median for a step still holds** (1.5 ms). Its 99th percentile (2.0 ms) depends on the laps: 1.6 ms with friction 1.0, 3.1 ms with pushes. A lap with SlipMPC takes less than its 2.5 s: 2.0 s with the Python plant and 1.6 s with the Rust plant.
- **Jacobians on arrays were expected to make laps with SlipMPC 1.4 times faster.** They exist now, in FastSlipMPC, together with a cheaper QP. Measured: 1.73 times.
- **A policy in NumPy was expected to make laps 1.3 times faster.** That was for the kinematic MPC in Rust, where a whole step takes only 0.19 ms. For the current stack it is 1.04 to 1.07 times.
- **SlipMPC in Rust was expected to be 5 to 10 times faster.** As long as OSQP works as it does now, 2.6 times is the ceiling, or 2.8 times with the residual.
- **An open question is answered.** The report saw OSQP order and factorise its matrix more than once per lap. The matrix changes in every step, so it is scaled and factorised in every step (60 µs). The ordering belongs to polishing, which sets up a small system of its own each time.
- **Not measured again:** training, and evaluations with several processes. With eight of them every lap ran three to four times slower (section 5.3 there). No candidate above changes that.

## What could be gained

**Ceilings.** If a part is a share *p* of the lap, a lap without it is 1 / (1 − *p*) times faster (Amdahl). The shares are measured. No real change reaches these numbers.

| If this took no time at all | SlipMPC + residual: share of the lap | Lap at most | FastSlipMPC + residual: share of the lap | Lap at most |
| --- | --- | --- | --- | --- |
| Linearise and discretise | 40% | 1.67× | 16% | 1.19× |
| QP matrix and vectors | 9% | 1.10× | 4% | 1.04× |
| Delay compensation | 3% | 1.03× | 5% | 1.05× |
| OSQP update | 6% | 1.07× | 7% | 1.08× |
| OSQP solve | 30% | 1.43× | 50% | 2.00× |
| Observation | 3% | 1.03× | 5% | 1.05× |
| Network | 4% | 1.04× | 7% | 1.07× |
| Plant | 0.6% | 1.01× | 0.9% | 1.01× |
| All but native OSQP, plant and simulation | 65% | 2.84× | 42% | 1.72× |
| Native OSQP | 34% | 1.51× | 56% | 2.25× |

**Projections: not measurements, except for the first row.** An assumed share of the part is taken out of every measured step:
- *Linear solve first:* no iterations in the steps where no limit matters. The solve is taken to cost what polishing costs today (69 µs), also where it was in vain.
- *Shifted plan:* the measured ratio of the replay, for the mean only.
- *Network:* the measured ratio of the calls alone.
- *The rest is assumed:* an analytic Jacobian saves 80% of the model evaluations, copies and the affine system, a short series 75% of the exponential, one array 60% of the observation, Rust or C++ 95% of everything outside OSQP.

| Change | On top of | Saves, µs per step | Mean step | p99 | Lap | Lap, if the part cost nothing |
| --- | --- | --- | --- | --- | --- | --- |
| **FastSlipMPC, which exists: measured** | SlipMPC + residual | 585 | **1.67×** | 1.45× | **1.65×** | – |
| One linear solve first, OSQP only if a limit matters | FastSlipMPC + residual | 354 | 1.68× | 1.02× | 1.65× | 1.97× |
| OSQP started from the shifted plan | FastSlipMPC + residual | 138 | 1.19× | – | 1.18× | 1.97× |
| NumPy for the network | FastSlipMPC + residual | 55.0 | 1.07× | 1.09× | 1.07× | 1.07× |
| PyTorch layers without SB3 around them | FastSlipMPC + residual | 42.7 | 1.05× | 1.07× | 1.05× | 1.07× |
| Observation written into one array | FastSlipMPC + residual | 25.4 | 1.03× | 1.04× | 1.03× | 1.05× |
| Analytic Jacobian, affine system on arrays | FastSlipMPC + residual | 75.6 | 1.09× | 1.08× | 1.09× | 1.12× |
| ZOH by a short series instead of expm | FastSlipMPC + residual | 57.2 | 1.07× | 1.06× | 1.07× | 1.10× |
| OSQP without polishing | FastSlipMPC + residual | 69.7 | 1.09× | 1.09× | 1.08× | 1.08× |
| Everything but native OSQP in Rust or C++ | FastSlipMPC + residual | 358 | 1.69× | 1.54× | 1.66× | 1.72× |
| Network, observation, Jacobian and ZOH together | FastSlipMPC + residual | 213 | 1.32× | 1.30× | 1.31× | 1.45× |
| ... and the linear solve | FastSlipMPC + residual | 567 | 2.84× | 1.24× | 2.72× | 5.03× |
| Rust or C++, and the linear solve | FastSlipMPC + residual | 712 | 5.34× | 1.44× | 4.84× | 11.27× |
| One linear solve first, OSQP only if a limit matters | SlipMPC + residual | 355 | 1.32× | 0.98× | 1.31× | 1.43× |
| OSQP started from the shifted plan | SlipMPC + residual | 138 | 1.10× | – | 1.10× | 1.43× |
| NumPy for the network | SlipMPC + residual | 56.8 | 1.04× | 1.04× | 1.04× | 1.04× |
| PyTorch layers without SB3 around them | SlipMPC + residual | 44.1 | 1.03× | 1.03× | 1.03× | 1.04× |
| Observation written into one array | SlipMPC + residual | 26.0 | 1.02× | 1.01× | 1.02× | 1.03× |
| Analytic Jacobian, affine system on arrays | SlipMPC + residual | 367 | 1.33× | 1.24× | 1.33× | 1.45× |
| ZOH by a short series instead of expm | SlipMPC + residual | 85.0 | 1.06× | 1.05× | 1.06× | 1.09× |
| OSQP without polishing | SlipMPC + residual | 70.2 | 1.05× | 1.04× | 1.05× | 1.05× |
| Everything but native OSQP in Rust or C++ | SlipMPC + residual | 915 | 2.67× | 1.96× | 2.62× | 2.86× |
| Network, observation, Jacobian and ZOH together | SlipMPC + residual | 535 | 1.58× | 1.40× | 1.56× | 1.85× |
| ... and the linear solve | SlipMPC + residual | 890 | 2.55× | 1.36× | 2.50× | 4.14× |
| Rust or C++, and the linear solve | SlipMPC + residual | 1,270 | 7.53× | 2.13× | 6.99× | 19.39× |

## Criteria and hypotheses

All criteria that were fixed before the run are met.

| Criterion | Limit | Found |  |
| --- | --- | --- | --- |
| The same lap in all processes, with and without marks, with both plants, SlipMPC and FastSlipMPC | every bit of the log | 756 of 756 laps | met |
| The same lap as in the Phase I baseline | all saved numbers | 32 of 32 laps without pushes | met |
| Marks make a lap longer by | 2% (stages), 6% (deep), 3% (plant) | 0.5%, 2.5%, 0.7% (largest of the four controllers) | met |
| Time in a control step that belongs to no stage | 1% | 0.004% | met |
| Median step, slowest against fastest of the five processes | 5% | 0.6% (largest of the four controllers) | met |
| Other ways to evaluate the network against SB3 | 1e-05 of the full residual | 1.2e-07 | met |

<details>
<summary>What the marks cost, in pairs of laps from the same process</summary>

| Marks | Controller | Pairs of laps | Lap longer by, median | Middle half | Median step |
| --- | --- | --- | --- | --- | --- |
| deep | FastSlipMPC | 12 | +0.64% | +0.48 to +0.98% | +0.28% |
| deep | FastSlipMPC + residual | 12 | +0.61% | +0.26 to +0.71% | +0.37% |
| deep | SlipMPC | 12 | +2.52% | +2.37 to +2.66% | +2.78% |
| deep | SlipMPC + residual | 12 | +2.42% | +2.27 to +2.49% | +2.18% |
| stages | FastSlipMPC | 60 | +0.45% | +0.05 to +0.70% | +0.33% |
| stages | FastSlipMPC + residual | 60 | +0.43% | +0.14 to +0.68% | +0.16% |
| stages | SlipMPC | 60 | +0.26% | -0.10 to +0.41% | +0.17% |
| stages | SlipMPC + residual | 60 | +0.33% | +0.06 to +0.65% | +0.22% |
| plant | FastSlipMPC | 12 | +0.70% | +0.43 to +0.92% | +0.32% |
| plant | FastSlipMPC + residual | 12 | +0.75% | +0.43 to +0.94% | +0.15% |
| plant | SlipMPC | 12 | +0.45% | -0.60 to +0.79% | -0.42% |
| plant | SlipMPC + residual | 12 | +0.68% | +0.53 to +0.86% | +0.18% |

</details>

Of the seven expectations written down before the run, three hold and four do not:

|  | Expected | Measured |  |
| --- | --- | --- | --- |
| H1 | SlipMPC spends the largest part of a typical control step, at least 40%, on linearising and discretising its 20 stages | SlipMPC 41%, SlipMPC + residual 38% | **does not hold** |
| H2 | with FastSlipMPC the largest part, at least half, is the OSQP solve | FastSlipMPC 63%, FastSlipMPC + residual 57% | holds |
| H3 | solver iterations make the tail. In the slowest 1% of the steps, OSQP accounts for at least 80% of the time above the typical step | SlipMPC 96%, SlipMPC + residual 57%, FastSlipMPC 97%, FastSlipMPC + residual 92% | **does not hold** |
| H4 | the residual (observation, network, clipping) takes less than 10% of a control step with SlipMPC and less than 20% with FastSlipMPC | SlipMPC + residual 7%, FastSlipMPC + residual 11% | holds |
| H5 | the Rust plant takes less than 2% of a control interval, the Python plant more than 20% | Rust 0.6% to 1.1%, Python 22% to 33% | holds |
| H6 | the slowest single steps come from the machine (scheduling, garbage collection), not from the algorithm. They do not come back when the lap is repeated | SlipMPC 97%, SlipMPC + residual 9%, FastSlipMPC 99%, FastSlipMPC + residual 70% | **does not hold** |
| H7 | in real time, asleep between the steps, a median step takes longer than back to back, but less than twice as long | SlipMPC + residual 4.77×, FastSlipMPC + residual 6.27× | **does not hold** |

- **H1** fails by a little. With the residual the share is 38%, still the largest part.
- **H3** fails with one controller, because of the computer. In one of the 60 laps of SlipMPC + residual other programs used more than four cores, and 72 steps took 3 to 32 ms. If every step counts with its median over the processes, OSQP accounts for 98 to 100% with every controller. That was not the rule, so the verdict stays.
- **H6** is wrong the other way round. Without the residual nearly all of the slowest steps come back in every process, because they are the long solves. With it there are fewer long solves, and most of the slowest steps of SlipMPC did come from the computer.
- **H7** underestimated how much macOS slows down a program that sleeps.

**Added after the plan was frozen** ([afterwards.py](../results/performance/afterwards.py)): how the time of an interval is spread with the Python plant, the four ways to wait, which limits matter and the exact solutions, and the statistics by the median over the processes. No criterion and no verdict depends on them.

**A mistake in the frozen program.** OSQP keeps the matrix it is given and overwrites it later. So in the replay, all settings but the first solved the first QP of each lap with a wrong matrix. That made the commands seem to differ by up to 0.006 rad. The replay was repeated with copies, and the table above is the repeated one. Mean iterations and times are the same in both, within about 2%. The old one is in [replay.csv](../results/performance/raw/replay.csv).

## Limits

- **One computer.** Another processor changes the times, and probably the shares.
- **One plan and one policy drive:** the plan of Phase I (8 m/s²) and seed 2. The other policies are only in the comparison of the networks.
- **Only laps that are finished.** When a car spins, more limits matter, and OSQP probably needs more iterations.
- **One process at a time.** Several slow each other down.
- **The computer was not idle.** Other programs used 0.3 cores in the median. 27 of the 756 laps had more than 2 cores of other work. They count all the same, as planned.
- **The linear solve was checked for its result, not for its speed.** It was solved with dense matrices, which is slow. 69 µs is an assumption.

## Repeat it

First the small Rust program that times the parts of the Rust plant, then everything. That takes about 40 minutes, and the computer should do nothing else meanwhile. The policies have to be [there](reproducing.md#get-the-policy).

```bash
PYO3_PYTHON="$PWD/.venv/bin/python" cargo build --release --manifest-path results/performance/native/Cargo.toml
```

```bash
PYTHONPATH=. uv run python results/performance/bench.py run --out runs/performance
```

What was added afterwards, about 15 minutes:

```bash
for part in real-time python-plant replay-again limits; do PYTHONPATH=. uv run python results/performance/afterwards.py $part --out runs/performance; done
```

The tables of your own run, printed only:

```bash
PYTHONPATH=. uv run python results/performance/analysis.py --raw runs/performance
```

Tables and figures of this report, from the saved raw results:

```bash
PYTHONPATH=. uv run python results/performance/analysis.py && PYTHONPATH=. uv run python results/performance/figures.py
```
