# Phase V-A: the same driving with less computing

**Answer: a lap with the recommended controller is computed 1.76 times as fast, the first control step takes 2.4 instead of 95 ms, and driving no longer needs PyTorch.** FastSlipMPC and the early wall distances change no bit. NumPy changes the last digits: one of 6,496 recorded hard cases ends differently with it, and it is a failure both times.

*Corrected on 28 December 2026 after an independent review. The conclusions are the same, and [this is what changed](#corrections-after-the-review).*

|  | Before | All three changes |  |
| --- | --- | --- | --- |
| Control step, median | 1.57 ms | 0.94 ms | 1.67× |
| 95th percentile | 1.61 ms | 0.97 ms | 1.66× |
| 99th percentile | 1.76 ms | 1.11 ms | 1.58× |
| largest | 4.91 ms | 4.24 ms | 1.16× |
| Whole control interval, median | 1.59 ms | 0.96 ms | 1.65× |
| A lap of about a minute, median | 1.72 s | 0.97 s | 1.76× |
| Simulated time per computing time | 34× | 60× | 1.75× |
| First control step of a process | 95.1 ms | 2.4 ms | 39× |
| Start of the program to its first command | 2.58 s | 1.78 s | 1.45× |
| Memory after a lap | 585 MB | 389 MB | -34% |
| Policy file | 564 kB | 91 kB | -84% |
| Installation | 1,460 MB | 818 MB | -44% |

*The recommended controller (Arm R, seed 2) with the Rust plant, one process on an Apple M4. "Before" is the code of the [performance baseline](performance_baseline.md), run again in turns with the new one. All steps and laps are those of the baseline: twelve laps with friction 1.0, with friction 0.65 and with pushes. Times of the start are those of its second measurement ([why](#the-start)).*

## What changed

Three changes, each in a commit of its own:

1. **FastSlipMPC drives unless SlipMPC is asked for.** The backend is chosen by name: `mpc_backend="reference"` in a program, `backends: {mpc: reference}` in a config, or `--mpc-backend reference`. Until now a function swapped a class in another module for the whole process. SlipMPC is as it was. The original experiment, the training and every `LapSim` without a controller still use it.
2. **The distances to the walls are computed before the first control step.** `reset` does it, or `prepare(ref)` for a program that loads a track ahead of the start. The track keeps them for all later laps, as before. Without the residual, or with a policy that does not observe walls, nothing is computed.
3. **The policy can drive without PyTorch.** The three released policies are now also NumPy files in [policies/](../policies/), written by an exporter that checks them against Stable-Baselines3 (SB3). An installation that only drives leaves PyTorch and SB3 out. **SB3 stays the default**, because NumPy changes the last digits. How to use it: [Driving without PyTorch](inference.md).

Not touched: the mathematics and parameters of the MPC, the settings of OSQP, the finite differences, the matrix exponential, the car, the training, and every frozen result. The choice of backends is explained in [architecture.md](architecture.md#backends).

## Is it the same driving?

Every variant drove the same laps as the reference, SlipMPC with SB3. Compared were all logged values of every control step (states, commands, residual) and how the run ended. Besides the twelve laps of the baseline these are 6,814 recorded runs from the final evaluation of Phase II: all 5,684 that failed there, and all 1,130 safe ones that came close (more than 0.4 m from the line, a slip angle above 0.4 rad, or less than 2 cm to a wall). Most of them are pushes. The reference itself ended every one of them as it was saved.

| Against SlipMPC and SB3 | Compared | Same to the last bit | Other ending, verdict or lap time | Largest steering difference, rad | Largest distance, m |
| --- | --- | --- | --- | --- | --- |
| 1: FastSlipMPC | 12 laps without the residual | 12 of 12 | 0 | 0 | 0 |
| 1: FastSlipMPC | 12 laps with each policy | 36 of 36 | 0 | 0 | 0 |
| 2: wall distances early | 12 laps with each policy | 36 of 36 | 0 | 0 | 0 |
| 1 + 2, what drives if nothing is chosen | 12 laps with each policy | 36 of 36 | 0 | 0 | 0 |
| 3: NumPy policy | 12 laps with each policy | 0 of 36 | 0 | 1.7e-07 | 3.1e-08 |
| 1 + 2 + 3 | 12 laps with each policy | 0 of 36 | 0 | 1.7e-07 | 3.1e-08 |
| 1: FastSlipMPC | recorded runs that failed | 5,684 of 5,684 | 0 | 0 | 0 |
| 1: FastSlipMPC | recorded runs that came close | 1,130 of 1,130 | 0 | 0 | 0 |
| 1 + 2 + 3 | recorded runs that failed | 10 of 5,417 | 1 | 2.4e-03 | 2.0e-03 |
| 1 + 2 + 3 | recorded runs that came close | 0 of 1,079 | 0 | 2.1e-02 | 3.1e-03 |
| 1, with noise in SB3's action, first run | recorded runs that failed | 2 of 5,417 | 1 | 1.4e-02 | 5.4e-03 |
| 1, with noise in SB3's action, first run | recorded runs that came close | 0 of 1,079 | 0 | 3.4e-02 | 2.6e-02 |
| 1, with noise, each run its own | recorded runs that failed | 0 of 5,417 | 1 | 3.0e-02 | 8.6e-03 |
| 1, with noise, each run its own | recorded runs that came close | 0 of 1,079 | 0 | 5.4e-04 | 3.0e-04 |

- **FastSlipMPC and the early wall distances change nothing.** Every logged number is the same, in the laps, in all recorded runs, and in the 352 laps of Phase I.
- **NumPy changes the last digits.** It rounds differently, so the network's output differs by up to 1.8e-7, where 1 is the full residual. In the 36 laps the steering then differs by at most 1.7e-7 rad and the position by 0.03 µm. Outcomes, safety verdicts, solver failures and lap times are the same.
- **In one of 6,496 recorded runs with the residual, NumPy changes the end:** a spin becomes a spin that reaches the wall. It is a failure both times. Two other runs end as before, but 10 and 50 ms earlier. No safety verdict changes, no lap time, and no run has a solver failure.
- **Any rounding does this, not only that of NumPy.** Random changes of SB3's own action by at most 6e-8 change the end of the same run. Over all runs they move the steering further than NumPy does: in 99% of them by up to 2.2e-5 rad, with NumPy by up to 7e-6 rad. The noise was driven twice, the second time with noise of its own for every run ([why](#corrections-after-the-review)). Both say the same.

### The runs that drift apart

In half of the recorded runs NumPy changes no steering command by more than 2.2e-8 rad, and in 99% none by more than 7e-6 rad. Each run was compared with that of SB3 in seven ways, each by itself. Times count as different if they are more than 5 ms apart, half a step of the simulation:

| Recorded runs that differ from SB3 in | FastSlipMPC, of 6,814 | with NumPy, of 6,496 | with noise, first run, of 6,496 | with noise, each run its own, of 6,496 |
| --- | --- | --- | --- | --- |
| Outcome, or kind of failure | 0 | 1 | 1 | 1 |
| Safety verdict | 0 | 0 | 0 | 0 |
| Solver failures | 0 | 0 | 0 | 0 |
| Number of control steps | 0 | 2 | 1 | 1 |
| Time at the end | 0 | 3 | 2 | 1 |
| Lap time | 0 | 0 | 0 | 0 |
| A steering command, by more than 1e-04 rad | 0 | 9 | 14 | 19 |
| **At least one of them** | **0** | **11** | **16** | **20** |

These are the eleven that NumPy changes. They were driven again and followed step by step, to see where a rounding error becomes a larger difference:

| Recorded run | Track | Policy | End with SB3 | with NumPy | Largest steering difference, rad | the same with noise of its own | Largest distance, m | Largest slip angle, rad | Set apart by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2-pushes-11469 | YasMarina, reverse | 2 | safe, 6.00 s | safe, 5.95 s | 2.1e-02 | 1.1e-05 | 3.1e-03 | 0.46 | – |
| L2-pushes-11180 | YasMarina, reverse | 2 | over 0.5 m off the line, 6.00 s | the same | 2.4e-03 | 4.8e-04 | 2.0e-03 | 0.79 | – |
| L2-pushes-10927 | YasMarina, reverse | 0 | spin, 3.29 s | the same | 1.3e-03 | 1.3e-03 | 2.9e-04 | 1.05 | steering stop, 2.64 s |
| L2-pushes-1941 | Montreal, reverse | 2 | safe, 5.30 s | the same | 5.1e-04 | 5.4e-04 | 1.7e-04 | 0.45 | OSQP, 3.35 s |
| L2-pushes-8180 | Nuerburgring, reverse | 2 | spin, 3.99 s | the same | 4.5e-04 | 4.5e-04 | 1.9e-03 | 1.01 | OSQP, 2.30 s |
| L2-pushes-7654 | Nuerburgring, reverse | 2 | over 0.5 m off the line, 5.50 s | the same | 4.3e-04 | 8.1e-04 | 1.7e-04 | 0.51 | – |
| L0-pushes-868 | Shanghai | 0 | over 0.5 m off the line, 6.00 s | the same | 3.0e-04 | 3.3e-04 | 7.2e-05 | 0.70 | – |
| L2-pushes-8924 | SaoPaulo, reverse | 2 | safe, 4.90 s | the same | 1.5e-04 | 3.3e-04 | 2.1e-05 | 0.48 | – |
| L2-pushes-5702 | Melbourne, reverse | 1 | spin, 2.77 s | the same | 1.3e-04 | 1.3e-04 | 3.1e-04 | 1.01 | OSQP, 2.30 s |
| L2-pushes-9950 | Sepang, reverse | 1 | spin, 4.60 s | spin, 4.59 s | 1.0e-07 | 4.1e-07 | 7.7e-04 | 1.00 | steering stop, 4.24 s |
| L2-pushes-7876 | Nuerburgring, reverse | 0 | spin, 3.38 s | wall, 3.97 s | 1.8e-08 | 7.1e-08 | 3.4e-04 | 1.00 | steering stop, 2.89 s |

All eleven cars slide after a push, with slip angles of 0.45 rad and more. The last column says what set the two runs apart at once, if anything did before their slip angles were 1e-5 rad apart.

- **Three were set apart by the steering stop.** The MPC steers as far as the car can, 0.4189 rad, with SB3 and with NumPy. The servo turns the wheel so that it reaches the stop just at the end of a 10 ms step. The simulation computes such a step in four stages, and a wheel at the stop turns no further. Rounding decides whether the wheel counts as being there in the last stage. If it does, the step ends a sixth short: by 0.0038 rad in L2-pushes-9950, by 0.0006 rad in L2-pushes-7876.
- **L2-pushes-9950 ends 10 ms earlier.** A slip angle above 1 rad ends a run as a spin. 0.35 s after the steering stop, the car with NumPy gets there one step of the simulation sooner. The first version of this report missed this run.
- **L2-pushes-7876 is the run with another end.** With SB3 its slip angle reaches 1.0001 rad, a spin. With NumPy it turns back at 0.9994 rad, and the car slides on into the wall.
- **Three were set apart by OSQP.** It stops as soon as its solution is good enough. In one control step, two almost equal problems got solutions that are up to 5.6e-5 rad apart. The exact ones are at most 1.4e-7 rad apart.
- **In the other five nothing stands out.** While the car slides, the difference grows by 27 to 37% per control step, on average over half a second.
- **L2-pushes-11469 has the largest difference** because of a later step. Progress along the racing line is counted from the nearest of its points, which are 10 cm apart. In that step the car is equally far from two of them, to within 0.03 mm, and the two runs take different ones. The MPC then gets the line from another point on and steers 0.02 rad differently. The cars are never more than 3.1 mm apart, and both runs are safe.

None of this is special to NumPy. Each of these steps turns any small difference into a larger one. With the noise of its own for every run, five of the six runs were set apart by the same step.

### NumPy against SB3, action by action

| Policy | SB3, µs: median / p99 | NumPy |  | Load again, ms: SB3 | NumPy | Observations | Largest difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 49.2 / 52.4 | 5.3 / 5.8 | 9× | 3.4 | 0.30 | 13,332 | 1.2e-07 |
| 1 | 49.8 / 53.6 | 5.3 / 5.6 | 9× | 3.4 | 0.30 | 13,343 | 1.0e-07 |
| 2 | 50.0 / 53.5 | 5.4 / 5.8 | 9× | 3.4 | 0.29 | 13,334 | 1.2e-07 |

The limit was 1e-5. Both outputs were compared, also the acceleration that the recommended controller does not use. Another 864,151 observations come from the recorded runs and 40,009 from the twelve laps while SB3 drove. There the largest differences were 1.2e-7 (steering) and 1.8e-7 (acceleration).

## How fast is a lap?

| Rust plant, µs | Step, median | mean | p95 | p99 | largest | p99 that comes back | Interval, median | p99 | Lap, median | Real time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| before | **1,574** | 1,448 | 1,608 | 1,760 | 4,912 | 1,745 | 1,591 | 1,777 | 1.72 s | 34× |
| same parts, new code | **1,573** | 1,447 | 1,608 | 1,751 | 4,884 | 1,742 | 1,589 | 1,768 | 1.72 s | 34× |
| 1: FastSlipMPC | **1,002** | 871 | 1,027 | 1,178 | 4,303 | 1,166 | 1,019 | 1,196 | 1.04 s | 56× |
| 3: NumPy policy | **1,515** | 1,390 | 1,551 | 1,698 | 4,842 | 1,688 | 1,535 | 1,719 | 1.66 s | 35× |
| 1 + 2 + 3 | **945** | 813 | 969 | 1,112 | 4,238 | 1,106 | 964 | 1,133 | 0.97 s | 60× |
| SlipMPC without the residual, before | **1,458** | 1,349 | 1,497 | 2,124 | 21,754 | 2,119 | 1,475 | 2,142 | 1.60 s | 36× |
| FastSlipMPC without the residual | **890** | 772 | 915 | 1,545 | 21,182 | 1,540 | 906 | 1,563 | 0.90 s | 63× |

*"p99 that comes back": the 99th percentile when every step counts with its median over the five processes. That is the program without the interruptions by the computer.*

|  | against | Laps | single laps | single rounds | Step, median | p95 | p99 | p99 that comes back |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| same parts, new code | before | **1.00×** | 1.00 to 1.00 | 1.00 to 1.00 | 1.00× | 1.00× | 1.01× | 1.00× |
| 1: FastSlipMPC | same parts, new code | **1.65×** | 1.62 to 1.68 | 1.64 to 1.65 | 1.57× | 1.57× | 1.49× | 1.49× |
| 3: NumPy policy | same parts, new code | **1.04×** | 1.03 to 1.04 | 1.03 to 1.04 | 1.04× | 1.04× | 1.03× | 1.03× |
| 1 + 2 + 3 | 1: FastSlipMPC | **1.07×** | 1.06 to 1.07 | 1.06 to 1.07 | 1.06× | 1.06× | 1.06× | 1.05× |
| 1 + 2 + 3 | before | **1.76×** | 1.72 to 1.80 | 1.76 to 1.76 | 1.67× | 1.66× | 1.58× | 1.58× |
| FastSlipMPC without the residual | SlipMPC without the residual, before | **1.73×** | 1.66 to 1.79 | 1.72 to 1.73 | 1.64× | 1.64× | 1.37× | 1.38× |

- **FastSlipMPC gives most of it.** It works on arrays where SlipMPC loops in Python. Linearising and discretising takes 144 instead of 596 µs per step, building the QP 37 instead of 130 µs.
- **NumPy saves 56 µs per step.** Alone that is 1.04 times, on top of FastSlipMPC 1.07 times, because the rest takes less time there.
- **The wall distances change no lap time.** They move about 0.1 s of computing to an earlier place, see [below](#the-start).
- **Choosing a backend costs nothing that can be measured.** The new code with the old parts is as fast as the old code, to within 0.1%.
- **Slow steps gain less than typical ones.** There OSQP takes most of the time, and nothing about it has changed. The largest steps without the residual, 22 and 21 ms, are the same step of the same lap. OSQP needs 3,150 iterations there, as counted in the baseline.

<details>
<summary>By kind of lap, and with the Python plant</summary>

| Control step, µs | Laps | median | p95 | p99 | largest | Lap, median |
| --- | --- | --- | --- | --- | --- | --- |
| before | friction 1.0 | 1,576 | 1,606 | 1,621 | 3,658 | 1.70 s |
| before | friction 0.65 | 1,576 | 1,605 | 1,618 | 2,356 | 1.70 s |
| before | pushes, friction 0.8 and 1.0 | 1,429 | 1,619 | 2,252 | 4,912 | 1.75 s |
| 1: FastSlipMPC | friction 1.0 | 1,003 | 1,025 | 1,038 | 3,146 | 1.02 s |
| 1: FastSlipMPC | friction 0.65 | 1,003 | 1,024 | 1,036 | 1,658 | 1.03 s |
| 1: FastSlipMPC | pushes, friction 0.8 and 1.0 | 846 | 1,038 | 1,668 | 4,303 | 1.07 s |
| 1 + 2 + 3 | friction 1.0 | 946 | 967 | 980 | 1,290 | 0.96 s |
| 1 + 2 + 3 | friction 0.65 | 946 | 966 | 978 | 1,305 | 0.96 s |
| 1 + 2 + 3 | pushes, friction 0.8 and 1.0 | 788 | 976 | 1,611 | 4,238 | 1.01 s |

| The four laps driven with both, µs | Rust plant: step | interval | Python plant: step | interval | Mean lap, Rust | Python |
| --- | --- | --- | --- | --- | --- | --- |
| before | 1,571 | 1,588 | 1,579 | 1,978 | 1.64 s | 2.09 s |
| 1 + 2 + 3 | 943 | 962 | 949 | 1,341 | 0.94 s | 1.37 s |
|  |  |  |  |  |  | **1.52×** |

</details>

## The start

![From the start of the program to the end of the first control interval](assets/phase5a/start.png)

| ms, median of 10 processes | Ready to drive | of it, wall distances | First step | second | median step | First command | End of the first interval | End of the lap | Memory, MB | resident, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| before | 2,489 | 0 | **95.1** | 1.5 | 1.59 | 2,585 | 2,585 | 4,390 | 585 | 705 |
| same parts, new code | 2,479 | 0 | **95.1** | 1.5 | 1.58 | 2,575 | 2,575 | 4,378 | 585 | 704 |
| 1: FastSlipMPC | 2,483 | 0 | **94.6** | 0.9 | 1.01 | 2,578 | 2,578 | 3,683 | 585 | 705 |
| 2: wall distances early | 2,570 | 92.8 | **3.0** | 1.4 | 1.58 | 2,573 | 2,573 | 4,376 | 585 | 705 |
| 3: NumPy policy | 1,697 | 0 | **95.6** | 1.4 | 1.52 | 1,793 | 1,793 | 3,525 | 388 | 471 |
| 1 + 2, what drives if nothing is chosen | 2,576 | 92.8 | **2.7** | 0.8 | 1.01 | 2,578 | 2,579 | 3,689 | 585 | 704 |
| 1 + 2 + 3 | 1,779 | 106 | **2.4** | 0.7 | 0.95 | 1,781 | 1,782 | 2,823 | 389 | 471 |
| 1 + 2 + 3, light installation | 1,782 | 106 | **2.4** | 0.7 | 0.95 | 1,784 | 1,784 | 2,820 | 390 | 472 |

- **The first control step takes 2.4 to 3.0 ms instead of 95 ms.** The first command does not come sooner from that, because `reset` now does the same work before it. A program that loads its track ahead of the start can do it then.
- **NumPy brings the first command 0.8 s forward.** Importing PyTorch and SB3 took 0.43 s, and loading the policy 0.39 s, which is now 1 ms. The program also needs a third less memory.
- **The light installation starts as fast as the full one** with the same parts. What it saves is disk space and download.
- **The very first start after an installation takes 6.9 instead of 9.7 s** (measured with empty caches). Most of what remains is compiling, above all 4.3 s for the simulation, which Numba compiles once.

**This part was measured twice.** In the timed run a setting of the shell told Python not to keep compiled files (`PYTHONDONTWRITEBYTECODE=1`). The new light installation had none, so it compiled everything again at every start and looked a second slower than the full one. The old code and the changed files were affected a little. The second run differs only in that this variable is not set. The other starts then differ by less than 1%, except the very first ones: they take 4 and 8% longer, because Python now also writes its files. No verdict changes.

<details>
<summary>Every step of a start, the first measurement next to the second, and how long the wall distances take</summary>

| ms, median | before | 1 + 2 + 3 | 1 + 2 + 3, light | before, first start ever | 1 + 2 + 3, light, first start ever |
| --- | --- | --- | --- | --- | --- |
| Interpreter | 40.0 | 36.4 | 36.2 | 43.8 | 41.7 |
| Import numpy | 33.8 | 32.3 | 33.1 | 159 | 157 |
| Import scipy | 69.0 | 68.4 | 68.5 | 315 | 316 |
| Import pilot | 514 | 513 | 515 | 1,514 | 1,509 |
| Config | 2.86 | 2.86 | 2.86 | 2.91 | 2.96 |
| Track | 498 | 496 | 494 | 509 | 510 |
| Import torch | 424 | – | – | 1,137 | – |
| Import SB3 | 7.18 | – | – | 44.5 | – |
| Controller | 393 | 1.31 | 1.26 | 1,591 | 3.99 |
| Wall distances | – | 106 | 106 | – | 91.5 |
| Simulation | 509 | 526 | 525 | 4,288 | 4,279 |
| First interval | 95.2 | 2.54 | 2.52 | 95.2 | 2.48 |
| Second interval | 1.60 | 0.749 | 0.760 | 1.61 | 0.755 |
| Rest of the lap | 1,806 | 1,040 | 1,037 | 1,799 | 1,040 |
| **Start to first command** | **2,585** | **1,781** | **1,784** | **9,686** | **6,918** |
| **Start to end of the lap** | **4,390** | **2,823** | **2,820** | **11,488** | **7,958** |

|  | First command, ms: timed run | second run | First step, ms: timed run | second run | Memory, MB: timed run | second run |
| --- | --- | --- | --- | --- | --- | --- |
| before | 2,607 | 2,585 | 95.0 | 95.1 | 585 | 585 |
| same parts, new code | 2,595 | 2,575 | 95.4 | 95.1 | 586 | 585 |
| 1: FastSlipMPC | 2,590 | 2,578 | 94.3 | 94.6 | 585 | 585 |
| 2: wall distances early | 2,597 | 2,573 | 3.1 | 3.0 | 586 | 585 |
| 3: NumPy policy | 1,800 | 1,793 | 95.2 | 95.6 | 389 | 388 |
| 1 + 2, what drives if nothing is chosen | 2,592 | 2,578 | 2.7 | 2.7 | 585 | 585 |
| 1 + 2 + 3 | 1,793 | 1,781 | 2.4 | 2.4 | 389 | 389 |
| 1 + 2 + 3, light installation | 2,832 | 1,784 | 2.4 | 2.4 | 406 | 390 |

| ms, median of 5 | Load the track | Wall distances, new track | again | Reset of the controller |
| --- | --- | --- | --- | --- |
| Austin | 479 | 90.1 | 0.002 | 0.13 |
| Catalunya | 474 | 91.5 | 0.002 | 0.12 |
| Silverstone | 504 | 97.9 | 0.002 | 0.13 |
| Spielberg | 425 | 94.5 | 0.003 | 0.12 |

</details>

## Installation

|  | Full | Light | NumPy only |
| --- | --- | --- | --- |
| Installed, Mac (measured) | 1,460 MB | 818 MB | 23 MB |
| Packages | 54 | 47 | 1 |
| Download, Mac (added up from uv.lock) | 398 MB | 250 MB | – |
| Download, Linux x86-64 (added up from uv.lock) | 2,690 MB | 350 MB | – |

Compiled Python files are not counted. The light installation leaves out PyTorch, SB3 and five packages that only they need. The download shrinks most on Linux, where the PyTorch of this project brings the CUDA libraries with it. "NumPy only" is for a program that evaluates the network and nothing else: it needs [pilot/policy.py](../pilot/policy.py), pilot/checkpoints.py and one file of 91 kB.

## What takes the time now

![Mean computing time per control interval](assets/phase5a/interval.png)

| Mean per control interval, µs (share) | before | 1: FastSlipMPC | 1 + 2 + 3 |
| --- | --- | --- | --- |
| **Control interval** | 1,479 (100%) | 893 (100%) | 837 (100%) |
| **Control step** | 1,460 (99%) | 874 (98%) | 816 (97%) |
| Linearise and discretise 20 stages | 596 (40%) | 144 (16%) | 143 (17%) |
| Build the QP | 130 (9%) | 37.0 (4%) | 36.5 (4%) |
| OSQP: solve | 450 (30%) | 448 (50%) | 448 (54%) |
| OSQP: update | 94.2 (6%) | 65.7 (7%) | 65.4 (8%) |
| Delay compensation | 46.6 (3%) | 46.4 (5%) | 44.9 (5%) |
| Rest of the MPC | 29.0 (2%) | 21.2 (2%) | 20.6 (2%) |
| Residual: observation | 44.2 (3%) | 43.2 (5%) | 42.9 (5%) |
| Residual: network | 62.5 (4%) | 61.5 (7%) | 6.72 (0.8%) |
| Residual: clip, scale, add | 5.09 (0.3%) | 4.98 (0.6%) | 5.89 (0.7%) |
| Rest of the control step | 2.43 (0.2%) | 2.28 (0.3%) | 2.22 (0.3%) |
| Plant, in Rust | 8.53 (0.6%) | 8.45 (0.9%) | 9.43 (1%) |
| Simulation loop, log | 10.4 (0.7%) | 10.4 (1%) | 11.7 (1%) |

|  | Typical step, µs | Slowest 1%, µs | OSQP's share of the difference | Iterations, typical | Iterations, slowest 1% |
| --- | --- | --- | --- | --- | --- |
| before | 1,556 | 2,214 | 99% | 70 | 170 |
| 1: FastSlipMPC | 976 | 1,631 | 99% | 70 | 170 |
| 1 + 2 + 3 | 920 | 1,574 | 100% | 70 | 170 |

- **OSQP now takes 61% of the computing time,** 513 of 837 µs per control interval. Before it was 37%. Its time has hardly changed: solving takes 448 instead of 450 µs.
- **Slow steps are slow because of OSQP alone.** In the slowest 1% it needs 170 iterations instead of 70, and that explains 99% and more of the extra time.
- **Then come linearising and discretising** (17%), the delay compensation, the observation of the residual and the matrices of the QP (4 to 5% each). The network is below 1%, plant and simulation loop together at 2.5%.

These are measured shares. This report proposes no further optimisation.

**In real time** a program sleeps between the control steps, and macOS then runs it on slower cores ([baseline](performance_baseline.md)):

| One lap, µs | Back to back: median | p99 | In real time: median | p99 | largest |
| --- | --- | --- | --- | --- | --- |
| before | 1,406 | 1,923 | 6,149 | 10,100 | 14,777 |
| 1 + 2 + 3 | 771 | 1,287 | 4,444 | 6,932 | 11,105 |

A step takes four to six times as long as back to back, before and after. The new code stays the faster one, and its largest step took 11 of the 50 ms. But this is one lap in two processes per variant, and those differ by up to 35%. It is no exact comparison.

## Criteria and expectations

Both were committed before anything was implemented ([configs/phase5a.yaml](../configs/phase5a.yaml)).

| Criterion | Limit | Found |  |
| --- | --- | --- | --- |
| FastSlipMPC against SlipMPC: laps and runs that are not the same to the last bit | 0 | 0 of 48 laps, 0 of 6,814 recorded runs, 0 of the 352 laps of Phase I | met |
| Wall distances early: distances and laps that are not the same to the last bit | 0 | 0 of 32 tracks and lines, 0 of 72 laps | met |
| Largest difference between an action of NumPy and of SB3 | 1e-05 | 1.8e-07 in 944,169 comparisons | met |
| NumPy: laps with another outcome, verdict, number of solver failures or lap time | 0 of 36 | 0 with SlipMPC, 0 with FastSlipMPC | met |
| NumPy: recorded runs with another outcome or safety verdict | 0.1% | 1 of 6,496 (0.02%) | met |
| The new code with the old parts takes longer than the old code by | 2% | -0.1% (median step), +0.1% (laps) | met |
| First control step of a process with the wall distances early | 10 ms | 2.4 to 3.1 ms; second run 2.4 to 3.0 ms | met |
| Median step, slowest against fastest process of a variant | 5% | 0.6% back to back, 35% in real time | met back to back, **not met** in real time |

|  | Expected | Measured |  |
| --- | --- | --- | --- |
| H1 | FastSlipMPC alone makes the laps with the residual 1.5 to 1.8 times as fast. The baseline measured 1.65 | 1.65 times | holds |
| H2 | NumPy on top of it makes them 1.03 to 1.10 times as fast. The baseline projected 1.07 | 1.07 times | holds |
| H3 | all changes together make them at least 1.7 times as fast as the old code | 1.76 times | holds |
| H4 | with the wall distances prepared, the first control step of a process takes less than 5 ms instead of about 95 ms, but the first command does not come earlier. The time from the start of the process to the end of the first control interval changes by less than 3% | 3.1 instead of 95.4 ms, end of the first interval +0.08%. Second run: 3.0 instead of 95.1 ms, end of the first interval -0.05% | holds |
| H5 | NumPy alone shortens that time by at least 25% and the memory of the process by at least 30% | time -31%, memory -34%. Second run: time -30%, memory -34% | holds |
| H6 | the light installation needs at most 60% of the disk space of the full one | 56% | holds |
| H7 | with NumPy no recorded run ends with another outcome or safety verdict. In Phase III, noise of this size changed none of 116 failures | 1 of 6,496 | **does not hold** |
| H8 | all changes together make the slow steps shorter too, the 99th percentile at least 1.3 times | 1.58 times | holds |

**The limit for the processes** was taken from the baseline, where it applied to laps driven back to back. There it holds. In real time it does not, so those times are unstable and are used for nothing but the paragraph above.

**H7 was wrong.** No recorded run was expected to end differently, because noise of this size had changed none of 116 failures in Phase III. Among 6,496 runs there is one.

**What changed after the plan was committed.** Before the timed run: the marks of the baseline are used in one part only, and more variants drive the twelve untimed laps. One error message was reworded between the comparison and the timed run. After the timed run: the runs that drift apart were looked at, and the starts were measured a second time. After the review: the noise was driven again, and the look at the runs that drift apart was corrected and extended ([corrections](#corrections-after-the-review)).

## Corrections after the review

An independent review of the first version found three mistakes. A fourth turned up while they were being corrected. **None of them changes the verdict on a criterion or an expectation, or a measured time.** What changes is the explanation of the runs that drift apart, and the numbers of the noise.

| What was wrong | What it affected | Now |
| --- | --- | --- |
| **A replaced policy file was not noticed.** Loaded policies were kept by the name of their file. Another file under the same name was neither used nor checked, not even a damaged one | no result of this report. Its programs get every policy from `checkpoints.find`, which compares the SHA-256 of the file each time | the content of the file is compared whenever a controller is made, and never while it drives |
| **The noise was not the same in both programs.** The comparison gave a whole group of runs the noise of its first run. The closer look gave each run its own | eight of the ten runs in the closer look had other noise than in the comparison. This report took its numbers from the comparison | the seed comes from the name of the run. All 6,496 runs were driven again with it, and the closer look repeats the noise of both comparisons |
| **A run was missed.** The closer look asked for the number of control steps, but not for the time at the end | L2-pushes-9950 was missing | seven things are asked, each by itself |
| **"OSQP is not the reason" was wrong.** Only the step with the largest difference had been looked at, and there OSQP was exact | the explanation of the ten runs | the step is looked for at which the runs part. In three of eleven it was OSQP |

The plan for this was committed before the noise was driven again ([configs/phase5a_review.yaml](../configs/phase5a_review.yaml)). The three checks have to come out as 0, E1 to E4 are expectations:

|  | Expected | Measured |  |
| --- | --- | --- | --- |
| Runs looked at again that are not those of the comparisons | 0 | 0 of 44 | met |
| Runs that come out differently when driven alone, in another order | 0 | 0 of 260 | met |
| Runs without noise that are not those of the first run | 0 | 0 of 6,496 | met |
| E1 | noise changes the outcome, the kind of failure or the verdict of at most 6 of the 6,496 runs (0.1%, the limit for NumPy). First comparison 1, NumPy 1 | 1 | holds |
| E2 | noise changes a steering command by more than 1e-4 rad in 5 to 30 runs. First comparison 14, NumPy 9 | 19 | holds |
| E3 | the 99th percentile of the largest steering difference is between 1e-5 and 5e-5 rad. First comparison 2.2e-5, NumPy 6.7e-6 | 2.2e-05 rad | holds |
| E4 | no criterion and no hypothesis of the phase changes its verdict. None of them uses the noise | none changes | holds |

**The corrected noise says the same as the first.** It changes the end of one run, the same one as before and as with NumPy. It changes a steering command by more than 1e-4 rad in 19 runs (first run 14, NumPy 9). In 99% of the runs it moves the steering by up to 2.2e-5 rad, as before, and NumPy by up to 7e-6 rad.

**What stays.** The plan of the phase, its programs and all raw results are as they were. The new results are [files of their own](../results/phase5a/README.md#corrected-after-the-review), and the old noise is still in the tables above. The times were measured before the policy files were compared by content. That adds one reading of the file per controller, about 0.04 ms with a NumPy file and 0.2 ms with one of SB3. A control step runs the same code as before, and a test makes sure that a lap neither reads nor compares the file. The twelve laps with all three changes were timed once more, in turns with the code from before the correction and with three processes each. They took the same time per control step to within 0.3%, in the median and in the 99th percentile. These times were not saved.

## For the game

apex-rc was not touched. It makes its controllers with `make_controller`, `checkpoints.find` and `reset`, and these work as before. Once it takes over this version of the code:

- changes 1 and 2 are there without a change in the game,
- while loading a track it can call `prepare(ref)`, so that `reset` has nothing left to compute,
- `find(seed, backend="numpy")` gives it the policy without PyTorch, which can then leave its dependencies. Its recorded checks have to be made again, because the last digits change.

## Limits

- **One computer.** All times are from one Apple M4. Whole laps and the recorded runs were compared on Apple Silicon only. On Linux, the automatic checks compare FastSlipMPC with SlipMPC in six drives of 6 to 12 seconds. These were the same to the last bit too, but the checks accept up to 1e-6 there, because another computer may round differently.
- **The recorded runs are not a sample of normal driving.** They were picked because they failed or came close. One changed end in 6,496 says how sensitive these cases are, not how often it happens in normal laps.
- **The console and the studies still evaluate the policy with SB3.** Only `pilot.demo`, `pilot.compare` and programs that ask for it use NumPy.
- **Programs of finished studies stop on this code, or print a warning.** Those of Phase II and Phase IV compare their frozen files by SHA-256 and notice that `pilot/control.py`, `pilot/fastmpc.py`, `pilot/residual_env.py`, `pilot/checkpoints.py` and `uv.lock` have changed. Their results are untouched, and they still run on [the code they were frozen with](reproducing.md#repeat-the-final-evaluation-of-phase-ii).

## Repeat it

The comparisons, about 40 minutes with 8 processes. The SB3 policies have to be [there](reproducing.md#get-the-policy):

```bash
PYTHONPATH=. uv run python results/phase5a/same.py --out runs/phase5a
```

After it, the control with noise once more, each run with noise of its own (about 18 minutes), and the closer look at the runs that drift apart (about half a minute):

```bash
PYTHONPATH=. uv run python results/phase5a/noise.py --out runs/phase5a
```

```bash
PYTHONPATH=. uv run python results/phase5a/afterwards.py --out runs/phase5a
```

The times need the old code and an installation without PyTorch next to this one. Then about 32 minutes, in which the computer should do nothing else:

```bash
git worktree add ../racing-before f3f9e54
```

```bash
UV_PROJECT_ENVIRONMENT=../racing-light uv sync --no-group train
```

```bash
PYTHONPATH=. uv run python results/phase5a/measure.py run --before ../racing-before --light ../racing-light --out runs/phase5a
```

The starts alone take about 9 minutes, with `--parts cold light first_ever`. In a shell with `PYTHONDONTWRITEBYTECODE` set they say something else ([why](#the-start)).

The tables of your own run, printed only:

```bash
PYTHONPATH=. uv run python results/phase5a/analysis.py --raw runs/phase5a
```

Tables and figures of this report, from the [saved raw results](../results/phase5a/README.md):

```bash
PYTHONPATH=. uv run python results/phase5a/analysis.py && PYTHONPATH=. uv run python results/phase5a/figures.py
```
