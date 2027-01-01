# Phase V-C: programs and data

The report is [docs/phase5c.md](../../docs/phase5c.md). The plan has two parts, both committed before anything was implemented: [the mathematics](../../docs/phase5c_plan.md), and [criteria and expectations](../../configs/phase5c.yaml). How to repeat it is at the end of the report.

| Program | |
| --- | --- |
| [prototypes.py](prototypes.py), [ways.py](ways.py) | what every way costs, on real linearisation points. The ways that did not become a backend are in ways.py |
| [accuracy.py](accuracy.py) | every way against 60 digits: single stages, the delay, whole horizons. Shares no code with `pilot/dynamics.py` |
| [derivatives.py](derivatives.py) | the block S in driving, and where the error of today's matrices comes from. Added after the accuracy was known |
| [problems.py](problems.py) | the same control problems with both dynamics, offline, solved exactly and by the solvers |
| [driving.py](driving.py) | the twelve laps, the 352 laps of Phase I and the 6,814 recorded hard cases with C, S, F and the control H. Not timed |
| [afterwards.py](afterwards.py) | every hard case that ends differently, driven again and followed step by step, also with every QP solved exactly. With `--far` those that end alike but were far apart. This part was added after the driving was known |
| [timing.py](timing.py) | all timed measurements, one fresh process after the other. `notes`: what the solvers do in every step of the same runs, not timed |
| [labels.py](labels.py) | who drove a recorded hard case, and the correction of this label in the saved files. Added after the review |
| [points.py](points.py), [backends.py](backends.py) | real inputs of the dynamics; the controllers that are compared, and the control H |
| [analysis.py](analysis.py), [figures.py](figures.py) | tables and figures from the raw data, criteria, expectations, recommendations. The tables `drift` and `twice` were added after the timing |

Laps, pushes, marks, comparisons and statistics come from the programs of the [performance baseline](../performance/README.md), [Phase V-A](../phase5a/README.md) and [Phase V-B](../phase5b/README.md), unchanged. The programs that measured times were committed before the timed run, and so was analysis.py with its rules. Their SHA-256 are in `raw/machine.json`, and a test compares them. One of them was changed later: timing.py now sets the right label for the hard cases, after a measuring process has ended. The version that was timed is in [as_timed/timing.py](as_timed/timing.py), with the hash of machine.json.

## raw/

**Times in `steps`, `stages` and `hard_steps` are ticks of the clock: 24 ticks are 1 µs.** Everywhere else the unit is in the name of the column.

| File | One row is |
| --- | --- |
| prototypes.csv, prototypes_matrices.csv | a way and a round: µs per call. The size of the matrices in this sample |
| accuracy_points.csv.xz | a way at a point: `entry`, the largest error of Φ, Γ, w divided by max(1, its size), with its row and column; `in_speed`, the same in the column of the speed only; `elsewhere`, without that column and w; `delay`, of the state after the delay |
| accuracy_horizon.csv | a way and a recorded control step: the error of the state after 1, 10 and 20 stages, and the largest |
| accuracy_range.csv | a quantile of all recorded linearisation points |
| block.csv, derivatives.csv | the block S in three groups of runs. Today's error with one derivative after the other made exact |
| problems.csv.xz | a control step, solved with the dynamics of C and of S: largest differences of the matrices and of the exact commands, what the attempt said, iterations, `inexact`: OSQP's steering command against the exact one |
| driving_laps.csv, driving_phase1.csv, driving_recorded.csv.xz | a run with one backend: how it ended, the largest differences from C, accepted attempts, iterations |
| differences.csv, deviations.csv | a hard case that ends differently, with each backend and with exact solutions. The same for those that end alike, but were more than 1 mm or 1e-4 rad apart |
| notes.csv.xz, notes_runs.csv | a control step of the timed runs: accepted or not, iterations, polished. The digest of each run, to show that these are the same runs |
| laps.csv, steps.csv.xz | a timed lap, and a control step of it: `act` the whole step, `solve` the solver, `interval` until the next control instant (-1 for the last one) |
| laps_disturbed.csv | the timed laps of the first run. Other programs kept about six cores busy during its first seven minutes, so all laps were measured again, and nothing but the table `twice` uses these. `step_median_us`: the median step of the lap |
| stages.csv.xz | a control step in laps with marks: time per stage, and what OSQP reports |
| hard.csv, hard_steps.csv.xz | a timed hard case, and a control step of it |
| cold.csv | a step of a start: time, and memory after it |
| label_migration.json | the correction of the column `residual` in hard, hard_steps, notes and notes_runs: which 15 cases, how many rows, SHA-256 of the text before and after. With `none` turned back into `numpy` for these cases the files are the original ones |
| machine.json | computer, versions, threads, SHA-256 of the programs, once for the whole run and once for the repeated laps |

| Column | |
| --- | --- |
| backend | C `equality`, S `structured`, F `structured-fused`, H: C with finite differences of 5e-7 instead of 1e-6, the control |
| way | see "What was tried" in the report |
| code | what the attempt without limits said: 0 accepted, 1 not finite, 2 dynamics, 3 gradient, 4 a limit matters or almost, -1 not asked |
| residual, by | who evaluates the policy: `none` is the MPC alone. In the hard cases it is the controller that the case was recorded with: 326 of the 341 timed ones have the residual, 15 do not |
| polished | 1: OSQP's polishing succeeded, -1: it failed, 0: OSQP was not asked |
| solve | the attempt and OSQP. **For F the whole compiled call**, with the delay and the matrices. No table compares it between backends |
| `..._off` | largest difference from C at the same control step: steering [rad], acceleration [m/s²], speed [m/s], distance from the line and position [m]. `end_t_off`: difference of the time at the end [s] |
| same_bits, bits_of_s | every number of the log, but for the computing times, is that of C, or of S |
| `first_...` | in differences.csv and deviations.csv: the first step in which the commands of the two runs are further apart than the exact solutions of their problems |
| `stop_...` | there too: the first step in which the wheels are at least 100 times further apart than any two commands before were. `stop_command`: how far the command was from the steering stop |

The recorded linearisation points themselves (accuracy_recorded.npz, 88 MB) are not kept in the repository. `accuracy.py record` makes them again.
