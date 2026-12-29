# Phase V-B: programs and data

The report is [docs/phase5b.md](../../docs/phase5b.md). The plan has two parts, both committed before anything was implemented: [the mathematics](../../docs/phase5b_plan.md), and [criteria and expectations](../../configs/phase5b.yaml). How to repeat it is at the end of the report.

| Program | |
| --- | --- |
| [replay.py](replay.py) | the same QPs, offline. `choose`: what the plan left open. `gains`: how much room to a limit the checks have to ask for. `replay`: every QP solved by all four and exactly |
| [ways.py](ways.py) | four other ways to compute the attempt without limits, for the choice |
| [driving.py](driving.py) | the twelve laps, the 352 laps of Phase I and the 6,814 recorded hard cases with all four. Not timed |
| [afterwards.py](afterwards.py) | every hard case that ends differently, driven again and followed step by step, also with every QP solved exactly |
| [deviations.py](deviations.py) | hard cases that end alike but were more than 3 cm apart: which part of the solver the distance comes from. Added for the review |
| [timing.py](timing.py) | all timed measurements, one fresh process after the other. `notes`: what the solvers do in every step of the same runs, not timed |
| [start.py](start.py) | one start in a fresh process, up to the end of a lap. Called by timing.py |
| [backends.py](backends.py) | makes the controllers that are compared |
| [analysis.py](analysis.py), [figures.py](figures.py) | tables and figures from the raw data, criteria, expectations, recommendations |

Laps, pushes, marks, comparisons and statistics come from the programs of the [performance baseline](../performance/README.md) and of [Phase V-A](../phase5a/README.md), unchanged. The programs were committed before the timed run. Their SHA-256 are in `raw/machine.json`, and a test compares them. The controllers in `pilot/` were timed as they are in commit c804955 (`pilot` in machine.json is the hash of all its files). Since then only the clock of `pilot/optin.py` was corrected, see `solve` below.

## raw/

**Times in `steps`, `stages` and `hard_steps` are ticks of the clock: 24 ticks are 1 µs.** Everywhere else the unit is in the name of the column.

| File | One row is |
| --- | --- |
| choose_ways.csv, choose_times.csv | one way to compute the attempt: its errors against the dense system in one run, and its time in one round |
| choose_starts.csv.xz | a QP, and OSQP's iterations from every start that was tried |
| gains.csv | one of the QPs with the largest gain from an input to a limit, three for each group of runs |
| replay_problems.csv.xz | a QP of the replay: `room` to the nearest limit without limits (below 0: broken), and how many limits matter in the exact solution |
| replay_solutions.csv.xz | a QP and a solver: errors against the exact solution and against A, violation, KKT residuals, iterations |
| replay_runs.csv | a run of the replay, and how many inputs a solver had changed |
| driving_laps.csv, driving_phase1.csv, driving_recorded_sb3.csv.xz, driving_recorded_numpy.csv.xz | a run with one solver: how it ended, the largest differences from A, accepted attempts, iterations |
| differences.csv | a hard case that ends differently, with each solver and with exact solutions, and the first step in which a solver sets it apart from A |
| deviations.csv | a run that ends as with A but was more than 3 cm away from it: how far from A and from exact solutions, the first step that sets them apart and the one with the largest error |
| deviation_steps.csv.xz | a control step of these runs: distance, errors of A and of the other one, who solved it |
| notes.csv.xz, notes_runs.csv | a control step of the timed runs: accepted or not, iterations, polished. The digest of each run, to show that these are the same runs |
| laps.csv, steps.csv.xz | a timed lap, and a control step of it: `act` the whole step, `solve` the solver, `interval` until the next control instant (-1 for the last one) |
| stages.csv.xz | a control step in laps with marks: time per stage, and what OSQP reports |
| hard.csv, hard_steps.csv.xz | a timed hard case, and a control step of it |
| cold.csv | a step of a start: time, and memory after it |
| machine.json | computer, versions, threads, SHA-256 of the programs |

| Column | |
| --- | --- |
| backend, solver | A `fast`, B `shifted`, C `equality`, D `equality-shifted`. In differences.csv also `exact`: every QP solved by dense linear algebra |
| code | what the attempt without limits said: 0 accepted, 1 not finite, 2 dynamics, 3 gradient, 4 a limit matters or almost, -1 not asked |
| residual, by | who evaluates the policy: `none` is the MPC alone |
| polished | 1: OSQP's polishing succeeded, -1: it failed, 0: OSQP was not asked |
| solve | includes the attempt and its checks, OSQP's setup or update, start and solve. **One exception:** in step 0 of C and D the setup (about 0.57 ms) is missing where `code` is 0. That was corrected in the controller after the measurement, not in the data. No table uses these values |
| `..._exact`, `..._a` | largest difference from the exact solution, and from A's |
| `..._off` | largest difference from A at the same control step: steering [rad], acceleration [m/s²], speed [m/s], distance from the line and position [m]. `end_t_off`: difference of the time at the end [s] |
| original_off | largest difference between A and the original experiment's own program. 0: the same to the last bit |
| `..._alone`, attempts_only | in deviations.csv, in m: the distance that the solutions of this one step make if all others are exact, and the one that all accepted attempts make if everything else is exact |
| `first_...` | in differences.csv and deviations.csv: the first step in which the commands of the two runs are further apart than the exact solutions of their problems. Errors of both, polished, iterations |
