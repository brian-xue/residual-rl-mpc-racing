# Phase V-A: programs and data

The report is [docs/phase5a.md](../../docs/phase5a.md), the plan with criteria and expectations [configs/phase5a.yaml](../../configs/phase5a.yaml). How to repeat it is at the end of the report.

| Program | |
| --- | --- |
| [same.py](same.py) | drives the same laps and hard cases with every variant and compares them. Not timed |
| [measure.py](measure.py) | runs all timed measurements, one fresh process after the other |
| [start.py](start.py) | one start in a fresh process, up to the end of a lap. Called by measure.py |
| [variants.py](variants.py) | makes the controllers that are compared |
| [analysis.py](analysis.py), [figures.py](figures.py) | tables and figures from the raw data |

Laps, pushes, marks and statistics come from the programs of the [performance baseline](../performance/README.md), unchanged. The plan and the first four programs were committed before the timed run. Their SHA-256 are in `raw/machine.json`, and a test compares them.

## Added after the plan was frozen

- **[afterwards.py](afterwards.py)** looks at the ten recorded runs in which NumPy changes the end, the length or a steering command by more than 1e-4 rad (`differences.csv`).
- **The starts were measured a second time** (`cold_again.csv`), with the same program: parts `cold`, `light` and `first_ever`. In the timed run the shell had `PYTHONDONTWRITEBYTECODE=1`, so Python kept no compiled files. What had none from earlier was compiled again at every start: the whole light installation, the old copy of `pilot/`, and the files changed in this phase. The light installation looked a second slower than the full one. The second run differs in one thing: the variable is not set. Written down before it was run: the light installation should start as fast as the full one with NumPy, to within 5%, and no criterion or expectation should come out differently. The report takes the start-up times from the second run and also gives those of the first.

## raw/

**Times in `steps` and `stages` are ticks of the clock: 24 ticks are 1 µs.** Everywhere else the unit is in the name of the column.

| File | One row is |
| --- | --- |
| laps.csv | a timed lap: wall time, outcome, other work on the computer, and a digest of its whole log |
| steps.csv.xz | a control step of a timed lap: `act` the whole step, `solve` the part in OSQP, `interval` until the next control instant (-1 for the last one of a lap) |
| stages.csv.xz | a control step in laps with marks: time per stage, iterations and times that OSQP reports |
| cold.csv, cold_again.csv | a step of a start: time, and memory after it. The timed run, and the second one with compiled files |
| prepare.csv | the wall distances of one track: on a new track and once they are there, and a reset of the controller |
| infer.csv, infer_agreement.csv, load.json | the policy evaluated by SB3 and by NumPy: times, differences, loading |
| sizes.json | policy files, installations, and downloads added up from uv.lock |
| same_laps.csv, same_walls.csv, same_phase1.csv | the twelve laps, the wall distances and the 352 laps of Phase I, compared |
| same_recorded.csv.xz, same_actions.csv | the hard cases of Phase II, compared: outcome, verdict, and the largest differences from the variant `original`. The actions of NumPy and SB3 in these runs |
| differences.csv | the ten runs that drift apart with NumPy, each driven with SB3, NumPy and noise. At the step where the steering of the MPC differs most: iterations, polishing, and how far the solutions of OSQP are from the exact ones |
| machine.json, machine_again.json | computer, versions, threads, SHA-256 of the programs, for both runs |

| Column | |
| --- | --- |
| variant | `before`: the code of commit `f3f9e54`. `original`: the same parts chosen in the new code. `fast`, `wall`, `numpy`: one change alone. `default`: what drives if nothing is chosen. `all`: the three changes. `mpc_before`, `mpc_fast`: without the residual. `noise`: `fast`, with every action changed at random by up to 6e-8 |
| part | `laps`: the twelve laps. `stages`: with marks. `python`: four laps with the Python plant. `paced`: in real time. `cold`: starts. `light`: starts in the installation without PyTorch. `first_ever`: starts with empty caches |
| round, run | which of the fresh processes |
| step | 0 is the first of a lap. It sets up OSQP and is left out of the statistics |
| same_bits | the whole log, without the computing times, and the end of the run are the same as with `original` |
| `..._off` | largest difference from `original` at the same control step: steering and residual [rad], acceleration [m/s²], speed [m/s], distance from the line and position [m]. `end_t_off`: difference of the time at the end [s] |
| saved_failure | how the run ended in the saved tables of Phase II. Empty: it was safe |
