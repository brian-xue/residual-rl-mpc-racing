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

- **[afterwards.py](afterwards.py)** looks more closely at the recorded runs that NumPy changes. It was corrected after the review, see below.
- **The starts were measured a second time** (`cold_again.csv`), with the same program: parts `cold`, `light` and `first_ever`. In the timed run the shell had `PYTHONDONTWRITEBYTECODE=1`, so Python kept no compiled files. What had none from earlier was compiled again at every start: the whole light installation, the old copy of `pilot/`, and the files changed in this phase. The light installation looked a second slower than the full one. The second run differs in one thing: the variable is not set. Written down before it was run: the light installation should start as fast as the full one with NumPy, to within 5%, and no criterion or expectation should come out differently. The report takes the start-up times from the second run and also gives those of the first.

## Corrected after the review

What was wrong, and what follows from it, is [in the report](../../docs/phase5a.md#corrections-after-the-review). The plan, [configs/phase5a_review.yaml](../../configs/phase5a_review.yaml), was committed before anything was driven again. Everything saved before is as it was. The new results are files of their own.

- **[noise.py](noise.py)** drives the control with noise once more, each run with noise of its own (`noise_again.csv.xz`). The seed is the CRC-32 of the name of the run, so groups, order and number of processes play no part. A new comparison with noise should take its seeds from `noise.seed_of`.
- **[same.py](same.py) is frozen and keeps its seeds.** There a whole group of runs has the noise of its first run. `noise.first_seeds` works them out, so a run of the first comparison can be driven again as it was.
- **afterwards.py** looks at every run in which NumPy changes the outcome, the verdict, the number of solver failures or of control steps, the time at the end, the lap time, or a steering command by more than 1e-4 rad (`differences_again.csv`). It drives each of them again, and stops if any value is not the one that the comparison saved.
- **Do not use the rows `noise` of `differences.csv`.** That is the first version, from commit `c103640`. In eight of its ten runs the noise is not that of `same_recorded`, and `L2-pushes-9950` is missing. Its other rows are right.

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
| noise_again.csv.xz | after the review: the hard cases with the residual, each with noise of its own. The columns of `same_recorded`, and `noise_seed` |
| differences_again.csv | after the review: the eleven runs that NumPy changes, each driven with SB3, with NumPy and with the noise of both comparisons. What set them apart, and when |
| differences.csv | the first version of it, kept as it was. Not used any more, see above |
| machine.json, machine_again.json, machine_noise.json | computer, versions, threads, SHA-256 of the programs: for the timed run, the second starts and the corrected noise. The last one also says what noise.py checked |

| Column | |
| --- | --- |
| variant | `before`: the code of commit `f3f9e54`. `original`: the same parts chosen in the new code. `fast`, `wall`, `numpy`: one change alone. `default`: what drives if nothing is chosen. `all`: the three changes. `mpc_before`, `mpc_fast`: without the residual. `noise`: `fast`, with every action changed at random by up to 6e-8. `noise_again`: the same after the review, each run with a seed of its own |
| part | `laps`: the twelve laps. `stages`: with marks. `python`: four laps with the Python plant. `paced`: in real time. `cold`: starts. `light`: starts in the installation without PyTorch. `first_ever`: starts with empty caches |
| round, run | which of the fresh processes |
| step | 0 is the first of a lap. It sets up OSQP and is left out of the statistics |
| same_bits | the whole log, without the computing times, and the end of the run are the same as with `original` |
| `..._off` | largest difference from `original` at the same control step: steering and residual [rad], acceleration [m/s²], speed [m/s], distance from the line and position [m]. `end_t_off`: difference of the time at the end [s] |
| saved_failure | how the run ended in the saved tables of Phase II. Empty: it was safe |
| `osqp_...` | in `differences_again`, empty where it did not happen: the first control step at which OSQP's two solutions are further apart than the exact ones. The difference in the first change of the steering angle [rad] and in the acceleration [m/s²], as solved and exact, iterations, and whether the solution was polished |
| `stop_...` | there: the first step of the plant at which the wheels part at the end of the steering range, both with the same command. Their difference before and after it, and a sixth of what the wheel turned in it [rad] |
| `point_...` | there: from when on, and in how many control steps, progress is counted from different points of the racing line |
| apart_t, growth | there: when the slip angles are more than 1e-5 rad apart for the first time, and by which factor their difference grew per control step in the half second before |
