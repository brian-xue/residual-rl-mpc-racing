# Performance baseline: programs and data

**This belongs to commit `f3f9e54`,** the code before [Phase V-A](../phase5a/README.md). Later code uses FastSlipMPC unless SlipMPC is asked for, and these programs do not ask: `cold.py`, for example, would time the wrong MPC. To repeat the baseline, check that commit out in a folder of its own: `git worktree add ../racing-before f3f9e54`.

The report is [docs/performance_baseline.md](../../docs/performance_baseline.md), the plan [configs/performance.yaml](../../configs/performance.yaml). How to repeat it is at the end of the report.

| Program | |
| --- | --- |
| [bench.py](bench.py) | runs all measurements of the plan, one process after the other |
| [marks.py](marks.py) | puts marks into copies of the functions, in memory |
| [actors.py](actors.py) | other ways to evaluate the policy. For this benchmark only |
| [cold.py](cold.py) | one start in a fresh process, up to the end of a lap |
| [native/](native/) | times the parts of the Rust plant |
| [afterwards.py](afterwards.py) | what was added after the plan was frozen |
| [analysis.py](analysis.py), [figures.py](figures.py) | tables and figures from the raw data |

These programs, the plan and `native/` were frozen before the run, except for the last two rows. Their SHA-256 are in `raw/machine.json`.

## raw/

**Times in `steps` and `stages` are ticks of the clock: 24 ticks are 1 µs.** Everywhere else the unit is in the name of the column, and where it is not, it is ns.

| File | One row is |
| --- | --- |
| laps.csv | a lap: time, outcome, other work on the computer, and a digest of its whole log |
| steps.csv.xz | a control step: `act` the whole step, `solve` the part in OSQP. Also from laps without marks |
| stages.csv.xz | a control step in laps with marks: time per stage, iterations and times that OSQP reports, core |
| deep.csv | a part of a stage in one lap, from the detailed marks |
| cold.csv | a step of a cold start |
| micro.csv, rust.csv | one function called alone, in Python and in Rust |
| infer.csv, infer_agreement.csv | one way to evaluate the network: times, and differences from SB3 |
| replay.csv, replay_again.csv | one lap of QPs solved again with other settings. The first file has a mistake, see the report |
| native.csv | a function in the samples of the processor |
| collections.csv | a garbage collection |
| realtime.csv | a control step in real time, for four ways to wait |
| limits.csv.gz | a QP: which limits its solution touches, and how far OSQP is from the exact solution |
| `history_*.json` | the programs of the November report, run today |
| machine.json | computer, versions, threads, SHA-256 of the programs |

| Column | |
| --- | --- |
| part | `laps`: the twelve laps. `python`, `deep`: four of them with the Python plant and with detailed marks. `threads`: with default threads. `paced`: in real time. `python_stages`: added afterwards |
| tier | `off`: no marks. `stages`, `deep`, `plant`: which marks |
| controller | `slip` SlipMPC, `fast` FastSlipMPC, with `_rl` the residual |
| round | which of the fresh processes |
| step | 0 is the first of a lap. It sets up OSQP and is left out of the statistics |
