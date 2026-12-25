# Phase III: a tool to debug controllers. What it does, how it was checked, what is missing

**Status: complete, 25 December 2026.** Phase III built a tool, not a controller. No controller, tire law, policy, benchmark or saved result of Phases I and II was changed for it. Nothing was trained or tuned, and no game engine was begun. [Phase I stays the default](phase2_summary.md#recommendation).

**In short:** a run of Phase I or II can be watched on a page in the browser, stepped, looked into, pushed, and driven again with another decision from any moment. All 5,684 failed runs of the final evaluation can be opened there. Each of them came out as it had been saved, to the last saved digit. How to use it is in the [guide](console.md).

```bash
uv run python -m pilot.console
```

## What there is

| Asked for | What there is |
| --- | --- |
| Watch and step | play, pause, single steps of 50 and 10 ms, backwards, 0.1× to 4× speed; track, friction, speed profile, controller and seed to choose |
| Look inside | reference line, the MPC's prediction and the driven path; MPC, residual and applied commands apart; solver, computing time and every limit; what car, actuators, MPC, solver and policy remember |
| Judge a run | **completed, safe and qualifying** are three separate answers, given by the functions of the benchmarks. A completed lap that broke a rule is red wherever it is shown |
| No stale badges | *Same as saved* and *Reproduced* hold for the steps driven so far and disappear with the next one |
| Branch | from any moment: residual off or scaled, another seed, steering, acceleration, planned speed, a push. Branches can be branched |
| Keep branches | a run and all its branches in **one file**, with the setup and every parameter. Opening it drives every run again and compares each control step with a checksum |
| Push the car | **side forces and yaw moments** at any time or place, with any size up to 200 N and 10 N m and any length, by the code of [Phase II, step 1.5](phase2_step15.md) |
| Saved failures | 882 laps, disturbed starts and flying laps, and the **4,802 failed pushes** |
| Real policies in the tests | CI downloads the three files of the [release](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0), compares their SHA-256 and drives the failures and branches below |
| Skipped tests | [tests/run.py](../tests/run.py) lists each one with its reason, in the log and in the summary on GitHub. Where the policies are, a skipped test is a failure |

Simulation and page stay apart: [pilot/session/](../pilot/session/) knows nothing of screens or servers, and [pilot/console/](../pilot/console/) computes nothing about the car.

## What was checked

On an Apple M4, the computer that saved the results of Phase II:

| Check | Result |
| --- | --- |
| Failed laps, disturbed starts and flying laps against their saved rows, all 9 saved digits | 882 of 882 the same |
| Failed pushes, in the same way | 4,802 of 4,802 the same |
| A session against `pilot.runner.run`, Python and Rust loop, with and without pushes | the same to the last bit |
| The demo cases, each branched at three moments without a change | the same to the last bit, internal states included |
| Experiments with nested branches, a residual switched off, another seed and pushes, opened by another process | every run the same to the last bit |
| One bit changed in one remembered number | noticed, with the moment |
| Frozen files of Phases I and II | unchanged; the baseline, kernel and final-evaluation checks pass |

## The two demo failures

The setting that Phase II selected, with seed 0 and 60% of the assumed friction:

| | As saved | Residual off from the start | Residual off later |
| --- | --- | --- | --- |
| SaoPaulo reverse | spins at 7.98 s | completed and safe, 43.35 s | from 3.95 s: completed and safe, 43.34 s. From 5.95 s: spins at 7.77 s |
| YasMarina reverse | hits a wall at 4.39 s | hits a wall at 25.57 s | from 2.20 s: spins at 6.00 s. From 3.00 s: spins at 4.26 s |

In SaoPaulo it helps to switch the residual off, if it is done early enough. Somewhere between 3.95 and 5.95 s it becomes too late. In YasMarina the lap fails with and without the residual. Neither of the two safe laps qualifies: they are 16.3% slower than the requested plan. **These are single laps. They explain a failure and do not rank controllers.** Over all tracks of the [final evaluation](phase2_step5.md), this setting failed after more disturbed starts without the residual than with it.

## Limitations

- **Every branch is driven again from the start,** because the solver cannot be put back into an earlier state exactly. That takes up to about 2 s for a lap.
- **Not everything inside the solver can be read.** A difference there would only show in its next solution.
- **An experiment file holds no telemetry and no policies,** only what is needed to drive the runs again and checksums. After a change of code, packages or computer it can say that a run is different, but not show the old one.
- **Pushes are simple:** constant, at the centre of gravity, in steps of 50 ms. The form on the page describes one push; more take branches, Python or HTTP.
- **The page** offers SlipMPC with or without the residual, compares two runs at a time, has no driving by hand, and was only tried in a Chromium browser. Own controllers work from Python.
- **It is a simulator.** The limits of the model are those of Phases I and II, and nothing here has run on a real car.
