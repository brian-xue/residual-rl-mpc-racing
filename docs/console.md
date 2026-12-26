# Debugging console

A page in the browser to watch a controller drive, to look inside it at any moment, and to try another decision or a push from there. It drives the saved failures of Phase II again and compares them with what was saved. It also drives runs of your own, and keeps a run with all its branches in a file.

This is Phase III. It adds no physics and no control. Car, MPC, policy and benchmark are those of Phases I and II, and none of their files was changed for it. What was checked and what is missing is on one page in the [Phase III summary](phase3_summary.md).

![The console with the SaoPaulo failure: track, commands and telemetry at 7.42 s, and a branch without the residual in gray](assets/phase3_console.jpg)

*SaoPaulo in reverse, the lap that the Phase II configuration lost with seed 0. At 7.42 s the rear tires slide, while the MPC still plans to follow the line (blue). Gray is the same run with the learned residual switched off from 3.95 s on. It completes the lap safely.*

**Contents:** [Start](#start) · [A first tour](#a-first-tour) · [What you see](#what-you-see) · [Completed, safe, qualifying](#completed-safe-qualifying) · [Branches](#branches) · [Pushes](#pushes) · [Experiments](#experiments) · [Is it really the same run?](#is-it-really-the-same-run) · [How it is built](#how-it-is-built) · [Use from Python](#use-from-python) · [HTTP interface](#http-interface) · [Limitations](#limitations)

## Start

```bash
uv run python -m pilot.console
```

The page opens at `http://127.0.0.1:8230`. Ctrl-C in the terminal stops it. There is nothing more to install. If you installed without Rust, write `uv run --no-group rust`, as everywhere.

| Option | Meaning |
| --- | --- |
| `--port 9000` | another port. 0 takes a free one |
| `--no-browser` | only prints the address |

- **Policy files:** all demo cases but one need them, see [get the policy](reproducing.md#get-the-policy). The MoscowRaceway case is SlipMPC alone and works in a fresh clone.
- **Track maps:** a missing map is downloaded when its track is used for the first time, as with every other command.

## A first tour

1. Click **SaoPaulo reverse** on the left. The lap is driven again, which takes about 3 seconds. *Saved run: endpoint only* in the header means that it ended as it was saved, with the same outcome, the same safety verdict and the same 25 other values. Phase II saved no trajectory of this lap, so the console [does not claim more](#is-it-really-the-same-run). The playhead waits two seconds before the first rule is broken. Here that is the spin.
2. Press **Space** to play, **←** and **→** for single steps. Everything on the page shows the same moment.
3. Click at 3.95 s in one of the plots. Below the map, leave *RL residual off* and *to the end*, and press **Branch**.
4. The branch is now shown, and the first run stays in gray. **Compare** says that both are the same up to 3.95 s, where they part, and how each of them ends.
5. Click the first run in the list on the left and do the same at 5.95 s. Now it is too late: the car spins anyway.
6. Type a name under **Experiments** and press **Save with branches**. All three runs are in one file now. A click on that name drives them again, tomorrow as well, and says whether their trajectories are still the same.

| Saved failure | As it was | Residual off from the start | Residual off later |
| --- | --- | --- | --- |
| SaoPaulo reverse | spins at 7.98 s | completed and safe, 43.35 s | from 3.95 s: completed and safe, 43.34 s. From 5.95 s: spins at 7.77 s |
| YasMarina reverse | too far from the line at 4.15 s, hits a wall at 4.39 s | hits a wall at 25.57 s | from 2.20 s: spins at 6.00 s. From 3.00 s: spins at 4.26 s |

These are single runs. They explain what happened in one lap, and what the tool does. They do not say which controller is better; that is what the [final evaluation](phase2_step5.md) was for. The two safe laps do not [qualify](#completed-safe-qualifying): they are 16.3% slower than the requested plan.

The fourth demo case is a push. A force of 35 N to the left acts for 0.1 s before the first corner of SaoPaulo, and the car spins 1.37 s later. Branch it at 2.00 s with *pushes of the setup × 0*, and it stays on its way.

**Other runs:**

- *All saved failures* lists all 5,684 failed runs of the final evaluation, with filters: 882 laps, disturbed starts and flying laps, and 4,802 [pushes while driving](#pushes).
- *New run* starts one with your track, direction, line, speed profile, friction, controller, seed, start and push. The form takes over the settings of the run that is shown, so you can change one thing and start.
- *Saved lap* opens a file that `pilot.demo` or `pilot.compare` wrote with `--telemetry`, or that *Save run* wrote here, drives it again and compares every column.

## What you see

| Color | Meaning |
| --- | --- |
| Blue | what the **MPC** wants: its command, and its prediction for the next second |
| Green | the **learned residual** |
| Orange | the **applied** command: MPC, residual and whatever a branch adds, after the angle limit |
| Black, white in dark mode | what the **car** does: its path, the real angle of its wheels, its acceleration |
| Gray | the run it is compared with |
| Dashed | a plan or a limit |

**Track.** The reference line, the MPC's predicted path with a dot per step of 50 ms, the path driven so far, and a thin line for where the car really goes in the next 1.2 s. Tires turn red when they slide. A push is an arrow, or an arc for a moment, at the place where it began, with its size. A ring marks the place where the first rule was broken, and a cross the place where a broken rule ended the run. Often that is the same place. The walls are drawn as the simulator checks them.

**Telemetry.** Speed, lateral error, steering, residual, acceleration, sideslip, yaw rate, tire use, slip angles, pushes and computing time on one time axis. *Plots* chooses which. A red line through all of them, and in the bar at the bottom, is the moment of the [first violation](#since-when-a-run-is-not-safe). The rows on top show when a limit was reached or broken:

| Row | Red: broken | Amber: a limit holds something back | Gray: worth knowing |
| --- | --- | --- | --- |
| Solver | failed, the last command is repeated | solved less accurately | |
| Slip limit | the car or the MPC's own plan is above the MPC's soft limit: 0.25 rad front, 0.12 rad rear | | |
| Tire grip | past the slip angle with the largest side force: more slip gives less force | | |
| Steering limit | | full lock, servo at full speed, or the MPC's largest step | |
| Acceleration limit | | the MPC's largest step, or motor and brake give less than asked | |
| Track | too far from the line, all tires off, wall, spin, out of time | one to three tires off the track | |
| Policy inputs | | | an input is outside its range in training |
| Push | | | a force or a moment acts from outside |

**Below the map:**

| Tab | Content |
| --- | --- |
| Now | the state of the car, tire use, the commands apart by origin, solver status and time, limits in this control step |
| Compare | what is the same, the first difference, how both runs end, when each first broke a rule, and what may be said about each of them |
| Internal state | what car, actuators, MPC, solver and policy remember at this moment, with all digits, and what the policy sees |
| All numbers | every logged number of this control step, with unit and meaning |

**Moving in time:**

| Key | |
| --- | --- |
| Space, R | play and pause, play backwards |
| ← → | one control step, 50 ms. With Shift one physics step, 10 ms |
| Home, End | to the start, to the end of what has been driven |
| B, F | to the branch form; follow the car or show the whole track |

The playback speed goes from 0.1× to 4×. In the plots, drag to move in time, use Ctrl and the wheel to zoom, and double-click for the whole run. A run of your own is driven while you watch, a few seconds ahead; *Run to the end* does the rest at once.

## Completed, safe, qualifying

A car that crosses the finish line has not yet had a good lap. The header says three things about every run, and the rules and code of Phases I and II decide them:

| | Meaning | Decided by |
| --- | --- | --- |
| **Completed** | the whole distance was driven: one lap, or the distance that was asked for | the simulator |
| **Safe** | no rule was broken: no wall, no spin, in time, always one tire on the track, no failed solve, never more than 0.5 m from the line | `pilot.bench.failure` |
| **Qualifying** | a safe lap at most 5% slower than the *requested* plan | `pilot.closedloop.qualifies` |

- **A completed lap can be unsafe.** SlipMPC in reverse on Shanghai (case `L0-laps-688`) reaches the finish, but was 0.81 m from the line on the way. The console says *Completed but unsafe*, in red, in the list, the header, the comparison and the title of the page. It says so from the moment at which the rule is broken.
- **A safe lap often does not qualify.** The plans are more careful than the requested one, see [Drive a lap](reproducing.md#drive-a-lap).
- **Not every question fits every run.** Three seconds from a disturbed start can be safe or not. They are no lap, so the other two show a dash. While a run goes on, it is at best *safe so far*.

What was found about a run holds for the steps that had been driven then. The badges *Saved run* and *Rerun* disappear when the run goes on, because they say nothing about the new steps.

### Since when a run is not safe

The benchmark gives one reason why a run is not safe: what ended it or, if it did not end badly, the first broken rule *in the order of its list*. That stays as it is. The console also records the **first violation**: the earliest moment at which any of the rules was broken, to the physics step of 10 ms. It does not depend on what happens afterwards, nor on how and when the run ends.

| Saved failure | First violation | How it ended | Reason in the benchmark |
| --- | --- | --- | --- |
| SaoPaulo reverse | spun at 7.98 s | the same | spin |
| YasMarina reverse | too far from the line at 4.15 s | hit a wall at 4.39 s | wall |
| Shanghai reverse, `L0-laps-688` | too far from the line at 28.27 s | completed at 69.63 s | too far from the line |
| MoscowRaceway reverse, `L2-laps-134` | too far from the line at 42.61 s | completed at 45.33 s | off the track, which happened at 44.67 s |

The marks on the map, in the plots and in the bar at the bottom stand at the first violation, and a saved failure opens two seconds before it. If it is not what ended the run, the header and the list name both. A start more than 0.5 m from the line counts as a violation at 0 s, as in the benchmark.

## Branches

A branch is the same run with another decision from the chosen control step on, for some steps or to the end. A branch can be branched again.

| Change | What it does | Who is told |
| --- | --- | --- |
| Switch the residual off, or multiply it | from −2 to 2 times what the policy asks for | the policy sees the residual that was really applied |
| Use the policy of another seed | also in a run of SlipMPC alone | it starts from the residual that was applied last |
| Add to steering or acceleration | on top of the command | nobody, as with the residual |
| Set steering or acceleration | in place of the command, without a residual if it is the steering | the MPC takes it as its own last command and goes on from there |
| Planned speed × | the MPC follows 0.1 to 1.5 times the plan | the MPC. The plot still shows the plan itself |
| Side force, yaw moment | a [push](#pushes) from outside | nobody |
| Pushes of the setup × | 0 takes them away, 0.5 makes them half as strong | nobody |
| Change nothing | the same run again | |

**A branch is driven again from the start of the run.** The solver cannot be put back into an earlier state exactly, so nothing is restored. The run up to the branch is compared with the first one every time, before you see it. If they differed, the console would say that this is not a branch.

## Pushes

A push is a constant side force at the centre of gravity, a yaw moment around it, or both, for some control steps of 50 ms. It is the disturbance of [Phase II, step 1.5](phase2_step15.md), and the same code applies it. No controller is told.

| Where | What you choose |
| --- | --- |
| *New run*, *Push from outside* | force, moment, how long, and where it begins: in seconds, or in metres from the start as in Phase II |
| *Branch* | force or moment from the chosen moment on, and how long |
| [Python](#use-from-python), [HTTP](#http-interface) | as many pushes as you like. Those that act at the same time add up |

A force to the left and a moment counter-clockwise are positive. The limits are 200 N and 10 N m. For comparison: the car weighs 37 N, and the strong pushes of Phase II had 55 N or 2.7 N m, for 0.1 s.

*Stop when normal* ends a run once it has been back in its undisturbed run for a second. That is the rule of Phase II, and the saved pushes are driven with it. In a branch the second starts again with the change, so that the change has time to show what it does.

**The 4,802 saved failures after a push** are in the list of saved failures, 801 side forces and 4,001 yaw moments. Each of them is driven as it was in Phase II, from the same start and pushed at the same place with the same force, and compared with every number that was saved about it. Time and distance in the list count from the push.

## Experiments

**Save with branches** writes the run that is shown, what it was branched from, and all other branches of the same run into one file, `runs/console/NAME.experiment.json`. **Opening** it drives every run again, to where it was when it was saved, or to its end if it had ended, and compares it there. Then the runs are ordinary runs. They can be driven on and branched again.

| In the file | What for |
| --- | --- |
| the setup, with its pushes, and the changes of every run, with all digits | to drive them again |
| which run was branched from which, and how far each was driven | the same tree of branches |
| for every control step one checksum over all numbers that a comparison uses | to notice a difference in the last bit of a single number, and when it begins |
| how each run ended, its verdict and first violation, SHA-256 of the policy files, versions of code and packages | to compare the outcome and the verdict, and to explain a difference |

It does not hold the telemetry. That comes out again, and *Save run* writes it to a file of its own. Two runs with 1,000 control steps in total take about 20 kB.

If a trajectory is not the same any more, the console says from which moment on, whether outcome, verdict and end are still [similar](#is-it-really-the-same-run), and which packages or code have changed since. A file is only written again under its own name if nothing in it gets lost. Otherwise the new one gets a number. The same check without the page. Its exit code is 0 only if every run has exactly the saved trajectory:

```bash
uv run python -m pilot.session --experiment runs/console/NAME.experiment.json
```

## Is it really the same run?

**Against something that was saved,** there are three answers:

| Shown | When |
| --- | --- |
| *Exact trajectory* | every control step of the saved trajectory is the same to the last bit, and so are the end, the outcome and the safety verdict |
| *Endpoint only* | the outcome and the safety verdict are the same, and every other saved value is within a thousandth of its size (of 1 for numbers below 1). But the trajectory is a different one, or none was saved. Nothing is claimed about the way there |
| *Not reproduced* | another outcome, another safety verdict, or a value further away. What differs is listed, saved → now |

What was saved decides which answer is possible:

| Saved | What it holds of the trajectory | Best answer |
| --- | --- | --- |
| a failure of Phase II | nothing. Only outcome, verdict and other values, about 30 per run with 9 digits | *endpoint only*, also if every digit is the same |
| a lap, from *Save run* or `--telemetry` | every logged number at every control step | *exact trajectory*. A difference is measured on the whole way |
| an experiment | a checksum of every control step | *exact trajectory*. After the first difference, only the end can be measured |

**Against a second run on this computer,** nothing but the same trajectory counts. *Check reproduction* in the header drives the run on screen once more and compares every number at every control step to the last bit. Then it says *Rerun: exact trajectory*, or where the first difference is. In the same way, every branch is compared with the run it comes from. Compared are:

- **Car and actuators:** state, steering rates in the delay queue, the servo's own queue, commands in force, place on the line
- **MPC:** its last commands, its last prediction, the solver's solution, multipliers and step size
- **Policy:** what it remembers and what it is shown
- **Pushes:** when each began and how long it still acts
- **What came out:** every command, prediction and logged number, and the car at every physics step of 10 ms

Computing times are left out. They are the computer's, not the run's. OSQP keeps more inside than it shows, its slack iterate and a factorized matrix. If those differed, its next solution would, and that is compared.

For the saved failures there is a command:

```bash
uv run python -m pilot.session
```

It drives the four demo cases, compares outcome, verdict and values with their saved rows, branches each one at three moments without a change, and takes about 10 seconds. `--all laps p2 recovery stints` drives all failed laps, disturbed starts and flying laps instead (about 3 minutes), and `--all pushes` all failed pushes (about 10 minutes). `--every 50` takes every 50th of each kind. The exit code is 1 if a run is not reproduced, or if a branch without a change is not the same to the last bit.

| Check, on an Apple M4, 25 December 2026 | Result |
| --- | --- |
| All failed laps, disturbed starts and flying laps of the final evaluation: outcome, safety verdict and the other values in the saved rows, to all 9 digits. No trajectories | 882 of 882 the same |
| All failed pushes, in the same way | 4,802 of 4,802 the same |
| Demo cases, branched at the start, in the middle and near the end without a change | the same: 191,665, 105,430, 108,877 and 81,566 numbers |
| A session against `pilot.runner.run`, with the Python and the Rust loop, with and without pushes | the same |
| A push in a branch against the same push in the setup; a push taken away against a run that never had it | the car does the same at every physics step |
| Residual off from the start against SlipMPC alone; another seed from the start against a run with that seed | the car does the same at every physics step |
| Experiments with nested branches and pushes, opened by another process | every run the same to the last bit |
| The last bit of one number changed, in each group above | found, with its moment |

Of the values in the saved rows, those that need a second run are not compared: the recovery against the undisturbed lap, and the lap times inside a flying-lap run.

**On another computer** nearly every run with the policy has other last digits. The network computes in single precision, and another processor or library can round it differently. A car that is about to spin makes such a difference grow. That is what the thousandth is for. The largest difference is always given. How large it is on a second computer, and where the limit comes from, is in the [summary](phase3_summary.md#on-another-computer). So an experiment with the policy can be *endpoint only* when it is opened on another computer. A branch and the run it comes from are driven on the same computer, so they have to be the same to the last bit everywhere.

## How it is built

```mermaid
flowchart LR
    old["Phases I and II, unchanged<br/>LapSim, SlipMPC, residual,<br/>benchmark, pushes, telemetry"] --> session["pilot.session<br/>step, look inside, push,<br/>branch, compare, judge, save"]
    saved["saved failures, lines,<br/>starts, policies"] --> session
    session --> server["pilot.console<br/>server.py: JSON over HTTP"]
    server --> page["static/<br/>the page"]
    session --> engine["a game engine,<br/>a script, a test"]
```

| Part | Task |
| --- | --- |
| [pilot/session/](../pilot/session/) | the simulation side. It knows nothing of screens or servers |
| · [setup.py](../pilot/session/setup.py) | a run as plain data: track, line, plan, friction, controller, seed, start, pushes |
| · [core.py](../pilot/session/core.py) | `Session`: `LapSim`, one control step at a time, and what it did |
| · [probe.py](../pilot/session/probe.py) | reads internal states, puts the prediction on the map, finds the limits. It only reads |
| · [push.py](../pilot/session/push.py) | `Push`: the disturbance of Phase II, at any time or place |
| · [branch.py](../pilot/session/branch.py) | `Change`, `branch`, `compare` |
| · [verdict.py](../pilot/session/verdict.py) | completed, safe, qualifying, from the functions of the benchmarks, and the first violation |
| · [experiment.py](../pilot/session/experiment.py) | a run with its branches in one file, and whether their trajectories are the same |
| · [cases.py](../pilot/session/cases.py), [check.py](../pilot/session/check.py) | the saved failures and laps, how much of them comes out again, and the command above |
| [pilot/console/](../pilot/console/) | [server.py](../pilot/console/server.py) with nothing but the standard library, and the page, plain JavaScript without a build step |

The dependencies go one way. No module of Phases I and II imports the session, and the session does not import the console. The page decides nothing: whether a run was safe, since when it was not, and how much of a saved run came out again is said by the session. [Tests](../tests/test_phase3_console.py) check this, and that runs and branches are the same as described above. The [tests with the real policies](../tests/test_phase3_policies.py) drive the failures and branches of this page, and CI runs them with the files of the release.

Runs use the Python loop, because the Rust loop keeps the actuators' queues to itself. Both drive the same lap to the last bit.

## Use from Python

```python
from pilot.session import Change, Session, branch, cases, compare

run = Session(cases.setup_of(cases.row_of("saopaulo")))
run.advance()                                         # to the end; run.step() is one control step
print(run.verdict["text"])                            # Spun at 7.98 s

other, same = branch(run, Change(at=79, residual=0))  # 79 control steps of 50 ms: 3.95 s
assert same["identical"]                              # up to here
other.advance()
print(other.verdict["text"])                          # Completed and safe, 43.34 s
print(compare(run, other)["first"])                   # where they part
other.save("runs/console/without_residual")           # a telemetry file, for pilot.replay or your own analysis
```

`run.first_violation` has the first broken rule with its time and control step, or None. `run.outcome` and `run.end` say how the run ended.

A push, the same run without it, another push instead, and all three in a file:

```python
from pilot.session import Change, Session, branch, cases, experiment

hit = Session(cases.setup_of(cases.row_of("pushed")))          # 35 N to the left at 2.00 s, for 0.1 s
hit.advance()
free, _ = branch(hit, Change(at=40, push=0))                   # without it
free.advance()
turned, _ = branch(free, Change(at=60, steps=2, moment=-1.6))  # a branch of the branch: turned clockwise at 3.00 s
turned.advance()
for run in (hit, free, turned):
    print(run.verdict["text"])                                 # Spun at 3.37 s | Safe, stopped after 3.05 s, back to normal | Spun at 3.54 s

experiment.save("runs/console/before_c1.experiment.json", [hit, free, turned], name="before C1")
again = experiment.load("runs/console/before_c1.experiment.json")
for r in again.drive():                                        # every run once more from its start
    print(r["text"])                                           # exact trajectory. Same outcome and safety verdict ...
again.runs[2].session                                          # an ordinary session
```

`Setup(track=..., direction=..., line=..., plan=..., mu_scale=..., controller=..., seed=..., start=..., pushes=(Push(force=35, at=40),))` describes any other run. A frame, as `step()` returns it, is a dict with everything the page shows; `FIELDS` in [core.py](../pilot/session/core.py) has units and meanings.

**For a game engine,** a session is the backend: call `step()` every 50 ms and draw `frame["fine"]`, the car at every physics step. On an Apple M4 one step takes about 2.4 ms with SlipMPC and the residual, so there is time left. A controller of your own needs [two methods](architecture.md#the-controller-interface):

```python
from pilot.control import Command
from pilot.session import Session, Setup

class Keyboard:
    name = "keyboard"

    def reset(self, ref, steer=0.0, accel=0.0):
        self.steer, self.accel = steer, accel

    def act(self, obs):
        return Command(self.steer, self.accel)

lap = Setup(track="Austin", direction="forward", line="L0", plan="v8.4_a4_b4", mu_scale=1.0, controller="slip-mpc")
game = Session(lap, controller=lambda cfg: Keyboard())
game.controller.steer = 0.05                          # set from outside, between two steps
frame = game.step()
print(frame["fine"]["x"], frame["fine"]["yaw"])       # six points, 10 ms apart
```

A branch makes a new controller and drives again, so a controller has to give the same commands again. One that is steered from outside does not, unless it replays what it was told. The comparison notices.

## HTTP interface

For a client in another language. The server answers this computer only, and refuses pages from elsewhere. POST and DELETE need `Content-Type: application/json`. `N` is the number of a run.

| Request | Body | Answer |
| --- | --- | --- |
| `GET /api/options` | | everything that can be chosen, the limits, unit and meaning of every number |
| `GET /api/cases`, `/api/laps` | | the saved failures; saved laps under `runs/` |
| `POST /api/runs` | `{"case": "moscow"}` or `{"setup": {...}}` or `{"lap": "runs/NAME.csv.gz"}` | a new run, not driven yet |
| `POST /api/runs/N/advance` | `{"steps": 20}` | drives on, 400 control steps at most, and returns the new frames |
| `GET /api/runs/N/frames?first=K` | | the frames from control step K on |
| `POST /api/runs/N/branch` | `{"at": 79, "residual": 0}`, or for a push `{"at": 79, "steps": 2, "force": -35}` | a new run, driven up to the branch, with the comparison |
| `GET /api/runs/N/compare?with=M` | | the first difference of two runs |
| `POST /api/runs/N/verify` | | the run driven again and compared |
| `GET /api/runs/N/inside?k=K` | | the internal state at control step K, with all digits |
| `GET /api/runs/N/track` | | track, walls and line |
| `POST /api/runs/N/save` | | writes a telemetry file to `runs/console/` |
| `POST /api/runs/N/experiment` | `{"name": "before C1"}` | writes this run and all runs of the same setup to an experiment file |
| `GET /api/experiments` | | the saved experiments |
| `POST /api/experiments` | `{"file": "runs/console/NAME.experiment.json"}` | its runs, not driven yet. `advance` each of them, in this order, to its `saved` number of steps, or to its end if it had ended: there it is compared |
| `GET /api/runs`, `GET` or `DELETE /api/runs/N` | | all runs, one run, remove it |

A run has a `verdict` with `completed`, `safe` and `qualifying`, each true, false or null, and the reasons in words. Its `first_violation` is null or has the first broken `rule` and its time `t`. `reproduced` compares the run with what was saved: `level` is `exact`, `endpoint` or `failed` as [above](#is-it-really-the-same-run), `trajectory` is `same`, `different` or `not saved`, and `text` says what was compared and what differs. It is null as soon as the run has gone on, and so is `checked`, the answer of `verify`. A setup takes pushes as `"pushes": [{"force": 35, "at": 40, "steps": 2}]`, with `at` in control steps or `at_m` in metres.

Frames come as columns: `columns` has one value per control step, `fine` one per physics step, `plan` the MPC's prediction and `flags` the limits of each control step. Numbers in frames are rounded to 6 digits after the point. Comparisons and saved files are made from the full numbers.

## Limitations

- **A branch costs a rerun.** That is about 0.3 s at 6 s of driving and 2 s near the end of a lap. An experiment costs one for every run in it.
- **The trajectories of the saved failures cannot be checked.** Phase II saved how each run ended and about 30 values, not the way there. That those come out again makes the same way likely, but does not show it.
- **The saved values only come out with every digit on the computer that saved them.** On a second Mac, in CI, a sample ended as saved, with small differences ([result](phase3_summary.md#on-another-computer)). Other systems than macOS were not tried. Branches are not affected, because both runs are driven on the same computer.
- **The inside of the solver cannot be read completely.** A difference there would show in its next solution, and that is compared.
- **A branch is one lap.** It shows what a decision does there, not whether a controller is better.
- **Pushes are simple:** a constant force at the centre of gravity and a constant moment, in steps of 50 ms. The form describes one push; more are possible with branches, Python or HTTP.
- **An experiment needs what drove it.** It holds checksums, not policies, and no telemetry. After a change of the simulator, its packages or the computer, it can tell from when on a run is different, but not by how much on the way, and it cannot show the old one. For that, save the run as well.
- **Two controllers on the page:** SlipMPC, alone or with the residual. Others work [from Python](#use-from-python). The early kinematic MPCs and the skid controller of step 2C-1 cannot be chosen.
- **No driving by hand on the page.** The session allows it, the page has no controls for it.
- **Tire use, sliding and the true friction are known to the simulator only.** No controller sees them.
- **Computing time is measured, not simulated.** A slow solve does not delay the command.
- **Runs live in memory:** at most 24, or 60,000 control steps in total; the oldest make room. What you want to keep has to be saved.
- **One car, one compared run at a time.**
- **Tried in a Chromium browser only.**
