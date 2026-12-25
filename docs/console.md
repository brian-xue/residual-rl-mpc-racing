# Debugging console

A page in the browser to watch a controller drive, to look inside it at any moment, and to try another decision from there. It drives the saved failures of Phase II again and compares them with what was saved. It also drives runs of your own.

This is the first tool of Phase III. It adds no physics and no control. Car, MPC, policy and benchmark are those of Phases I and II, and none of their files was changed for it.

![The console with the SaoPaulo failure: track, commands and telemetry at 7.42 s, and a branch without the residual in gray](assets/phase3_console.jpg)

*SaoPaulo in reverse, the lap that the Phase II configuration lost with seed 0. At 7.42 s the rear tires slide, while the MPC still plans to follow the line (blue). Gray is the same run with the learned residual switched off from 3.95 s on. It finishes the lap.*

**Contents:** [Start](#start) · [A first tour](#a-first-tour) · [What you see](#what-you-see) · [Branches](#branches) · [Is it really the same run?](#is-it-really-the-same-run) · [How it is built](#how-it-is-built) · [Use from Python](#use-from-python) · [HTTP interface](#http-interface) · [Limitations](#limitations)

## Start

```bash
uv run python -m pilot.console
```

The page opens at `http://127.0.0.1:8230`. Ctrl-C in the terminal stops it. There is nothing more to install. If you installed without Rust, write `uv run --no-group rust`, as everywhere.

| Option | Meaning |
| --- | --- |
| `--port 9000` | another port. 0 takes a free one |
| `--no-browser` | only prints the address |

- **Policy files:** the SaoPaulo and YasMarina cases need them, see [get the policy](reproducing.md#get-the-policy). The MoscowRaceway case is SlipMPC alone and works in a fresh clone.
- **Track maps:** a missing map is downloaded when its track is used for the first time, as with every other command.

## A first tour

1. Click **SaoPaulo reverse** on the left. The lap is driven again, which takes about 3 seconds. *Same as saved* in the header means that all 28 saved values came out the same. The playhead waits two seconds before the car spins.
2. Press **Space** to play, **←** and **→** for single steps. Everything on the page shows the same moment.
3. Click at 3.95 s in one of the plots. Below the map, leave *switch the RL residual off* and *to the end*, and press **Branch**.
4. The branch is now shown, and the first run stays in gray. **Compare** says that both are the same up to 3.95 s, where they part, and how each of them ends.
5. Do the same at 5.95 s. Now it is too late: the car spins anyway.

| Saved failure | As it was | Residual off from the start | Residual off later |
| --- | --- | --- | --- |
| SaoPaulo reverse | spins at 7.98 s | finishes in 43.35 s | from 3.95 s: finishes in 43.34 s. From 5.95 s: spins at 7.77 s |
| YasMarina reverse | hits a wall at 4.39 s | hits a wall at 25.57 s | from 2.20 s: spins at 6.00 s. From 3.00 s: spins at 4.26 s |

These are single runs. They explain what happened in one lap, and what the tool does. They do not say which controller is better; that is what the [final evaluation](phase2_step5.md) was for.

**Other runs:** *All saved failures* lists 882 of them, with filters. *New run* starts one with your track, direction, line, speed profile, friction, controller, seed and start. The form takes over the settings of the run that is shown, so you can change one thing and start. *Saved lap* opens a file that `pilot.demo` or `pilot.compare` wrote with `--telemetry`, drives it again and compares every column.

## What you see

| Color | Meaning |
| --- | --- |
| Blue | what the **MPC** wants: its command, and its prediction for the next second |
| Green | the **learned residual** |
| Orange | the **applied** command: MPC, residual and whatever a branch adds, after the angle limit |
| Black, white in dark mode | what the **car** does: its path, the real angle of its wheels, its acceleration |
| Gray | the run it is compared with |
| Dashed | a plan or a limit |

**Track.** The reference line, the MPC's predicted path with a dot per step of 50 ms, the path driven so far, and a thin line for where the car really goes in the next 1.2 s. Tires turn red when they slide. The walls are drawn as the simulator checks them.

**Telemetry.** Speed, lateral error, steering, residual, acceleration, sideslip, yaw rate, tire use, slip angles and computing time on one time axis. *Plots* chooses which. The rows on top show when a limit was reached or broken:

| Row | Red: broken | Amber: a limit holds something back | Gray: worth knowing |
| --- | --- | --- | --- |
| Solver | failed, the last command is repeated | solved less accurately | |
| Slip limit | the car or the MPC's own plan is above the MPC's soft limit: 0.25 rad front, 0.12 rad rear | | |
| Tire grip | past the slip angle with the largest side force: more slip gives less force | | |
| Steering limit | | full lock, servo at full speed, or the MPC's largest step | |
| Acceleration limit | | the MPC's largest step, or motor and brake give less than asked | |
| Track | too far from the line, all tires off, wall, spin, out of time | one to three tires off the track | |
| Policy inputs | | | an input is outside its range in training |

**Below the map:**

| Tab | Content |
| --- | --- |
| Now | the state of the car, tire use, the commands apart by origin, solver status and time, limits in this control step |
| Compare | what is the same, the first difference, and how both runs end |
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

## Branches

A branch is the same run with another decision from the chosen control step on, for some steps or to the end. A branch can be branched again.

| Change | What it does | Who is told |
| --- | --- | --- |
| Switch the residual off, or multiply it | from −2 to 2 times what the policy asks for | the policy sees the residual that was really applied |
| Use the policy of another seed | also in a run of SlipMPC alone | it starts from the residual that was applied last |
| Add to steering or acceleration | on top of the command | nobody, as with the residual |
| Set steering or acceleration | in place of the command, without a residual if it is the steering | the MPC takes it as its own last command and goes on from there |
| Planned speed × | the MPC follows 0.1 to 1.5 times the plan | the MPC. The plot still shows the plan itself |
| Change nothing | the same run again | |

**A branch is driven again from the start of the run.** The solver cannot be put back into an earlier state exactly, so nothing is restored. The run up to the branch is compared with the first one every time, before you see it. If they differed, the console would say that this is not a branch.

## Is it really the same run?

Two runs count as the same only if every number is, to the last bit. Compared at every control step:

- **Car and actuators:** state, steering rates in the delay queue, the servo's own queue, commands in force, place on the line
- **MPC:** its last commands, its last prediction, the solver's solution, multipliers and step size
- **Policy:** what it remembers and what it is shown
- **What came out:** every command, prediction and logged number, and the car at every physics step of 10 ms

Computing times are left out. They are the computer's, not the run's. OSQP keeps more inside than it shows, its slack iterate and a factorized matrix. If those differed, its next solution would, and that is compared.

*Check reproduction* in the header does this for the whole run on screen. For the saved failures there is a command:

```bash
uv run python -m pilot.session
```

It drives the three demo cases, compares them with their saved rows, branches each one at three moments without a change, and takes about 10 seconds. `--all laps` drives all failed single laps instead. `--all p2`, `--all recovery` and `--all stints` do it for disturbed starts and for flying laps. Each of these takes up to three minutes. The exit code is 1 if anything differs.

| Check, on an Apple M4, 25 December 2026 | Result |
| --- | --- |
| All failed runs of the final evaluation except pushes, against the saved rows, to all 9 saved digits | 882 of 882 the same |
| Demo cases, branched at the start, in the middle and near the end without a change | the same: 191,345, 105,254 and 108,689 numbers |
| A session against `pilot.runner.run`, with the Python and the Rust loop | the same |
| Residual off from the start against SlipMPC alone; another seed from the start against a run with that seed | the car does the same at every physics step |
| The last bit of one number changed, in each group above | found, with place and name |

The saved rows hold about 30 numbers per run. Not compared are those that need a second run: the recovery against the undisturbed lap, and the lap times inside a flying-lap run.

## How it is built

```mermaid
flowchart LR
    old["Phases I and II, unchanged<br/>LapSim, SlipMPC, residual,<br/>benchmark, telemetry"] --> session["pilot.session<br/>step, look inside, branch, compare"]
    saved["saved failures, lines,<br/>starts, policies"] --> session
    session --> server["pilot.console<br/>server.py: JSON over HTTP"]
    server --> page["static/<br/>the page"]
    session --> engine["a game engine,<br/>a script, a test"]
```

| Part | Task |
| --- | --- |
| [pilot/session/](../pilot/session/) | the simulation side. It knows nothing of screens or servers |
| · [setup.py](../pilot/session/setup.py) | a run as plain data: track, line, plan, friction, controller, seed, start |
| · [core.py](../pilot/session/core.py) | `Session`: `LapSim`, one control step at a time, and what it did |
| · [probe.py](../pilot/session/probe.py) | reads internal states, puts the prediction on the map, finds the limits. It only reads |
| · [branch.py](../pilot/session/branch.py) | `Change`, `branch`, `compare` |
| · [cases.py](../pilot/session/cases.py), [check.py](../pilot/session/check.py) | the saved failures and laps, and the command above |
| [pilot/console/](../pilot/console/) | [server.py](../pilot/console/server.py) with nothing but the standard library, and the page, plain JavaScript without a build step |

The dependencies go one way. No module of Phases I and II imports the session, and the session does not import the console. [Tests](../tests/test_phase3_console.py) check both, and that runs and branches are the same as described above.

Runs use the Python loop, because the Rust loop keeps the actuators' queues to itself. Both drive the same lap to the last bit.

## Use from Python

```python
from pilot.session import Change, branch, compare, cases, Session

run = Session(cases.setup_of(cases.row_of("saopaulo")))
run.advance()                                         # to the end; run.step() is one control step
print(run.outcome, round(run.end["t"], 2))            # spin 7.98

other, same = branch(run, Change(at=79, residual=0))  # 79 control steps of 50 ms: 3.95 s
assert same["identical"]                              # up to here
other.advance()
print(other.outcome, compare(run, other)["first"])    # completed, and where they part
other.save("runs/console/without_residual")           # a telemetry file, for pilot.replay or your own analysis
```

`Setup(track=..., direction=..., line=..., plan=..., mu_scale=..., controller=..., seed=..., start=...)` describes any other run. A frame, as `step()` returns it, is a dict with everything the page shows; `FIELDS` in [core.py](../pilot/session/core.py) has units and meanings.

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
| `POST /api/runs/N/branch` | `{"at": 79, "residual": 0}` | a new run, driven up to the branch, with the comparison |
| `GET /api/runs/N/compare?with=M` | | the first difference of two runs |
| `POST /api/runs/N/verify` | | the run driven again and compared |
| `GET /api/runs/N/inside?k=K` | | the internal state at control step K, with all digits |
| `GET /api/runs/N/track` | | track, walls and line |
| `POST /api/runs/N/save` | | writes a telemetry file to `runs/console/` |
| `GET /api/runs`, `GET` or `DELETE /api/runs/N` | | all runs, one run, remove it |

Frames come as columns: `columns` has one value per control step, `fine` one per physics step, `plan` the MPC's prediction and `flags` the limits of each control step. Numbers in frames are rounded to 6 digits after the point. Comparisons and saved files are made from the full numbers.

## Limitations

- **A branch costs a rerun.** That is about 0.3 s at 6 s of driving and 2 s near the end of a lap.
- **Pushes while driving are missing.** The failed pushes of Phase II are not in the list, and the page cannot push the car.
- **"The same as saved" was checked on one computer,** the one that saved the results. On another, the last digits may differ, and the console would say so. Branches are not affected, because both runs are driven on the same computer.
- **A branch is one lap.** It shows what a decision does there, not whether a controller is better.
- **Two controllers on the page:** SlipMPC, alone or with the residual. Others work [from Python](#use-from-python). The early kinematic MPCs and the skid controller of step 2C-1 cannot be chosen.
- **No driving by hand on the page.** The session allows it, the page has no controls for it.
- **Tire use, sliding and the true friction are known to the simulator only.** No controller sees them.
- **Computing time is measured, not simulated.** A slow solve does not delay the command.
- **Runs live in memory:** at most 24, or 60,000 control steps in total; the oldest make room. A saved branch can be analysed, but not opened again in the console.
- **One car, one compared run at a time.**
- **Tried in a Chromium browser only.**
