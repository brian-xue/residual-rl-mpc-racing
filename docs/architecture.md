# Architecture

How the reusable Phase I code is put together, and why. For running it see [reproducing.md](reproducing.md). The packages of Phase III sit on top of it and have [their own page](console.md#how-it-is-built).

## Where things stood

An audit before the packaging work found:

| Part | State |
| --- | --- |
| Tires, plant, servo, geometry, reference line, speed plan, `SlipMPC` ([pilot/](../pilot/)) | already reusable |
| Physics loop, Python and Rust | reusable, bit-identical to each other |
| 8.4 m/s top speed, acceleration residual forced to 0, standard start positions, lap metrics | **only** in the experiment runner, [common.py](../results/analysis/generalization/common.py) |
| `LapSim` | builds the MPC itself, so no other controller can be plugged in |
| Residual policy | reads the whole `LapSim`, which also holds the true friction. It never used it, but nothing prevented that |

## The pieces

```mermaid
flowchart LR
    config["configs/phase1.yaml"] --> sim
    track["Track<br/>walls, racing line, speed plan"] --> sim["LapSim<br/>stepping, servo, validity checks"]
    sim -->|"Observation, ReferenceData"| ctrl["Controller"]
    ctrl -->|"Command: steering, acceleration"| sim
    sim --> plant["Plant<br/>Pacejka tires, true friction"]
    sim --> run["runner<br/>metrics"]
    run --> tele["telemetry file"]
    tele --> replay["replay"]
```

| Responsibility | Module |
| --- | --- |
| Vehicle dynamics | [tires.py](../pilot/tires.py), [sim.py](../pilot/sim.py) |
| Track geometry | [geometry.py](../pilot/geometry.py) |
| Reference line and speed plan | [reference.py](../pilot/reference.py), `Track` in [closedloop.py](../pilot/closedloop.py) |
| Controller decisions | [control.py](../pilot/control.py) |
| The MPC: the frozen code, and the same MPC computed faster | [mpc.py](../pilot/mpc.py), [fastmpc.py](../pilot/fastmpc.py). Experimental solvers: [optin.py](../pilot/optin.py), [riccati.py](../pilot/riccati.py). See [Backends](#backends) |
| Actuators: angle and rate limits, delay | `SteeringServo` in [sim.py](../pilot/sim.py) |
| Stepping and validity checks | `LapSim` in [closedloop.py](../pilot/closedloop.py) |
| One lap, start positions, metrics | [runner.py](../pilot/runner.py) |
| Policy files, and a policy evaluated without PyTorch | [checkpoints.py](../pilot/checkpoints.py), [policy.py](../pilot/policy.py), [export_policy.py](../pilot/export_policy.py) |
| Recording, drawing | [telemetry.py](../pilot/telemetry.py), [replay.py](../pilot/replay.py) |
| Baseline checks | [baseline.py](../pilot/baseline.py) |
| Phase II [benchmark](phase2_benchmark.md): scenarios and gate timing, scores and selection rules, policy-input and sector diagnostics, generated lines | [bench.py](../pilot/bench.py), [score.py](../pilot/score.py), [diagnostics.py](../pilot/diagnostics.py), [line.py](../pilot/line.py) |
| Phase II experiments: [pushes while driving](phase2_step15.md), [speed plans that know the friction](phase2_step2a0.md), [a line with more room](phase2_step2b0.md), [three lines at four top speeds](phase2_step2b1.md), [recovery after a push](phase2_step2c0.md) (diagnostics only), [steering planned anew while the car skids](phase2_step2c1.md) (an experiment, no recommended controller uses it), [the final evaluation](phase2_step5.md) and the selected configuration as a file | [disturb.py](../pilot/disturb.py), [oracle.py](../pilot/oracle.py), [room.py](../pilot/room.py), [families.py](../pilot/families.py), [recover.py](../pilot/recover.py), [replan.py](../pilot/replan.py), [final.py](../pilot/final.py) |
| Phase III: a run that can be stepped, looked into, pushed, branched and saved with its branches, without a screen; the [debugging console](console.md) that shows it | [session/](../pilot/session/), [console/](../pilot/console/) |
| Phase IV-A: [saved runs driven again with another residual from one moment on](phase4a.md). A study made with the session, so it is the one file here that knows it, and nothing in `pilot/` depends on it. [Phase IV-B](phase4b.md) uses it from [results/phase4b/](../results/phase4b/run.py) | [counterfactual.py](../pilot/counterfactual.py) |

## The controller interface

A controller is any object with these two methods. There is no base class to inherit from.

```python
class MyController:
    name = "my-controller"

    def reset(self, ref: ReferenceData, steer: float, accel: float):
        """New lap. steer and accel are the commands in force at the start."""

    def act(self, obs: Observation) -> Command:
        """Called every 50 ms."""
        return Command(steer=0.0, accel=1.0)
```

- **`Observation`** holds what a controller may measure: time, position along the line, lateral and heading error, planned speed here, and the vehicle state.
- **`ReferenceData`** holds what is known before the lap: the line, the speed plan and the wall distances.
- **Neither contains the friction**, the simulator, or the plant's parameters. One caveat: a standard start is a steady cornering state computed at the true friction, so the *initial* steering angle depends on it slightly, as a measured steering angle would.
- **`Command`** is a target steering angle [rad] and an acceleration [m/s²]. `LapSim` clips and rate-limits it and applies the actuator delay, for every controller alike. `Command.info` can carry diagnostics for the log.
- **An external push** (a side force and a yaw moment) can be passed to `LapSim.advance_interval`, or to a whole run with `run(..., disturb=...)`. The controller is not told. It is off unless an experiment uses it.

A controller may also have a method `prepare(ref)`, for what it can compute as soon as the track is known. The one with the residual looks up how far the walls are from the line, because its policy observes that. This takes about 0.1 s on a new track, which then keeps the result. `reset` calls `prepare`, so the first control step does not wait for it. A program that loads a track ahead of time can call it while loading.

Pass the controller to the simulation:

```python
from pilot.closedloop import Track
from pilot.runner import load_config, run, standard_starts

track = Track(load_config(track="Austin"))
result = run(track, MyController(), mu_scale=0.8, start_s=standard_starts(track)[0])
print(result.metrics["outcome"], result.metrics["lap_time"])
```

## Backends

Two parts of the controllers can be computed by two programs each. For the MPC both give the same commands to the last bit ([compared](phase5a.md#is-it-the-same-driving) on Apple Silicon), so the choice changes how long a step takes and nothing else.

| Part | Name | Code |
| --- | --- | --- |
| `mpc` | `fast`, the default | `FastSlipMPC` in [fastmpc.py](../pilot/fastmpc.py). What it does not cover, the experiments with a friction ellipse or a speed scale, it hands to the frozen code |
| | `reference` | `SlipMPC` in [mpc.py](../pilot/mpc.py), frozen. The policies were trained with it, and the checks compare with it |
| `policy` | `sb3`, the default | Stable-Baselines3 with the released archive. The reference |
| | `numpy` | [policy.py](../pilot/policy.py) with the exported file in [policies/](../policies/). Needs no PyTorch ([guide](inference.md)). The same up to rounding, about 1e-7 of the full residual |

The caller chooses, or the config, or the command line with `--mpc-backend` and `--policy-backend`:

```python
controller = make_controller("slip-rl", cfg, find(2, backend="numpy"), mpc_backend="reference")
```

```yaml
backends: {mpc: reference, policy: numpy}
```

What the caller says counts first, then the config, then the default. The file must fit: a policy file for the other backend is an error, and so is an unknown name. `controller.backends` says what was chosen, and so do the table and the saved laps of `pilot.demo`.

**Five more names are experiments** ([Phase V-B](phase5b.md) and [Phase V-C](phase5c.md)). They solve the same problem as `fast` and find the same solution up to the solver's tolerance, not to the last bit. Nobody gets one who does not ask for it by name:

| Name | The first three are in [optin.py](../pilot/optin.py) |
| --- | --- |
| `shifted` | OSQP begins with its last solution, moved on by one stage |
| `equality` | the problem without its limits first, in about 5 µs ([riccati.py](../pilot/riccati.py)). The result is used only if it is proven to be the solution of the whole problem. Otherwise OSQP solves it, as in `fast` |
| `equality-shifted` | both |
| `structured` | `equality`, with the model linearised and discretised in closed form ([dynamics.py](../pilot/dynamics.py), [structured.py](../pilot/structured.py)). Its derivatives are exact and not finite differences, so its matrices differ from those of all others by up to 1e-6 |
| `structured-fused` | the same numbers as `structured`, to the last bit, with everything from the measured state to the attempt without limits in one compiled call |

`LapSim` without a controller, the original experiment and the training always use the frozen code. `fastmpc.enable()` remains only because the programs of finished studies call it; it sets the default of one process.

## Design decisions

- **`LapSim` got one optional argument** (`controller=`). Without it, every line runs as before, so the experiment scripts and the training environment are untouched.
- **The policy still builds its input with the original code** (`pilot.residual_env.build_obs`). It gets a small view object with the attributes that code reads, instead of the simulator. This keeps the observation identical and hides the friction.
- **The experiment runner stays as it was** and serves as the independent reference in the [baseline checks](reproducing.md#check-the-baseline).
- **The session only watches.** [pilot/session/](../pilot/session/) drives the same `LapSim` one control step at a time and reads what the parts remember. It changes nothing, so a watched run is the same to the last bit. It does not know what shows it, so a game engine can take the place of the console.
- **One place decides what a good run is.** The session asks the benchmark's own functions whether a run was completed, safe and qualifying, and the page only shows the answer. Pushes, too, are applied by the code of Phase II.
- **No framework.** Another planner, a learned controller, or keyboard input only needs the two methods above. Several cars on one track would need changes in `LapSim`, which simulates one car.
