# Telemetry format

`pilot.demo` and `pilot.compare` save laps with `--telemetry`. A lap is two files with the same name:

- **`NAME.csv.gz`**: one row per control step (50 ms). Each row holds the state at the start of the step and the commands applied during it.
- **`NAME.json`**: everything needed to interpret it later.

```python
from pilot import telemetry
lap = telemetry.load("runs/NAME.csv.gz")   # lap.data: DataFrame, lap.meta: dict
```

Any tool that reads CSV and JSON can use them. Numbers survive saving and loading exactly. Everything is computed after the lap, from the log the simulation keeps anyway, so recording does not slow the simulation down.

## Metadata

| Key | Content |
| --- | --- |
| `format`, `version` | `pilot-telemetry`, 1. The version goes up when a column changes its meaning |
| `controller`, `checkpoint` | controller name; policy file name, SHA-256 and Phase I seed |
| `backends` | only in laps of `pilot.demo`: [which code](architecture.md#backends) computed the MPC and the policy. With the NumPy policy, `checkpoint` also says which archive the file was exported from |
| `scenario` | track, requested cornering level, **true friction**, start position and disturbance |
| `metrics`, `end` | the result; the car's state when the lap ended, up to 50 ms after the last row, with the reason |
| `config`, `vehicle` | the full configuration; car dimensions |
| `columns` | group, unit and meaning of every column |
| `privileged` | the true friction coefficient, and which fields are simulator-only |
| `source`, `versions` | git commit, whether files were modified, package versions |
| `session` | only in laps saved by the [debugging console](console.md): the setup with its pushes, what a branch changed, and the first broken rule of a safe run with its time. With it the console can open the lap again, also that of a branch |

## Columns

### Measured: what a controller sees

| Column | Unit | Meaning |
| --- | --- | --- |
| `t` | s | simulation time since the start of the lap |
| `s` | m | position along the reference line, 0 to its length |
| `progress` | m | distance covered along the line since the start |
| `x` | m | centre of gravity, map frame |
| `y` | m | centre of gravity, map frame |
| `yaw` | rad | heading of the body, map frame |
| `v` | m/s | speed of the centre of gravity |
| `v_long` | m/s | velocity along the body axis, v cos(slip) |
| `v_lat` | m/s | velocity to the left of the body axis, v sin(slip) |
| `slip` | rad | sideslip angle at the centre of gravity |
| `yaw_rate` | rad/s | yaw rate |
| `delta` | rad | actual steering angle |
| `e_y` | m | lateral error, positive left of the line |
| `e_psi` | rad | yaw minus the heading of the line |

### Plan at the car's position

| Column | Unit | Meaning |
| --- | --- | --- |
| `x_ref` | m | nearest point of the reference line |
| `y_ref` | m | nearest point of the reference line |
| `kappa` | 1/m | curvature of the line, positive to the left |
| `v_plan` | m/s | planned speed |

### Controller output

| Column | Unit | Meaning |
| --- | --- | --- |
| `delta_mpc` | rad | steering chosen by the MPC |
| `a_mpc` | m/s² | acceleration chosen by the MPC |
| `delta_res` | rad | learned steering residual |
| `a_res` | m/s² | learned acceleration residual (0 in Phase I) |
| `accel_cmd` | m/s² | acceleration command before limits |
| `slack_max` | rad | largest violation of the MPC's soft slip limits over its horizon |
| `solver_ok` | – | the MPC's solver succeeded |
| `solve_ms` | ms | solver time |
| `act_ms` | ms | time of the whole controller step |

### Given to the vehicle

| Column | Unit | Meaning |
| --- | --- | --- |
| `delta_cmd` | rad | steering target after the angle limit; the servo follows it with a rate limit and delay |
| `accel_applied` | m/s² | acceleration after the vehicle's limits, before tire saturation |

### Simulator only: never available to a controller

| Column | Unit | Meaning |
| --- | --- | --- |
| `tires_in` | – | tires on the legal track, 0 to 4 |
| `fy_front` | N | lateral force of the front axle |
| `fy_rear` | N | lateral force of the rear axle |
| `tire_use_front` | – | front axle force / its friction limit, 0 to 1 |
| `tire_use_rear` | – | rear axle force / its friction limit, 0 to 1 |

### Pushes from outside

Only in laps from the debugging console in which the car was pushed. No controller is told.

| Column | Unit | Meaning |
| --- | --- | --- |
| `push_force` | N | side force at the centre of gravity during the step, positive to the left |
| `push_moment` | N m | yaw moment during the step, positive counter-clockwise |

A controller can add its own diagnostics with `Command.info`; they are saved as extra columns.

The policy's 38 inputs are not saved. They can be rebuilt from the state, the plan and the track.
