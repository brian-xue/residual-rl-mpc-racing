# Residual RL + MPC Racing

A playground for autonomous racing and vehicle control. A simulated 1/10-scale race car has to lap a track quickly **without being told how slippery the road is**. A model predictive controller (MPC) drives, and a small neural network trained with reinforcement learning corrects its steering.

The project started with the question of whether learning can rescue a controller whose model is wrong. The answer turned out to be mixed: the biggest safety gain came from a more cautious speed plan, most of the extra speed from a higher top speed in that plan, and the network ended up with a small, specific job. It helps the car negotiate difficult low-grip corners and recover from disturbances that the MPC alone sometimes fails to handle.

![SlipMPC alone hits the wall in Austin's first corner; with the steering residual it stays on the line](docs/assets/austin_turn1.png)

*Same car, same speed plan, 60% of the friction the controller assumes. Alone, the MPC runs 25 cm wide after the hairpin and touches the wall. With the learned steering correction it stays within 5 cm. This corner was chosen because the MPC fails there; on most laps both controllers finish safely.*

**Contents:** [Key results](#key-results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [The car and the mismatch](#the-car-and-the-mismatch) · [Research journey](#research-journey) · [Recommended controller](#recommended-controller) · [Implementation](#implementation-and-performance) · [Limitations](#limitations) · [Roadmap](#roadmap) · [Documentation](#documentation)

## Key results

A lap is **safe** if the car finishes, keeps at least one tire on the track, stays within 0.5 m of the racing line, and the MPC's solver never fails; otherwise it is **unsafe**. It is **qualifying** if it is also at most 5% slower than the requested speed plan. A **crash** is a wall hit or a spin. μ/μ₀ is the true friction divided by the friction the controller assumes.

Each row below looks at one change. **The rows use different tests, so compare within a row, not between rows.** "MPC alone" is SlipMPC without the network, on the same speed plan as the controller it is compared with.

| What changed | What happened | Test |
| --- | --- | --- |
| **Cautious corner speed** in the planner, no retraining | crashes 44 → 4 of 432 laps with the MPC plus both learned corrections, 58 → 4 of 144 with the MPC alone | 4 known tracks |
| **Higher top speed** in the planner, 8.0 → 8.4 m/s | MPC alone 2.4% faster than at 8.0 m/s; unsafe laps 5 against 3 of 176, too close to tell apart | 4 known tracks |
| **Learned acceleration correction**, used together with the steering one | 1.8% faster, 1.8% slower and 3.0% faster than the MPC alone across three training seeds. The two faster seeds exceed the plan's limits. 6 unsafe laps of 528, against 0 with it **switched off** | 4 known tracks |
| **Learned steering correction**, same speed plan | unsafe laps: 0 of 145 for each of three seeds, against 5 for the MPC alone; 0.2–0.3% faster than the MPC alone | **10 unseen tracks** |
| The same, from **disturbed starts** | 3.5–3.8% of starts fail, against 6.8% for the MPC alone (medium disturbance) | 10 unseen tracks |
| **Faster plan on a line with more room** (Phase II): top speed 8.4 → 12 m/s, at least 35 cm to every wall | 9–12% faster than the recommended controller, but less safe. Unsafe laps: 6 of 504, all from one of three seeds, against 0. Failed disturbed starts on the two new maps: 22 of 1,200, against 7. **Not adopted** | 2 new maps, 10 known tracks in reverse |

The steering correction has a price: the car follows the line less precisely (2.4–6.3 cm RMS against 2.0 cm), and its steering changes are 17–26% larger.

All numbers, definitions and caveats are in [docs/results.md](docs/results.md).

## Quick start

You need Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/brian-xue/residual-rl-mpc-racing.git
```

```bash
cd residual-rl-mpc-racing && uv sync --no-group rust
```

Drive one lap of Austin with the MPC on the recommended speed plan. The track map is downloaded on first use:

```bash
uv run --no-group rust python -m pilot.demo --track Austin --controller slip-mpc
```

It should finish in about 60.3 s. Now make the road slippery, and it hits the wall in the first corner:

```bash
uv run --no-group rust python -m pilot.demo --track Austin --controller slip-mpc --mu-scale 0.6 --replay
```

`--replay` saves an animation in `runs/`. To add the learned steering correction, download the trained policies (1.7 MB) from the [v1.0.0 release](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0):

```bash
uv run --no-group rust python -m pilot.checkpoints --download https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/v1.0.0
```

Then put both controllers on that same lap. The one with the correction finishes, in about 60.3 s:

```bash
uv run --no-group rust python -m pilot.compare --track Austin --controllers slip-mpc slip-rl --mu-scale 0.6 --replay
```

**Only driving, no training?** The three policies are also in the repository as NumPy files. Then neither the download nor PyTorch is needed, and the installation is smaller: [Driving without PyTorch](docs/inference.md).

To look inside a run, step through it, push the car or try another decision, open the [debugging console](docs/console.md). It has saved failures to start with:

```bash
uv run --no-group rust python -m pilot.console
```

[docs/reproducing.md](docs/reproducing.md) covers the policies, telemetry, replays, the optional Rust core, the baseline checks and retraining.

## How it works

```mermaid
flowchart TB
    line["Racing line and walls"] --> plan["Speed planner<br/>corner cap, top speed"]
    plan -->|"target speed"| mpc["SlipMPC, 20 Hz<br/>steering and acceleration"]
    line -->|"curvature"| mpc
    plan -->|"speed preview"| rl["Residual policy, 20 Hz<br/>frozen network"]
    line -->|"curvature, wall distances"| rl
    mpc -->|"its command, as input"| rl
    mpc -->|"steering"| sum(("+"))
    rl -->|"steering correction"| sum
    rl -.->|"acceleration correction"| off["switched off"]
    sum --> act["Actuators<br/>angle and rate limits, delay"]
    mpc -->|"acceleration"| act
    act --> car["Vehicle, 100 Hz<br/>Pacejka tires, hidden friction"]
```

Both the MPC and the policy receive the car's measured state at every step (not drawn).

**Speed planner.** Runs before the lap, on the racing line. The speed at each point is limited by the curvature κ and the top speed, then smoothed so that braking and acceleration stay feasible:

$$v(s) = \min\left(v_\text{top},\ \sqrt{a_\text{lat}/|\kappa(s)|}\right), \qquad \left(\frac{a_x}{4}\right)^2 + \left(\frac{v^2\kappa}{a_\text{lat}}\right)^2 \le 1$$

The second condition stops the car from being asked for full braking and full cornering at once. The planner is where the safety margin lives: a_lat is capped at 4.94 m/s², which is 80% of the grip at the lowest friction used in training (μ/μ₀ 0.6). This limits what is *planned*. It does not guarantee what the car does: braking and corrections also need grip, and the driven laps peak about 5% above the cap.

**SlipMPC.** Every 50 ms it plans the next second of steering and acceleration on a linearized bicycle model that includes sideslip and yaw rate. Soft constraints on tire slip angles discourage the controller from demanding excessive lateral forces. It assumes nominal friction and linear tires, and both assumptions are wrong on purpose.

**Residual policy.** A small network (two layers of 128 units) sees the tracking errors, the upcoming curvature and speed, the distance to the walls, and what the MPC just decided. It adds up to ±0.2 rad to the steering. Friction was varied during training, but the network is never told its value.

## The car and the mismatch

The plant is the single-track model of [Gym-Khana](https://pypi.org/project/gymkhana/) with F1TENTH parameters: 3.7 kg, 0.33 m wheelbase. This repository replaces its linear tires by a simplified Pacejka curve with a friction circle and longitudinal load transfer ([pilot/tires.py](pilot/tires.py)):

$$F_y = \mu F_z \sin\left(C \arctan(B\alpha)\right)$$

The lateral force grows with the slip angle α, peaks, and falls off again. Past the peak, more steering gives less grip. The plant can corner at up to about 1.05 g at nominal friction and 0.63 g at μ/μ₀ 0.6.

| | The controller believes | The car has |
| --- | --- | --- |
| Tires | force proportional to slip angle | saturating Pacejka curve |
| Friction | nominal, always | 0.6 to 1.0 × nominal in training and the main tests; 0.55 in separate stress tests |
| Actuators | a fixed delay compensation | delay plus angle and rate limits |

## Research journey

The full story, with the reasoning at each step and the ideas that failed, is in [docs/research_journey.md](docs/research_journey.md). In short:

| | Stage | What was learned |
| --- | --- | --- |
| 1 | Linear tires, first corrections | A steering correction helps, but a car without a grip limit proves little |
| 2 | Saturating Pacejka tires | The same controllers now spin when braking into corners |
| 3 | SlipMPC and friction-ellipse plan | Most spins disappear without any learning |
| 4 | Residual RL: steering, then also acceleration | Fast on the training track, 0 of 18 laps on two others |
| 5 | Wall observations, more seeds, more tracks | Seeing walls helps; the spread between seeds was larger than most earlier differences |
| 6 | RL on top of SlipMPC | 127–128 of 144 qualifying laps for every seed, against 79 for SlipMPC |
| 7 | Low-friction failures: history, reward, recoverability | History observations did not improve performance. Failure analysis suggested that earlier speed reduction was more promising than additional reward shaping |
| 8 | Cautious plan; dissecting the acceleration output | The plan removes most crashes. The acceleration output acted like a second, undeclared speed plan |
| 9 | Steering output only, faster planner | Most of the speed comes back, openly, from the planner |
| 10 | Unseen tracks, retuned SlipMPC | The steering correction transfers; its advantage is real but narrow |
| 11 | Phase II: a faster plan, a line with more room | The room allows more speed, but in the final test 12 m/s was not as safe with every seed |

**How the roles shifted.** Early on, the network was meant to fix everything, including speed. By the end the planner owns speed and margin, the MPC owns driving, and the network owns a small steering correction. Moving speed decisions from the network to the planner made the result easier to explain, and no less safe in the tests.

## Recommended controller

| Part | Setting |
| --- | --- |
| Speed plan | friction ellipse, corner cap 4.94 m/s², top speed 8.4 m/s, braking and acceleration 4 m/s² |
| MPC | SlipMPC with its original weights; a search over 64 settings found nothing clearly better |
| Policy | "arm R", trained on Austin only, **frozen** |
| Policy outputs | steering correction used; **acceleration correction forced to zero** |

The policy was *not* trained as a steering-only controller. It was trained with both outputs, with random friction, on speed plans without the corner cap and with a top speed of 8.0 m/s. The acceleration output was disabled afterwards, because the seeds used it in opposite ways and two of them overrode the planner. If one training seed is needed, use seed 2: on the validation tracks it followed the line best, while failures were nearly equal across seeds.

All of this is in [configs/phase1.yaml](configs/phase1.yaml), and `pilot.demo --controller slip-rl` drives it. It is **frozen** as the baseline for later work: on 352 laps the packaged version gave exactly the same commands and trajectories as the code of the original experiment ([baselines/phase1/](baselines/phase1/manifest.json)).

The faster setting of Phase II can be driven as an [experiment](docs/reproducing.md#drive-the-phase-ii-configuration). It did not pass its final test, so it is not the default.

## Implementation and performance

| Path | Contents |
| --- | --- |
| [pilot/](pilot/) | plant and tires, speed planner, controllers, lap simulation, telemetry and replay, RL environment, training, and the [debugging console](docs/console.md) |
| [pilot_core/](pilot_core/) | optional Rust core for the simulation loop and the kinematic MPC |
| [configs/](configs/) | [phase1.yaml](configs/phase1.yaml), the recommended controller, and one YAML file per experiment family |
| [baselines/](baselines/phase1/), [tests/](tests/) | the frozen baseline and its regression tests |
| [results/](results/), [results_st_pacejka/](results_st_pacejka/) | result tables and analysis scripts |
| [docs/](docs/README.md) | documentation and experiment records |

A controller is a small object with two methods, `reset` and `act`. It receives the measured state and the reference, never the friction, so a new one can be tried without touching the simulator: [docs/architecture.md](docs/architecture.md).

Measured on an Apple M4:

- **Control step of the recommended controller:** median 1.0 ms, 99th percentile 1.2 ms, against a 50 ms control period. It is Python with the OSQP solver. The simulation does not model computation time.
- **Simulated lap with it:** about 1.0 s for a 60 s lap with the Rust core, 0.4 s more without.
- **[Driving without PyTorch](docs/inference.md):** an installation of 0.8 instead of 1.5 GB, and 1.8 instead of 2.6 s from the start of a program to its first command.
- **Rust core:** a kinematic-MPC lap takes 0.13 s instead of 0.79 s, with bit-identical results on macOS arm64.
- **Training:** about 40 minutes per seed for 3 million steps on SlipMPC.

Details: [Phase V-A](docs/phase5a.md) for the first three, [where the computing time went before it](docs/performance_baseline.md), and the [first report](docs/performance_profile.md) with the Rust core.

![Replay of both controllers in Austin's first corner at low friction](docs/assets/phase1_replay.png)

*A frame of `pilot.replay`, at the moment SlipMPC touches the wall. Both laps are drawn from saved telemetry at the same simulation time.*

**Videos.** The [v1.0.0 release](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/v1.0.0) has this lap as GIFs: [the whole lap at 4× speed](https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/v1.0.0/phase1_austin_full_lap.gif) and [the first corner at half speed](https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/v1.0.0/phase1_austin_turn1_slow.gif). The [results-v1 release](https://github.com/brian-xue/residual-rl-mpc-racing/releases/tag/results-v1) has lap GIFs of the *early* controllers from stages 1–5, for example [three controllers racing at low friction](https://github.com/brian-xue/residual-rl-mpc-racing/releases/download/results-v1/results_st_pacejka-residual-lap_time.gif).

## Limitations

- **Simulation only.** One vehicle model, one tire law, no sensor noise, constant friction over a lap, and no roll or lateral load transfer. Nothing here has run on a real car.
- **The advantage is narrow.** On the unseen tracks, SlipMPC's five unsafe laps are all at μ/μ₀ 0.6 and come from three places on two tracks. In that test, neither controller had an unsafe lap at 0.65 or above.
- **Laps are not independent.** The simulator is deterministic, and laps from different starts meet the same corners. Zero failures is a count, not a safety guarantee.
- **It is not reliable below the training range.** At μ/μ₀ 0.55 the three seeds had 17, 2 and 5 unsafe laps of 29, and SlipMPC had 29.
- **The speed plan is conservative.** Because friction is never estimated, the car leaves grip unused on a good road.
- **All 22 tracks have been used.** The next final test needs new ones.

## Roadmap

Phases I to IV and Phases V-A to V-C are done. What comes after them is a direction to explore, not a commitment.

**Phase I: Robust racing under model mismatch (completed).** Stages 1 to 10 above.

**Phase II: Faster and more consistent racing (completed).** The car already lapped within about 0.2% of its cautious plan's time, so faster laps had to come from a better plan. On the Phase I line, no plan above 8.4 m/s stayed as safe on the development tracks: most of the extra failures were cars that a disturbance pushed into a wall close to the line. On a line with at least 35 cm of room at every wall, the same car, MPC and network drove 12 m/s within all limits on ten tracks, about 10% faster. The [final test](docs/phase2_step5.md) confirmed the speed but not the safety, so the recommended controller has not changed. The [summary](docs/phase2_summary.md) has what worked, what did not, and what is still open.

**Phase III: A tool to debug controllers (completed).** The [debugging console](docs/console.md) shows what the MPC, the network and the car do at every moment. It drives all 5,684 saved failures of Phase II again, pushes the car, and branches a run to try another decision. A run and its branches can be kept in a file and checked again later. No controller changed. The [summary](docs/phase3_summary.md) has what was checked and what is missing.

**Phase IV-A: When does the network help, and when does it hurt? (analysis completed).** 3,000 saved runs were driven again with the network's correction switched off, halved or taken from another policy from one moment on. With the best policy, it saves about eight times as many pushed cars as it loses, and most of the cars that still fail would fail without it as well. Even with perfect hindsight, switching it off or down after a push would save only a fifth of the failed ones, no more than a small nudge chosen in the same way. So a controller that does that is [not worth building now](docs/phase4a.md).

**Phase IV-B: How fast does the chance to intervene go away? (analysis completed).** The same pushes with the change made 0 to 200 ms after the push. About 40% of what another correction could save is gone within 50 ms, before a controller can notice anything. Most of what could be saved at 0 ms, a small steering nudge saves as well. After that the steering is already turning as fast as it can, so another correction from the network arrives late. The danger is visible at 50 ms, but not which correction would be better. So an online choice between them is [not justified, and Phase IV ends here](docs/phase4b.md).

**Phase V-A: The same driving with less computing (completed).** A lap is computed up to 1.76 times as fast, and driving no longer needs PyTorch. A faster implementation of SlipMPC drives by default. In 6,814 hard cases it gave the same runs to the last bit. The network can now be evaluated in NumPy. That changes the last digits, so it is a choice and not the default. The [report](docs/phase5a.md) has what was measured and compared, and what takes the time now.

**Phase V-B: The MPC's solver (completed, nothing adopted yet).** In 98% of the control steps no limit of the MPC matters. If it first solves its problem without them, in 6 µs, checks every limit, and asks the solver OSQP only for the rest, a lap is computed 2.5 to 3.0 times as fast. All correctness criteria are met, and one of 6,814 hard cases ends differently. The slowest steps do not get faster, so by the rule fixed beforehand it is an option (`--mpc-backend equality`) and not the default. Starting OSQP from a shifted plan gains little on its own and nothing on top. The [report](docs/phase5b.md) has the proof, the comparisons and what takes the time now.

**Phase V-C: The vehicle model inside the MPC (completed, nothing adopted yet).** Linearising and discretising it took 60% of what was left. The model is a chain with a single coupled 2 × 2 block, so the same matrices have a closed form that takes 2 µs instead of 160 and is exact to the last digits. Laps are computed 2.6 to 2.8 times as fast as with `equality`, and 3.5 to 4.1 times without the network. No outcome changed in 7,214 runs. The slowest steps stay slow, because the solver makes them slow. Both versions are options (`--mpc-backend structured-fused`). The [report](docs/phase5c.md) has the mathematics, what did not work, and why there is nothing left to gain here.

**Later: A small racing game and simulation engine (not started).** The simulation side of the console works without its page, so a game can build on it.
- A backend that runs in real time, on the controller interface, telemetry and replay of Phase I.
- Human and autonomous driving, and controller-versus-controller races.
- Richer visualization.
- Possibly several cars on track, with overtaking.

## Documentation

- [Research journey](docs/research_journey.md): what was tried, in order, and why
- [Results](docs/results.md): numbers by test, with definitions
- [Phase II summary](docs/phase2_summary.md): how to drive faster, what it costs, and what did not work
- [Reproducing](docs/reproducing.md): install, run, compare, record, check the baseline, retrain
- [Architecture](docs/architecture.md): the parts, and how to add a controller
- [Phase III summary](docs/phase3_summary.md): what the debugging console does, how it was checked, what is missing
- [Debugging console](docs/console.md): the guide. Watch a controller, step through a failure, push the car, branch, compare
- [Phase IV-A](docs/phase4a.md): when the network's correction helps and when it hurts, from 28,000 branched runs
- [Phase IV-B](docs/phase4b.md): how fast the chance to intervene goes away after a push, from 47,000 branched runs
- [Phase V-A](docs/phase5a.md): the same driving with less computing, measured before and after
- [Phase V-B](docs/phase5b.md): the MPC's problem solved without its limits first, what it gains and why it is not the default
- [Phase V-C](docs/phase5c.md): the vehicle model inside the MPC in closed form, and how far that goes
- [Driving without PyTorch](docs/inference.md): the smaller installation, and the policy in your own program
- [Documentation index](docs/README.md): all experiment records by stage and topic, and a glossary of controller names
- Former READMEs: [linear tires](docs/history/linear_tire_study.md), [Pacejka stage](docs/history/pacejka_stage.md)

## License

MIT, see [LICENSE](LICENSE). The simulator is [Gym-Khana](https://pypi.org/project/gymkhana/), and the track maps come from [F1TENTH_Racetracks](https://github.com/TeoIlie/F1TENTH_Racetracks).
