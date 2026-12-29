# Documentation

New here? Read the [main README](../README.md), then the [research journey](research_journey.md).

| Overview | |
| --- | --- |
| [research_journey.md](research_journey.md) | The eleven stages: problem, hypothesis, observation, lesson |
| [results.md](results.md) | Headline results by protocol, definitions, what may be compared with what |
| [reproducing.md](reproducing.md) | Install, run, compare, record, check the baseline, retrain; what a fresh clone lacks |
| [architecture.md](architecture.md) | The parts of the code, the controller interface, design decisions |
| [telemetry.md](telemetry.md) | The saved-lap format |
| [inference.md](inference.md) | **Driving without PyTorch**, a guide: the light installation, the exported policies, how to use them in another program |
| [phase5c.md](phase5c.md) | **Phase V-C:** the vehicle model inside the MPC linearised and discretised in closed form: 2 µs instead of 160, laps 2.6 to 2.8 times as fast as with `equality`, as an option. What was tried and dropped, and why the slowest steps stay. The [plan with the derivation](phase5c_plan.md) |
| [phase5b.md](phase5b.md) | **Phase V-B:** the MPC's QP solved faster. First without its limits, OSQP only if one matters: laps 2.5 to 3.0 times as fast, as an option. A shifted start for OSQP, and why it does not help. The [plan with the proofs](phase5b_plan.md) |
| [phase5a.md](phase5a.md) | **Phase V-A:** the same driving with less computing. The faster MPC as the default, the first step without its wait, the policy without PyTorch: what each of them gains, and what was compared |
| [performance_baseline.md](performance_baseline.md) | **Performance baseline**, the measurement before Phase V-A: where the computing time of a control step and of a lap goes, what makes slow steps slow, and which optimisations would pay off |
| [phase4a.md](phase4a.md) | **Phase IV-A:** when the learned residual helps and when it hurts. The same runs with another residual from one moment on, and what an intervention could bring |
| [phase4b.md](phase4b.md) | **Phase IV-B:** how fast the chance for an intervention goes away after a push. The residual changed 0 to 200 ms after it, with steering nudges as the control, and why Phase IV concludes |
| [phase3_summary.md](phase3_summary.md) | **Phase III as a whole:** what the debugging console does, how it was checked, what is missing |
| [console.md](console.md) | **The debugging console**, a guide: watch a controller, step through a saved failure, push the car, try another decision, compare, keep the branches |
| [phase2_summary.md](phase2_summary.md) | **Phase II as a whole:** the recommendation, what made the car faster, what did not work, lessons, open points |
| [phase2_plan.md](phase2_plan.md) | Phase II plan: evaluation rules, steps, exploratory evidence |
| [phase2_benchmark.md](phase2_benchmark.md) | The Phase II benchmark: scenarios, timing, scores, rules, checks |
| [phase2_step1.md](phase2_step1.md) | Phase II, step 1: 16 speed plans. Phase I stays the baseline |
| [phase2_step15.md](phase2_step15.md) | Phase II, step 1.5: pushes while driving. Faster plans recover less often |
| [phase2_step2a0.md](phase2_step2a0.md) | Phase II, step 2A-0: a speed planner that knows the true friction |
| [phase2_step2a1.md](phase2_step2a1.md) | Phase II, step 2A-1: how well friction can be told from recorded laps |
| [phase2_decision_summary.md](phase2_decision_summary.md) | What steps 1 to 2A-1 say together, and what to do next |
| [phase2_step2b0.md](phase2_step2b0.md) | Phase II, step 2B-0: a line with more room to the walls. 10 m/s meets the rules on the development tracks |
| [phase2_step2b0_val.md](phase2_step2b0_val.md) | The same line rule on the validation tracks. The rules are met again; hits that turn the car are the open problem |
| [phase2_step2b1.md](phase2_step2b1.md) | Phase II, step 2B-1: three lines and four top speeds. With the residual, 12 m/s on a line with room meets every rule |
| [phase2_step2c0.md](phase2_step2c0.md) | Phase II, step 2C-0: what limits recovery from a push that turns the car, and what could have saved it |
| [phase2_decision_summary_2.md](phase2_decision_summary_2.md) | What steps 2B-1 and 2C-0 say together, and what to do next |
| [phase2_step2c1.md](phase2_step2c1.md) | Phase II, step 2C-1: steering planned anew every 50 ms while the car skids. It saves most of the cars but loses too many safe ones |
| [phase2_decision_summary_3.md](phase2_decision_summary_3.md) | What step 2C-1 means: no further recovery controller, conclude Phase II |
| [phase2_step5.md](phase2_step5.md) | Phase II, step 5: the final evaluation. 12 m/s on a line with room is faster everywhere but misses the rules, so Phase I stays the default |
| [releases/v1.0.0.md](releases/v1.0.0.md) | Notes of the Phase I release |

## Experiment records by stage

These are the original records. They were written at the time, so branch names, "next steps" and "best controller so far" are as of then. Most plans fixed their criteria before the runs and were not edited afterwards.

**Status:** *confirmed* = held again on starts, tracks or seeds not used to reach it; *tested once* = a planned test, not repeated on fresh conditions; *diagnostic* = analysis or replay of existing laps, no retraining; *exploratory* = chosen or noticed after looking; *superseded* = valid record, but a later stage replaced the conclusion.

| Stage | Record | Question | Status |
| --- | --- | --- | --- |
| 1 | [history/linear_tire_study.md](history/linear_tire_study.md) | Can a steering correction help a mismatched MPC? (linear tires; STD appendix) | superseded; appendix exploratory |
| 2–5 | [history/pacejka_stage.md](history/pacejka_stage.md) | The former main README: saturating tires, SlipMPC, first residual policies, Rust core | model-based part confirmed; RL ranking superseded |
| 5 | [rl_analysis.md](rl_analysis.md) | What did the first policies learn, and why do they fail? | diagnostic |
| 5 | [followup/REPORT.md](../results/analysis/followup/REPORT.md) | Follow-up checks: throughput, checkpoint choice, first friction probe | exploratory |
| 5 | [multiseed/REPORT.md](../results/analysis/multiseed/REPORT.md) | Do the results hold over seeds? | confirmed: large spread |
| 5 | [multitrack_plan.md](multitrack_plan.md), [multitrack/REPORT.md](../results/analysis/multitrack/REPORT.md) | Does training on three tracks help on a fourth? | ambiguous |
| 5 | [ares_sweep/REPORT.md](../results/analysis/ares_sweep/REPORT.md), [ares_validation/REPORT.md](../results/analysis/ares_validation/REPORT.md) | How much acceleration residual did the stage 5 policy need? | superseded by stage 8 |
| 6 | [slip_rl_plan.md](slip_rl_plan.md) | RL on SlipMPC: arms R and P′ | tested once, three seeds; **source of the current policy** |
| 7 | [history_mu_plan.md](history_mu_plan.md) | Can the policy infer friction from history? | tested once, three seeds: no |
| 7–8 | [plant_reward_audit.md](plant_reward_audit.md) | Better plant or reward? Recoverability; the capped plan | audits and recoverability diagnostic; **the cap confirmed** |
| 8 | [fixed_cap_retrain_plan.md](fixed_cap_retrain_plan.md) | Retrain on the capped plan? | exploratory pilot, 2 seeds; stopped |
| 8 | [accel_scale_plan.md](accel_scale_plan.md) | How much acceleration authority is needed? | confirmed: none needed |
| 8–9 | [accel_limiter_plan.md](accel_limiter_plan.md) | A limiter, or the planner? 8.4 m/s | **confirmed**; source of the current plan |
| 10 | [generalization_plan.md](generalization_plan.md) | Unseen tracks, start states, retuned SlipMPC | **confirmed**; current controller |

## By topic

| Topic | Read |
| --- | --- |
| Tires, plant, grip | [pacejka_stage.md](history/pacejka_stage.md), [plant_reward_audit.md](plant_reward_audit.md) section 1, [tires.py](../pilot/tires.py) |
| Speed planning | [plant_reward_audit.md](plant_reward_audit.md) sections 4–5, [accel_limiter_plan.md](accel_limiter_plan.md) |
| SlipMPC | [pacejka_stage.md](history/pacejka_stage.md), [slip_rl_plan.md](slip_rl_plan.md) Stage 0, [generalization_plan.md](generalization_plan.md) Experiment 3 |
| Policy, observation, reward | [slip_rl_plan.md](slip_rl_plan.md), [plant_reward_audit.md](plant_reward_audit.md) section 2, [residual_env.py](../pilot/residual_env.py) |
| Performance and Rust core | [phase5c.md](phase5c.md), [phase5b.md](phase5b.md), [phase5a.md](phase5a.md), [performance_baseline.md](performance_baseline.md), [performance_profile.md](performance_profile.md) (November, the stack of that time), [pilot_core/README.md](../pilot_core/README.md) |
| Analysis scripts | [results/analysis/README.md](../results/analysis/README.md) |

## Controller names

The records use short names.

| Name | Controller |
| --- | --- |
| nominal, P | kinematic MPC for steering, proportional speed control |
| +ff, K·v²·κ | plus the understeer formula, K = 0.03 |
| C | coupled kinematic MPC: steering and acceleration |
| **S** | SlipMPC: steering and acceleration, with slip limits |
| suffix **-E** | on the friction-ellipse speed plan |
| **S-E**, SE | SlipMPC on the ellipse plan: the model-based baseline |
| RL (δ), (δ, a), + wall | residual on the kinematic MPC: steering; steering and acceleration; with wall distances |
| **arm R**, R/s0–s2 | dual residual on S-E, three seeds. In [generalization_plan.md](generalization_plan.md) "R/s…" means its steering output only |
| arm P′ | learned speed scale inside SlipMPC |
| R-H, R-H-zero | arm R with observation history; the control whose history only repeats the current frame |
| R-MT, R-A3 | arm R trained on three tracks; Austin-trained, checkpoint chosen on three |
| c54 (and other c…) | alternative SlipMPC weights from the tuning |
| scale 0, k = 0 | arm R with the acceleration output off |
| v84, v84+steer | planner top speed 8.4 m/s; the same plus the steering residual: **the current controller** |

"README finding N" in the records refers to the numbered findings in [pacejka_stage.md](history/pacejka_stage.md).
