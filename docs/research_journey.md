# Research journey

How the project got from a feasibility pilot to the current controller, and what a faster plan would cost, in eleven stages. Each stage says what the problem was, what was tried, what happened, and why the next step followed. The numbers are only the ones needed to follow the argument. The full tables are in the linked reports, and [results.md](results.md) explains which numbers may be compared with each other.

**Status labels:** *confirmed* = the finding held again on starts, tracks or seeds that were not used to reach it; *tested once* = a planned test, usually with criteria fixed beforehand, but not repeated on fresh conditions; *diagnostic* = analysis of existing laps, or replays of them, without retraining; *exploratory* = chosen or noticed after looking at the results; *superseded* = still a valid record, but later work replaced the conclusion.

## The thread: who is responsible for what

Three components can decide how the car drives: the **speed planner** (how fast to be at each point), the **MPC** (how to follow the line and the plan) and the **learned policy** (corrections). Most stages moved a responsibility from one to another.

| Stage | Speed planner | MPC | Learned policy |
| --- | --- | --- | --- |
| 1 Linear tires | corner speed from a_lat | steering | steering correction |
| 2–3 Pacejka, better control | adds the friction ellipse | steering **and acceleration**, with slip limits | – |
| 4–5 Dual residual | target speed | steering only (kinematic) | steering **and acceleration** |
| 6 Arm R | target speed | steering and acceleration, slip limits | corrects both |
| 7 Low friction | (slowing down looks like the best lever) | unchanged | history observations do not help |
| 8 Capped plan | **safety margin for low grip** | unchanged | acceleration acts as an undeclared speed plan |
| 9–10 Current | margin **and** top speed | steering and acceleration | **steering correction only** |
| 11 Phase II | higher top speed on a line with room (tested, not adopted) | unchanged | unchanged |

The learned part ended up with less authority than it had in the middle of the project, and the system had fewer failures. The largest safety gain and most of the later speed gain came from decisions that can be written in the planner's configuration. What stayed with the policy is a small steering correction that a retuned MPC did not reproduce.

---

## 1. Linear tires: can a correction help at all?

- **Problem.** A path-tracking MPC with a kinematic model knows nothing about tires. When friction differs from what it was set up for, it tracks badly.
- **Hypothesis.** A small additive steering correction can recover the loss: either a formula (K·v²·κ, an understeer compensation) or a policy trained with PPO.
- **Observed.** On Austin, the fastest qualifying lap at μ/μ₀ 0.6 went from 86.7 s to 62.7 s with K·v²·κ alone. Formula plus RL residual qualified all 72 sweep laps on four tracks.
- **Learned.** The idea works, but the simulator was too easy. With linear tires, "low friction" only means softer tires: the car could still corner at 3.4 g at μ/μ₀ 0.6. On a second plant with tires that do saturate (STD, exploratory), the same formula made things worse.
- **Next.** A plant where grip can run out.

*Superseded as a statement about grip. Record: [linear_tire_study.md](history/linear_tire_study.md).*

## 2. Saturating tires: the same controllers spin

- **Problem.** Robustness results without a grip limit say little about racing.
- **Hypothesis.** With Pacejka tires and a friction circle, the failures become the ones a real car has: spins and understeer.
- **Observed.** Every controller without slip limits spun on Austin. In the 18-lap sweep, the pilot controllers qualified 0 laps and spun 17 times. The typical failure is snap oversteer at turn-in, while still braking: weight moves forward, and the rear tires saturate first.
- **Learned.** The K·v²·κ formula could not fix this, because more steering does not help a tire that is already at its limit. Braking and cornering have to be planned together.
- **Next.** Give the planner and the MPC a notion of grip.

*Tested once (Austin). Record: [pacejka_stage.md](history/pacejka_stage.md).*

## 3. Stronger model-based control

- **Problem.** The plan asked for full braking and full cornering at once, and the MPC could not see slip angles.
- **Hypothesis.** A friction-ellipse speed plan plus an MPC with sideslip and yaw rate as states, and soft limits on slip angle (**SlipMPC**), removes the spins without learning.
- **Observed.** On Austin, spins fell from 17 to 3 of 18, and SlipMPC with the ellipse plan ("S-E") qualified 8 laps, against 4 for the best kinematic controller. At μ/μ₀ 0.6 its fastest qualifying lap was 62.9 s against 74.5 s.
- **Learned.** The remaining failures were different: the car stayed stable but ran wide into walls at corner exits. Adding K·v²·κ on top of SlipMPC brought the spins back, because the term is added after the MPC and so bypasses its slip limits. That became the main worry about putting anything learned on top of SlipMPC.
- **Next.** In parallel, see how far learning gets on the simpler kinematic MPC.

*Confirmed on three other tracks. S-E is still the baseline and the base controller today. Record: [pacejka_stage.md](history/pacejka_stage.md).*

## 4. Residual RL: steering, then steering and acceleration

- **Problem.** SlipMPC assumes nominal friction and its horizon is only 1 s. A policy trained over many frictions might do better.
- **Hypothesis.** A steering residual on the kinematic MPC can learn to avoid the turn-in spin; adding an acceleration residual lets it slow down where needed.
- **Observed.** The steering residual set the fastest qualifying laps on Austin (55.6 s at μ₀). The dual-channel policy qualified 14 of 18 laps on Austin and 16 of 18 on Catalunya, and then **0 of 18 on Spielberg and on Silverstone**.
- **Learned.** It had learned a constant steering offset on straights. That is harmless where walls are far away, and fatal where the line passes about 10 cm from one.
- **Next.** Let the policy see the walls.

*Superseded by stages 5 and 6. Record: [pacejka_stage.md](history/pacejka_stage.md).*

## 5. Wall observations, several seeds, several tracks

- **Problem.** Was the failure on new tracks caused by missing information, by training on one track, or by luck?
- **Hypotheses.** (a) Wall distances in the observation fix it. (b) Results hold over training seeds. (c) Training on three tracks helps on the fourth.
- **Observed.**
  - (a) Total qualifying laps rose from 30 to 40 of 72, level with S-E's 39.
  - (b) They did not hold: the same setup gave 58 to 119 qualifying laps of 144 over five seeds.
  - (c) Multi-track training was ambiguous in both folds.
- **Learned.** With one seed, most of the earlier comparisons between policies were inside the noise. Choosing the checkpoint on four Austin laps was part of the problem. From here on every learned controller has at least three seeds, except in short pilots, and a fixed selection protocol.
- **Next.** The policies were spending their effort on relearning what SlipMPC already does. Put the residual on SlipMPC.

*(b) Confirmed: the spread is large. (a) One training seed. (c) Tested once, ambiguous. Records: [rl_analysis.md](rl_analysis.md), [multiseed](../results/analysis/multiseed/REPORT.md), [multitrack](../results/analysis/multitrack/REPORT.md).*

## 6. SlipMPC plus RL: arm R

- **Problem.** SlipMPC is consistent but runs wide; the learned policies are fast but unreliable.
- **Hypothesis.** A dual residual on SlipMPC (**arm R**) combines them. The alternative, **arm P′**, lets the policy only scale the speed reference inside the MPC, so that every command still respects the MPC's constraints.
- **Observed.** Arm R qualified 128, 128 and 127 of 144 laps over three seeds, against 79 for S-E. The seed spread dropped from 33 laps to 1. P′ was worse than S-E (median 46): it became safe but too slow.
- **Learned.** A good base controller makes learning repeatable. The worry from stage 3 did not come true: arm R spent less time beyond the slip limits than SlipMPC alone. All of its remaining failures were at μ/μ₀ 0.6–0.7. Training on three tracks had nothing left to fix, so the Austin-only policy was kept.
- **Next.** The low-friction failures.

*Tested once, with three seeds and a decision rule fixed beforehand. The arm R checkpoints are the ones still in use. Record: [slip_rl_plan.md](slip_rl_plan.md).*

## 7. Why does it still fail at low friction?

Four questions, answered in different ways. Only the first involved retraining policies; the other three are diagnostic work on existing controllers and laps.

| Hypothesis | How it was examined | Result |
| --- | --- | --- |
| The policy lacks information. Give it a short history so it can infer friction. | **Retrained**, three seeds, plus a control without past frames | A probe could read friction from the history well (R² 0.83 on a track left out of its fit, during hard cornering), but the retrained policy did not turn that into fewer failures: median 24 at low friction, against 14 for arm R and 14 for the control. |
| The plant is too simple; use a multi-body model. | Model comparison and a few laps with SlipMPC; no policy was trained or tested on it | No case for switching. Its extra mismatch was mostly one wrong stiffness constant. |
| The reward is wrong. | Offline analysis of existing laps; **none of the proposed terms was trained** | No evidence for the proposed terms. The sideslip measure already in the reward flagged all 9 spins, with a median lead of about 3 s. Whether a new term would change what a policy learns is untested. |
| The failures can be recovered once the warning comes. | Replays of the 44 failed laps with another controller or a fixed correction taking over | Walls often, spins rarely. Slowing down with knowledge of the *true* friction, which no real controller here has, saved 27 of 35 wall laps and 1 of 9 spins. A constant correction within the policy's range, held for 1 s and picked in hindsight from 15, saved 16 of 35 and 0 of 9. |

- **Learned.** History observations did not improve performance. The failure analysis suggested that reducing speed earlier was more promising than additional reward shaping, and the speed target belongs to the planner. The replays tried few actions, for a short time, so they do not show that a spin is unavoidable at the warning, or that a retrained policy could not learn to slow down before it.
- **Next.** Change the plan, not the policy.

*History: tested once, negative. Plant, reward and recoverability: diagnostic. Records: [history_mu_plan.md](history_mu_plan.md), [plant_reward_audit.md](plant_reward_audit.md).*

## 8. A cautious plan, and what the acceleration residual was really doing

- **Problem.** The plan used the same corner speed whatever the grip.
- **Hypothesis.** Capping the planned lateral acceleration at 80% of the grip at the lowest training friction (4.94 m/s² at μ/μ₀ 0.6) removes most failures without estimating friction.
- **Observed.**
  - Arm R's crashes fell from 44 to 4 of 432 laps, and S-E's from 58 to 4 of 144. No retraining was involved. The price: arm R's qualifying laps fell from 383 to 296, because they are judged against the faster plan.
  - Knowing the true friction would be worth 2–4% lap time. With simulated estimation errors about 2% is left, and errors on the optimistic side cause crashes. No real estimator was run.
  - In a short retraining pilot on the capped plan (two seeds), the fine-tuned policies pushed past it: 24 unsafe laps, against 6 for the frozen ones. Policies trained from scratch had 6 as well, with no clear gain.
  - The acceleration residual had no common purpose: two seeds used it to accelerate, one to brake. Where it gained time, it did so mostly by going faster than the planned top speed or by breaking the corner cap.
  - With the acceleration residual switched off, all three seeds had 0 unsafe laps of 176 each.
- **Learned.** The acceleration residual acted like a second, undeclared speed plan. A limiter could make it respect the cap, but then it kept only 62% of the gain, short of the required two thirds.
- **Next.** If more speed is wanted, ask for it in the planner.

*The cap (with arm R) and the acceleration findings: confirmed on fresh starts, same four tracks. The retraining pilot: exploratory. Records: [plant_reward_audit.md](plant_reward_audit.md) sections 4–5, [fixed_cap_retrain_plan.md](fixed_cap_retrain_plan.md), [accel_scale_plan.md](accel_scale_plan.md), [accel_limiter_plan.md](accel_limiter_plan.md).*

## 9. Frozen steering residual, faster planner

- **Problem.** Recover the lap time that the acceleration residual had provided, openly.
- **Hypothesis.** Raising the planned top speed from 8.0 to 8.4 m/s, with the steering residual only, gives most of it safely.
- **Observed.** On fresh starts, 2.6–2.7% faster than S-E at 8.0 m/s for every seed. There were no unsafe laps apart from one badly chosen start position (mid-corner, wheels straight) from which nearly every lap hit the wall at once. SlipMPC alone at 8.4 m/s is also faster (2.4% in the earlier sweep), but it still fails at μ/μ₀ 0.6.
- **Learned.** Most of the speed comes from the planner. The steering residual adds only 0.2–0.3%; its main contribution is fewer failures at low friction.
- **Next.** Everything so far used four tracks. Test on tracks that no controller has driven.

*Confirmed on fresh starts, same four tracks. Record: [accel_limiter_plan.md](accel_limiter_plan.md).*

## 10. Unseen tracks and a retuned SlipMPC

- **Problem.** Does it hold elsewhere, and is SlipMPC a fair opponent if nobody retuned it for this plan?
- **Hypothesis.** The frozen residual is at least as safe as SlipMPC on new tracks. Criteria were fixed first, with six validation tracks and ten test tracks driven once.
- **Observed.** On the ten test tracks: no unsafe laps of 145 for any seed, against 5 for SlipMPC, on the same speed plan. Perturbed starts failed about half as often. The residual was 0.2–0.3% faster than SlipMPC. Of 64 SlipMPC settings, the tuning rule kept the published one.
- **Learned.** The residual transfers to these tracks without retraining. Its advantage on nominal starts is narrow: SlipMPC's five failures are at one friction level and at three places on two tracks. It also costs tracking accuracy and smoothness.
- **Next.** More training of the same kind is not justified: this test leaves no failures to fix. The open question is speed, which leads to Phase II.

*Confirmed on held-out tracks, in this simulator. Record: [generalization_plan.md](generalization_plan.md).*

## 11. Phase II: a faster plan needs a line with room

- **Problem.** The car follows its plan to within 0.2%. It can only get faster if the plan asks for more, and Phase I had shown how quickly that costs safety.
- **Hypothesis.** The frozen steering residual lets the car use a faster plan than SlipMPC alone, within limits on failures that are fixed first.
- **Observed.** On the Phase I line, no plan above 8.4 m/s stayed within the limits on the development tracks. Most of the additional failures were disturbed starts that ended at a wall close to the line. With a line that keeps 35 cm from every wall, the residual met every limit at 12 m/s on the ten tracks used for the choice, about 10% faster than Phase I. In the final test, on two new maps and ten known tracks in reverse, it was 9 to 12% faster, but two of three seeds missed a limit on the new maps, and one lost the car in two corners in reverse.
- **Learned.** Room to the walls was worth more than knowing the friction, which gives about 3%. But it only helps where the old line runs close to a wall, and nearly all tracks used for the choice had such a line. Where it has room already, only the cost of the speed is left. The residual makes a higher speed nearly usable: SlipMPC alone fails about three times as often at 12 m/s. A push that turns the car is the weakness of every faster plan, and steering planned anew every 50 ms did not remove it safely.
- **Next.** Phase II ends here, and the controller of stage 10 stays the default. 10 m/s on the same line met every limit in the final test too, but it was not the setting under test. It would need its own test on new tracks.

*Tested once on tracks that had no part in the choice: the gain in lap time held, the safety did not. Record: [phase2_summary.md](phase2_summary.md), with links to every step.*

---

## What did not work, in one place

| Idea | Why it was dropped |
| --- | --- |
| K·v²·κ on top of SlipMPC | bypasses the slip limits, brings spins back |
| Learned speed scale inside the MPC (P′) | drifts toward driving too slowly |
| Reward penalty for driving slower than the plan (stage 5, retrained) | fewer qualifying laps: median 58 of 144, against 91 |
| Training on three tracks | no clear gain on the held-out track, in either base controller |
| Observation history to infer friction | friction can be partly decoded from the network, but failures do not drop |
| Multi-body plant; reward terms for tire use, wall distance, total steering | not tried in training: the audit of existing laps gave no reason to |
| Fine-tuning on the capped plan | learns to overspeed the plan |
| Acceleration residual, scaled or limited | either breaks the cap or keeps less than the required two thirds of its gain |
| Retuning SlipMPC's weights | nothing clearly better than the published setting |
| 12 m/s on a line with room (Phase II) | faster on every track, but not as safe with every seed |

Phase II has [its own list](phase2_summary.md#what-did-not-work).
