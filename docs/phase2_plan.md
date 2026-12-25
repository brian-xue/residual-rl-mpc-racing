# Phase II — Faster and more consistent laps

**Revised proposal · 23 December 2026**  
**Current scope:** Steps 0 and 1. Stop after the validation report and recommend the next experiment. Steps 2–5 are options for later work. *(Added on 24 December: steps 1.5, 2A-0 and 2A-1 followed on request, see the [decision summary](phase2_decision_summary.md), and then a first small test of another line, [step 2B-0](phase2_step2b0.md), repeated on the [validation tracks](phase2_step2b0_val.md). After these came [three lines at four top speeds](phase2_step2b1.md) and a study of [recovery after a push](phase2_step2c0.md), with a [second summary](phase2_decision_summary_2.md), and then a test of [steering planned anew every 50 ms](phase2_step2c1.md), with a [third](phase2_decision_summary_3.md). The [final evaluation](phase2_step5.md) (step 5) ended Phase II on 25 December. Closed-loop adaptation, the rest of step 2B and steps 3 and 4 were not started, see the [summary](phase2_summary.md).)* The exploratory numbers in the appendix informed the design. No formal Phase II result is claimed here.

**Goal.** Beat the frozen Phase I controller on lap time across μ/μ₀ = 0.6–1.0 while preserving safety and measuring consistency. The main question is whether the learned steering correction lets the car safely use a faster speed profile than SlipMPC alone.

## Why revise the original plan?

| Issue | Why it matters | Revision |
|---|---|---|
| Five similar laps can hide fragile control | A deterministic car can settle into a repeatable trajectory and still fail after a small disturbance. | Measure safety, flying-lap spread and disturbance recovery separately. |
| Acceleration and braking changed together | A faster corner exit and a later braking point create different risks. | Sweep the limits independently and record which constraints actually bind. |
| One winning plan hides the controller’s contribution | Two controllers can be equally fast on a conservative profile yet tolerate very different speeds. | Compare identical plans and each controller’s fastest eligible plan. |
| Starting energy depends on the plan | A higher initial speed can buy time before the first corner. Changing the line can also move the start. | Add continuous flying laps with fixed physical gates. Keep standard starts for regression and safety. |
| Average friction error hides dangerous bursts | At 20 Hz, twelve consecutive high readings last 0.6 s. At 12 m/s the car covers 7.2 m in that interval. | Measure sustained overestimates near braking zones and how long the planner acts on them. |
| A minimum-curvature line can be slow | A longer path or poor exit can outweigh a gentler turn. | Evaluate minimum-time lines under the new limits alongside friction adaptation. |
| Algorithm choices were constrained too early | Accurate tracking says little about the quality of the target. Phase I tested one particular acceleration policy. | Keep MPCC and constrained longitudinal learning available for targeted comparisons. |

## Evaluation contract

### References and tracks

Keep `configs/phase1.yaml`, `baselines/phase1/`, the plant, MPC weights, actuator model and original checkpoints unchanged. Use a separate Phase II config and output directory. The default demonstration uses seed 2. For inference, use all three frozen steering policies, each paired with its own Phase I seed. Keep the acceleration residual and its observed previous value at zero.

| Split | Use |
|---|---|
| Austin, Catalunya, Silverstone, Spielberg | Development, instrumentation and ranking |
| Six Phase I validation tracks | Candidate selection and confirmation under a predeclared rule |
| Montreal and Shanghai, both directions | Final test on two new geometries, four directions |
| Ten Phase I test tracks in reverse | Separate final test of direction transfer on familiar geometry |

Freeze the split, starts, disturbances, software versions, controller settings and scoring script before collecting ranked results. Keep the final tracks out of tuning, including line-generator tuning. Test reverse driving and missing-line support on development maps. The two directions of one map share geometry. Report them together by map and separately by direction.

### What counts as improvement?

1. **Safety.** A safe lap finishes on track with no solver failure and maximum absolute lateral error ≤ 0.5 m under the existing Phase I convention. Record spins, wall contacts, off-track events, solver failures, timeouts and tracking violations separately. For each RL seed and each main friction level, require no more unsafe laps than the matched Phase I reference. Show newly lost and newly rescued scenarios separately. Record recurring failure locations.
2. **Disturbances.** Keep the Phase I P2 test at 3 s with maximum lateral, heading and speed offsets of 0.2 m, 0.10 rad and 0.5 m/s. Pair identical draws. Allow at most a 1 percentage point increase per seed against Phase I over the split. Report counts and rates by friction, especially 0.6. Predeclare the draw count, eligibility checks and handling of invalid starts. A small observed gap alone cannot establish statistical equivalence.
   *Revised before step 1:* there are two sets, each with its own Phase I reference and the same 1 point limit. P2-screened is the main comparison of recovery. P2-raw is a separate requirement on the whole system. A plan that fails only P2-raw is reported as a speed–robustness trade-off and cannot replace the baseline ([details](phase2_benchmark.md#two-sets-of-disturbed-starts)).
3. **Pace.** Compare safe paired runs. Report seconds saved and percentage gain, positive for faster laps, as 100 × (T_ref − T_candidate) / T_ref. Average within each track and friction first, then weight tracks and friction levels equally. Report coverage, exclusions and failures alongside every gain. No gain below 1% counts as progress. Retire qualifying-lap scores because the requested plan changes.
4. **Consistency.** For each track, grip and seed, report spread across starts, worst lap, and within-run standard deviation and coefficient of variation over five flying laps. Report failed stints separately. Claim improved consistency only when the observed spread and worst-case performance support it. Flag any faster candidate that makes either worse.
5. **Recovery.** On a fixed subset of P2 scenarios, continue to the next full-lap finish. Compare disturbed and undisturbed runs of the same controller from the same position. Report time lost, recovery time and unrecovered cases. Define recovery before testing, for example a return to a fixed error band for a sustained interval. Keep failures visible even when a time loss cannot be computed.

Main grip ratios are 0.60, 0.65, 0.80 and 1.00. Report 0.55 separately as stress. Count distinct tracks and corners as well as laps. Repeated starts and consecutive laps share much of the same trajectory.

## Step 0 — Build and verify the benchmark

- Support single-lap regression, P2 disturbances, multi-lap stints, reverse driving and sector timing. Export a scenario manifest, per-lap results, failure locations and optional traces.
- For the single-lap grid, freeze three physical start positions per track from the reference. Use the existing trim procedure and log initial speed and state. A shared position with plan-specific speed is a matched scenario, not an identical initial state.
- For pace confirmation, drive one warm-up lap followed by five timed flying laps. Preserve vehicle, actuator, controller and estimator state across crossings. Use the same physical start/finish gate, direction check and interpolated crossing time for all plans. Preserve failed warm-ups and incomplete stints in the safety report. Use one common physical start per track for these stints.
- Verify that reversing a track updates heading, signed curvature, progress, wall sides, speed passes and timing gates. Validate line generation by withholding supplied lines on the four development maps. Check closure, vehicle footprint, clearance and stable curvature. Target planned time no more than 1.5% slower than the supplied line per track. Investigate misses before relying on generated lines. A faster feasible line is acceptable.
- Verify that sector times sum to lap time, laps do not reset controller state, and timing does not count start-line jitter. Check that the simulator’s timeout permits six continuous laps.

**Exit checks.** Run the existing full Phase I baseline check and require zero difference on the reference platform. Document any platform discrepancy before ranking plans. Run the Phase II harness with unchanged Phase I settings and reconcile its single-lap outputs with the original runner. Isolate optional reverse and line tools from the forward sweep if they need more work.

## Step 1 — Find the fastest reliable fixed plan

### 1A. Separate straight-line limits

Hold the racing line, friction ellipse and lateral cap at the exact Phase I settings. Vary these planner parameters independently.

| Parameter | Values |
|---|---|
| Top speed (m/s) | 8.4, 10, 12, 14 |
| Acceleration magnitude (m/s²) | 4.0, 4.94 |
| Braking magnitude (m/s²) | 4.0, 4.94 |

Use the exact cap value for the nominal 4.94 setting and record it. Confirm the two longitudinal passes actually use separate limits. Audit planner requests, SlipMPC constraints, acceleration slew limits, actuator commands, motor capability above 7.3 m/s and realized acceleration. Keep downstream limits fixed. If a planner setting also changes MPC behavior through a shared parameter, isolate it or label the coupled intervention explicitly.

The main development grid has 16 plans × 4 tracks × 4 grip ratios × 3 starts × 4 controller variants = **3,072 single laps**, including the Phase I plan. The four variants are SlipMPC once and three frozen residual seeds. P2, stress, validation and multi-lap runs are additional. Log policy inputs outside the observed training range. Compare acceleration-only, braking-only and combined changes at each top speed.

### 1B. Compare performance and robustness

- **Same plan.** Compare each residual seed with SlipMPC at every plan. Show cases where only one finishes safely. Plot pace against failure rate with one point per controller and plan.
- **Fastest eligible plan.** Use a common safety budget for a fair controller comparison. Require SlipMPC to meet the same Phase I safety and P2 limits against each reference seed. Report its own-baseline changes separately. If no tested plan qualifies, state that the grid did not establish a safe optimum.
- **Selection.** Rank development candidates passing the main safety gate by worst-seed paired gain. Screen P2 and flying laps in that order. Send up to three eligible plans per controller family to validation, including the fastest eligible 10 m/s option where available. Freeze this shortlist before validation. Use a single deployable plan across friction levels and RL seeds. Per-grip optima are diagnostic only.
- **Decision.** On validation, require both safety gates, no increase in failed stints and at least 5% mean flying-lap improvement for every seed over matched Phase I. Use mean time across five laps per completed stint, paired on jointly completed stints. Flag missing track–grip pairs as insufficient evidence. Among passing plans maximize worst-seed gain, breaking ties by lower P2 failure rate and then lower top speed. Keep Phase I if none passes. Always include the 10 m/s comparison and distinguish validation selection from final testing.

### 1C. Explain where the time went

Set sector gates on the development maps before comparing traces. Keep them fixed across controllers and future lines. For each straight and corner record entry, minimum, apex and exit speed, braking onset, acceleration onset, wall clearance, tire utilization where available, saturation, sector time and cumulative time delta. Compare planned and realized gains. Identify losses associated with early braking, motor limits, tracking errors or inadequate exit speed. Treat causal explanations as hypotheses until isolated by a controlled change.

**Stop and review.** Deliver the benchmark checks, manifest, safety and pace tables, controller frontiers, sector plots, failure map and recommended configuration. State whether the residual supports more aggressive plans, how consistent the gain is, and which remaining bottleneck is worth investigating. Do not tune on the final tracks.

## Step 2 — Compare two sources of further gain

Choose the order after Step 1. The two studies can proceed independently. Measure each gain against the selected Step 1 plan. Re-evaluate the combination because gains can overlap.

### 2A. Estimate grip and adapt the speed plan

Start with the lowest assumed grip. Increase the plan only when measured motion supplies enough evidence. Test whether conservative driving generates sufficient excitation in the first place. Report time to first useful estimate and the fraction of a lap spent without reliable evidence. Evaluate a calibrated lower confidence bound or lower quantile and a fallback to the fixed plan.

**Offline test.** Use held-out development tracks and causal measurements. Ground-truth friction is for scoring only. Check for leakage through initialization, map identity and logged simulator channels. Retain the original screening rule at 0.60 and 0.65 separately. Overestimates above 0.05 must occur on fewer than 1% of planner-use steps. Report the denominator, estimate availability, longest overestimate, affected laps, braking-zone exposure and duration of elevated commands after a bad estimate. An estimator that never activates cannot establish a benefit.

**Closed-loop test.** Compare fixed, estimated and true-grip planning under the same limits. The true-grip version is an oracle reference for this planner. Check replanning feasibility from the current speed, especially before braking. Require the safety gates at each grip and at least 3% gain over Step 1 at both 0.8 and 1.0. Test abrupt grip decreases separately and report detection latency, plan response and recovery. Restrict claims to constant friction until changing-grip tests support a broader claim.

### 2B. Optimize the line for time

Evaluate a minimum-time search using the new longitudinal limits and the same footprint and clearance constraints. Compare the supplied line, minimum-curvature line and time-optimized line at fixed planner limits. Examine late apexes, linked corners and exit speed onto long straights. Use fixed physical timing gates and report wall clearance alongside line-relative tracking errors. Advance to driving trials if predicted mean improvement reaches 1%. The preliminary curvature search gives no upper bound on this opportunity.

## Step 3 — Combine only the changes that earned their place

Test corner-specific margins if a few corners constrain the whole profile. Compare the Step 1 reference, each isolated change and the combined system. Check whether gains persist after accounting for longer paths, extra braking, adaptation delays and disturbed starts.

## Step 4 — Targeted controller experiments

- **MPCC.** Consider an independent benchmark when joint path and speed optimization looks promising, even with accurate tracking. Compare under the same vehicle limits, track boundaries and timing budget. Report solver latency and deadline misses.
- **Learning.** Diagnose frozen-policy failures against matched SlipMPC and a true-grip reference before retraining. Keep frozen steering as the baseline. If traces identify a longitudinal opportunity, test braking-only or feasibility-constrained corrections as separate arms. Measure actual constraint violations and compare with a planner-only change that targets the same gain.

## Step 5 — Freeze and evaluate once

Freeze configuration, checkpoints, map and line generation, selection rules, timing gates and analysis before final driving. Evaluate the selected system and frozen references once under the predeclared protocol. Publish both geometry groups separately, including failures and deviations. Archive results beside Phase I even if the candidate fails. Promote a new default only if it meets the declared criteria.

**Limits.** The simulator lacks aerodynamic drag, sensor noise and lateral load transfer. Report simulated gains at the selected speed and at 10 m/s. New tire or vehicle models, multi-car racing and game development remain outside this phase.

---

# Appendix — Exploratory evidence from the original proposal

The following figures come from the first draft of this plan. The probe laps were repeated once with identical results; nothing here has been confirmed on fresh conditions. The four development tracks and one residual seed informed the design. They cannot confirm the revised protocol.

## Where the time is

The car already drives its plan to within about 0.2%. A faster plan is therefore the first opportunity to test, and the plan has four limits: top speed, braking and acceleration, cornering, and the line.

### If only the plan changes

Change in *planned* lap time against Phase I (8.4 m/s, 4 m/s² braking and acceleration, 4.94 m/s² cornering). Nothing is driven here.

| Change | Austin | Catalunya | Silverstone | Spielberg |
| --- | --- | --- | --- | --- |
| Top speed 10 m/s | −4.7% | −5.6% | −7.3% | −7.9% |
| Top speed 12 m/s | −7.4% | −8.9% | −11.4% | −12.9% |
| Braking and acceleration 4.94 m/s² | −1.3% | −0.9% | −0.7% | −0.8% |
| Both, 10 m/s | −6.4% | −7.0% | −8.4% | −9.2% |
| Both, 12 m/s | −9.5% | −10.7% | −13.0% | −14.8% |
| Corner cap 90% instead of 80% of the grip at 0.6 | −3.0% | −2.8% | −2.1% | −2.0% |
| New line, as far from the centerline as the Phase I line goes | +1.5% | −1.0% | −0.8% | +0.6% |
| New line, center of the car up to the track edge | −0.9% | −2.7% | −1.7% | 0.0% |
| *Known friction 0.8, all limits at 80% of grip, 10 m/s* | −15.4% | −15.3% | −15.5% | −15.6% |
| *Known friction 1.0, all limits at 80% of grip, 10 m/s* | −20.9% | −20.2% | −19.2% | −19.1% |

- **Top speed is the largest limit that needs no friction knowledge.** The car spends 42–62% of these laps at 8.4 m/s. The value came from Phase I's small step up from 8.0; it is not a limit of the simulated car, whose model allows 20 m/s.
- **4 m/s² of braking and acceleration is below the 4.94 already used in corners.** Raising it to the same share of grip costs no extra assumption about friction.
- **This minimum-curvature search yielded smaller gains, about 1%, and up to 2–3% if the car uses the track edge.** This was a simple minimum-curvature search, not a minimum-time one. It even loses time on some tracks, so minimum-time optimization remains an open question. Driving nearer the edge also leaves less room for error.
- **Friction is the largest reserve.** Compared with the "both, 10 m/s" plan, knowing it would be worth another 7–10% at 0.8 and 11–15% at 1.0. Phase I put it at 2–4%, because the top speed and the braking limit then hid most of it.

### A few driven laps

Four tracks, one start each, both controllers frozen: 144 laps. Lap time is the mean over tracks, against the same controller on the Phase I plan; only safe laps count.

| Plan | Residual s2: safe at 1.0 / 0.8 / 0.6 | faster by (0.6) | SlipMPC: safe at 1.0 / 0.8 / 0.6 |
| --- | --- | --- | --- |
| Phase I | 4 / 4 / 4 of 4 | – | 4 / 4 / 3 |
| Top speed 9 m/s | 4 / 4 / 4 | 2.9% | 4 / 4 / 3 |
| Top speed 10 m/s | 4 / 4 / 4 | 6.4% | 4 / 4 / 3 |
| Braking and acceleration 4.94 m/s² | 4 / 4 / 4 | 0.9% | 4 / 4 / 2 |
| Both, 10 m/s | 4 / 4 / 4 | 7.7% | 4 / 4 / 1 |
| Corner cap at 90% | 4 / 4 / **1** | – | 4 / 4 / **0** |

- **The frozen residual held on every plan that kept the corner cap**, although it was trained at up to 8 m/s. Its largest distance from the line was 9 cm.
- **SlipMPC alone loses laps at 0.6 when braking gets harder.** The residual may matter more in Phase II than it did in Phase I.
- **Raising the corner cap alone failed in this probe.** At 0.6 it appears to be a binding limit.

One start, one seed and four familiar tracks: enough to choose what to test first, not to conclude anything.

## Where the numbers come from

[opportunity.py](../results/analysis/phase2_planning/opportunity.py) (plan calculations, [output](../results/analysis/phase2_planning/opportunity.txt)) and [probe_laps.py](../results/analysis/phase2_planning/probe_laps.py) ([laps](../results/analysis/phase2_planning/probe_laps.csv)). Each takes about a minute and a half or less:

```bash
uv run python results/analysis/phase2_planning/opportunity.py
```

```bash
uv run python results/analysis/phase2_planning/probe_laps.py runs/probe_laps.csv
```
