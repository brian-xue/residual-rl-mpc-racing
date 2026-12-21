# Audit before any change: a multi-body plant, and the reward

Branch `explore/history-window-mu`. **Status: the studies below are analysis only (no controller, reward or training change). Afterwards the fixed cautious plan was added as an opt-in setting (section 7).** The two audits are independent: neither uses the other's outputs.

**Questions.** Two ideas came out of reading another team's slides (MuJoCo car, MPCC vs PPO):
1. Our plant (ST + saturating Pacejka) differs from SlipMPC's model only at the grip limit. Would CommonRoad's multi-body model (MB, in Gym-Khana) give a more realistic mismatch, and so a stronger case for the residual?
2. Would new reward terms help with arm R's low-μ failures? Candidates: privileged tire utilization, a different progress normalization, total steering smoothness, wall clearance.

**Short answer: the evidence supports neither change as stated. A follow-up recoverability test (section 3) points to a lower speed target as the lever that works, and a whole-lap test with the true μ (section 4) confirms it: with arm R, crashes drop from 44 to 4 of 432 laps. A fixed cautious plan is just as safe without knowing μ; knowing μ exactly is worth 2–4 % lap time, and about 2 % with a realistic estimate (section 5).**
- MB's extra mismatch with our existing controller is mostly one wrong constant, the tire cornering stiffness (≈10× ours). A least-squares refit removes most of it. MB's best-known physics, lateral load transfer, does not reduce grip with Gym-Khana's tire model. And unchanged S-E does *better* on MB than on our plant.
- On the reward side, the current |β| hinge and SlipMPC's slack already flag every spin about 3 s ahead, as well as privileged tire utilization does. The policy observes β. So arm R's failures are not explained by a missing warning signal or by a reward that punishes slowing down.

Scripts: [`results/analysis/plant_audit/`](../results/analysis/plant_audit/) and [`results/analysis/reward_audit/`](../results/analysis/reward_audit/). Each folder's `report.txt` holds the full tables.

---

## 1. Vehicle-model audit

### 1.1 What MB is, and what it takes to use it

- **There is no F1TENTH parameter set for MB.** Gym-Khana ships MB parameters only for CommonRoad's full-size vehicle 1. The F1TENTH and STD sets lack about 35 of MB's parameters (suspension, roll centres, unsprung masses, tire vertical stiffness, camber coefficients…).
- For this audit I built one in [`plants.py`](../results/analysis/plant_audit/plants.py):
  - Froude scaling from vehicle 1 (length ×0.138, mass ×0.00305: stiffness ∝ m/L, damping ∝ m/√L, inertia ∝ mL²);
  - known F1TENTH values override the scaled ones (m, lf, lr, I_z, h = 0.074 m, track width 0.24 m);
  - wheel radius and inertia are STD's;
  - PAC2002 tires are taken from STD's F1TENTH set (**"mb"**), or set to ST's small-slip stiffness and μ₀ peak (**"mb_sttire"**). The second variant isolates multi-body structure from the tire parameters.
  - **Every number not in that override list is an assumption, and every MB result below depends on them.**
- **Friction:** MB, like STD, ignores `params["mu"]`. μ enters only through the PAC2002 peak coefficients `p_dy1` / `p_dx1`, which I scaled by μ/μ₀, keeping stiffness as our plant does.
- **Numerical stability** (`stability/`):
  - MB's fastest eigenvalue is 1,900–2,700 s⁻¹ (wheel spin and tire vertical dynamics), so RK4 needs dt ≤ 1 ms. At 10 ms and 5 ms it diverges. At 1 ms, step-steer error against a 0.25 ms reference is 4 mm (mb) or 1e-10 (mb_sttire); 0.5 ms is fully converged.
  - Our plant is stable at 10 ms (eigenvalues < 17 s⁻¹).
  - STD needs 1 ms, already noted in `configs/pilot_std.yaml`.
  - **Cost:** MB at 0.5 ms takes 0.36 s of CPU per simulated second in Python, about 240× our plant. A 3M-step training run would spend ≈ 15 CPU-hours in the plant alone; the Rust kernel supports ST only.
- **Compatibility:** the stack reads `state[:7]` as `[x, y, δ, v, ψ, r, β]`. In MB, index 3 is v_x and **index 6 is the roll angle**. Plugged in directly, the controller would read roll as sideslip, and so would the spin check — silently. `pilot.sim.set_plant` also rejects `"mb"`. For this audit, [`closed.py`](../results/analysis/plant_audit/closed.py) swaps the simulator for a stand-in that maps MB's state to those 7 elements and keeps Gym-Khana's 2-step steering FIFO. **Harness check:** with our own plant behind the stand-in, all 12 laps reproduce the native laps (outcomes identical, |Δe_y| ≤ 1e-9 m).

### 1.2 Steady-state handling (`steady/`)

Slow ramp steer at constant speed (3 and 6 m/s), μ/μ₀ 1.0 and 0.6.

| plant | small-steer a_y gain / nominal (6 m/s) | peak a_y μ 1.0 / 0.6 (6 m/s) [m/s²] | β at the peak (μ 1.0, 6 m/s) | max roll |
| --- | --- | --- | --- | --- |
| ST-Pacejka (ours) | 0.99 | 10.3 / 6.2 | −0.57 rad (rear lets go) | – |
| STD | 1.30 | 10.6 / 6.4 | +0.02 rad (front lets go) | – |
| MB | 1.29 | 10.5 / 6.2 | +0.03 rad (front lets go) | 5.6° |
| MB, ST-like tire | 1.18 | 8.0 / 5.5 | −0.13 rad | 4.2° |

- **The limit balance flips.** Our plant is rear-limited at the limit: it spins, which is most of arm R's failures. STD and MB with STD's tire are front-limited: they plow. With ST's tire stiffness put back (mb_sttire) the balance moves back toward ours. **So the failure *type* is set by the tire parameters, not by multi-body structure.** Changing the plant would change what the residual has to learn for reasons unrelated to realism.
- **Lateral load transfer does not cost grip here.** Gym-Khana's simplified PAC2002 makes both peak force and stiffness proportional to F_z (no `p_dy2` / `p_ky2` load sensitivity), so the axle force is the same whatever the left/right split: ratio exactly 1.000 for transfer of 0, 25 and 50 % at slip angles of 0.02–0.2 rad. MB's roll states and four wheels move loads around, but that does not reduce grip, which is the main reason one would want it.

### 1.3 SlipMPC's open-loop prediction error (`predict/`)

**Method.**
- **Inputs:** S-E's own commands from 6 Austin laps on our plant (a_lat 5 and 7, μ/μ₀ 1.0 / 0.8 / 0.6), cut into 3 s segments and replayed open loop on each plant.
- **Error windows:** every 0.1 s, from the plant's own state, SlipMPC's model (nominal μ₀ and linear stiffness, the exact equations of `SlipMPC.f`, checked to 0.0 difference) is rolled forward with the plant's realized steering and the commanded acceleration.
- **Excluded on purpose:** actuator effects. The errors are also **lower bounds**: the MPC itself uses a linearization of this model.
- **Refit:** per plant, only the two cornering stiffnesses are re-identified by least squares on μ = 1 data, as in the slides' "fitted bicycle model".

**Median position error after 0.4 s (8 MPC steps), with p90 in brackets:**

| plant | μ/μ₀ 1.0 | 0.8 | 0.6 | refit C_Sf / C_Sr | after refit, μ 1.0 |
| --- | --- | --- | --- | --- | --- |
| ST linear (harness check) | 0.9 mm | 2.2 cm | 5.8 cm | 4.70 / 5.46 (nominal 4.72 / 5.46) | 1.5 mm |
| **ST-Pacejka (ours)** | **3.6 mm** (2.7 cm) | 2.6 mm (4.1 cm) | 8.3 mm (23 cm) | 4.64 / 5.38 | 2.8 mm |
| STD | 9.9 cm (27 cm) | 5.9 cm | 3.2 cm | **45.9 / 50.0** | **8.5 mm** (1.6 cm) |
| MB | 11.8 cm (30 cm) | 8.5 cm | 3.0 cm | **51.1 / 66.3** | 2.0 cm (p90 unreliable*) |
| MB, ST-like tire | 2.9 cm (6.2 cm) | 2.4 cm | 2.4 cm | 4.43 / 4.31 | 2.4 cm |

\*The refit MB model is very stiff. Its p90 grows to about 1 m, which I attribute to integrating the stiff linear model at 10 ms rather than to the plant. Treat it as unreliable.

**By excitation |a_y|/(μg) at window start (median 0.4 s error, nominal model):**

| plant | < 0.3 | 0.3–0.6 | 0.6–0.85 | > 0.85 |
| --- | --- | --- | --- | --- |
| ST-Pacejka (ours) | 0.2 mm | 1.4 cm | 5.5 cm | 20 cm (p90 1.4 m) |
| MB, ST-like tire | 6 mm | 3.7 cm | 7.7 cm | 23 cm |
| MB | 1.0 cm | 12.7 cm | 17 cm | 15 cm |

**Reading:**
- **Our mismatch is concentrated near the grip limit**, as assumed. Below 0.3 g the model is essentially exact; above 0.85 g the error is decimetres with a metre-scale tail.
- **Most of STD's and MB's mismatch is parametric.** Their tires are 10–12× stiffer than ST's identified C_S (PAC2002 `p_ky1` = −65.8 against ST's ≈ 5). One least-squares fit takes STD from 9.9 cm to 8.5 mm, below our plant's own tail. Adopting MB or STD unrefitted would mostly test "SlipMPC with a 10× wrong stiffness", a straw man any reader would ask us to identify away. The slides' MPCC was fitted for exactly this reason.
- **What multi-body structure adds after the tire is matched** (mb_sttire) is a broad, small error: about 2.5–3 cm at 0.4 s at every μ, 8× ours in the median, similar to ours near the limit, and not removed by the refit. That is the "a little wrong everywhere" mismatch the slides had (their fitted model: 8.7 cm at 0.4 s), but about 3× smaller.

### 1.4 Closed loop: does the unchanged S-E stack drive these plants? (`closed/`)

Austin, a_lat {4, 5, 6, 7} × μ/μ₀ {1.0, 0.8, 0.6}, start 0, S-E as configured.

| plant | qualifying (of 12) | μ 0.6 | μ 0.8 | μ 1.0 | RMS steering rate (qualifying laps) |
| --- | --- | --- | --- | --- | --- |
| ST-Pacejka (ours) | **7** | spins at a_lat 6, 7 | walls at a_lat 6, 7 | wall at a_lat 7 | 0.22–0.25 rad/s |
| STD | 9 | spins at a_lat 5–7 | all complete | all complete | 0.24–0.53 |
| MB | 9 | spins at a_lat 5–7 | all complete | all complete | 0.24–0.54 |
| MB, ST-like tire | 9 | spins at a_lat 5–7 | all complete | all complete | 0.23–0.26 |

- **The richer plants are not harder for the controller overall.** They are easier at μ/μ₀ ≥ 0.8, where our plant's failures disappear. At μ 0.6 they are harder: spins start one speed level earlier. **The low-friction failures remain the only failures**, which is the same μ problem we already have.
- The other differences don't show up as failures. On the two stiff-tire plants (STD and MB), steering activity is up to 2.1× ours at high speed; STD has no multi-body states, so this comes from the tire. On mb_sttire, the multi-body mismatch shows up as lap-time ratios of 1.01–1.03.

### 1.5 Verdict on the plant hypothesis

**"A multi-body plant would give the residual a more convincing job" is not supported.**
- The extra mismatch is mostly a tire constant that a fit removes.
- The physics that makes MB attractive (grip lost to load transfer) is absent from Gym-Khana's tire model.
- What remains (≈ 3 cm at 0.4 s) does not cause failures with the existing controller.
- The parameter set would be ours, not a validated one.

What the audit *does* support: our own plant's mismatch is the near-limit kind, and it is real (decimetres above 0.85 g).

---

## 2. Reward audit

**Data:** Stage 5 re-laps of the 144-lap reporting grid (4 tracks; outcomes match the protocol reports), arm R's three selected checkpoints, S-E and S-E at 0.97× speed. Arm R's training reward is recomputed per control step. These are **evaluation laps, not training episodes** (deterministic policy, full laps, fixed starts), and off-track steps are not in the traces (R has 2 off-track laps of 432).

### 2.1 Where the reward comes from

| | progress | e_y² | residual size and change (δ, a) | β hinge | crash |
| --- | --- | --- | --- | --- | --- |
| share of \|reward\|, R | 95.5 % | 2.9 % | 0.7 % | 0.4 % | 0.5 % |
| R, mean per step at μ 0.6 | 1.00 | −0.13 | −0.008 | −0.030 | −0.027 |

- Per step, the penalties are small. **What makes a crash expensive is losing the episode, not the −50.** At μ ≤ 0.7, R's 600-step windows have a discounted return of 97.3 if they don't crash and 7.2 if they do: a 90-unit gap, of which the −50 term is only part.
- With the penalties this small, any extra term has to be large to change behaviour, and then it changes behaviour everywhere.

### 2.2 Does progress normalization punish slowing down where slowing would be safer?

- **Cost of slowing:** about 3 return units per window for a uniform 3 % slowdown (cells where both qualify: R 99.1, S-E 0.97 96.0). At a 90-unit crash cost, slowing pays if it cuts the crash probability per window by more than about 3.5 percentage points.
- **The data offer no such trade:**
  - S-E 0.97 crashes as often as S-E at μ ≤ 0.7 (39.4 % vs 39.5 % of windows);
  - **on every one of the 22 cells where an R seed fails, S-E and S-E 0.97 fail too.** There is no cell where the slower controller completes and R does not.
- R already has the highest return at low μ: 77.8, against 61.1 for S-E and 53.0 for S-E 0.97.
- **No evidence of a mis-ranked incentive.** The caveat: S-E 0.97 slows down uniformly. A targeted back-off before particular corners might be cheaper and safer, and these data cannot test that.
- R does not back off: in corners at μ 0.6 it drives at 1.008× the plan (S-E 1.005). Before spins it is at 1.004×; before wall hits it is already slower, at 0.969×.

### 2.3 Which signals warn of a failure, and how early?

AUC for "fails within H s", and lead time at a 1 % false-alarm threshold.

**Hard-condition negatives** (μ ≤ 0.7, a_lat ≥ 6: qualifying laps plus failing-lap steps more than 3 s before the failure) separate "the car is about to fail" from "this is a hard cell":

| signal | privileged? | spins (9): alarmed / median lead | AUC 0.5 s | walls (35): alarmed / median lead | AUC 0.5 s |
| --- | --- | --- | --- | --- | --- |
| rear slip / Pacejka peak slip | yes (true μ) | 9/9, 3.0 s | 0.95 | 23/35, 1.9 s | 0.84 |
| front slip / peak | yes | 9/9, 3.0 s | 0.91 | 24/35, 1.3 s | 0.92 |
| rear force utilization | yes | 9/9, 2.7 s | 0.94 | 24/35, 1.9 s | 0.84 |
| **\|β\| (current reward hinge)** | no, observed | **9/9, 3.0 s** | 0.93 | **28/35, 1.9 s** | 0.83 |
| **SlipMPC slack (max over horizon)** | no | **9/9, 3.0 s** | **0.98** | 27/35, 2.0 s | 0.79 |
| \|e_y\| | no, observed | 9/9, 2.8 s | 0.97 | 20/35, 0.1 s | 0.89 |
| wall gap | no | 6/9, 2.2 s | 0.71 | 13/35, 0.0 s | 0.56 |
| steering rate | no | 9/9, 2.3 s | 0.78 | 24/35, 1.5 s | 0.60 |
| v / v_plan | no | 8/9, 1.7 s | 0.75 | 0/35 | 0.36 |

(Lead times are capped by the 3 s window, so "3.0 s" means "the signal is high for the whole window".)

- **Privileged tire utilization adds nothing the current reward and observation lack.** For spins, |β| and SlipMPC's slack alarm as early and as often as the true-μ slip and force measures. For walls, privileged front slip has a better AUC (0.92 vs 0.83) but alarms fewer laps and later. My earlier claim that the β hinge "only fires once the car is already sliding" is **wrong at the level that matters**: it fires about 3 s before a spin.
- **Wall clearance is a poor signal.** Walls are only along straights, so the car is hit after losing control upstream, and proximity is late (AUC 0.56, 13/35 alarmed, median lead 0). A wall-distance reward term would act too late to help.
- **The policy already has the warning.** β is in R's observation, and the warning comes 2–3 s early, yet R still fails. That points away from "missing signal or missing reward" and toward one of the following, which these data cannot separate:
  - not enough authority (±0.2 rad, ±2 m/s²);
  - the car being past recovery before the warning ends;
  - a policy that learned the warning but no recovery.

### 2.4 Total steering smoothness

| | R | S-E | S-E 0.97 |
| --- | --- | --- | --- |
| median RMS steering rate, qualifying laps [rad/s] | 0.253 | 0.182 | 0.179 |
| of which the residual's own rate | 0.082 | – | – |
| spin / wall laps | 0.44 / 0.33 | 0.32 / 0.29 | 0.29 / 0.25 |

- R steers 39 % more actively than S-E, but stays far from the rate limit (3.2 rad/s; saturated < 0.3 % of steps). In absolute terms this is an order of magnitude below the slides' jitter figures, though theirs are command-change rates on a different car.
- Steering rate is higher on failing laps for *every* controller, so it reflects trouble rather than causing it (as a warning signal its AUC is only 0.60–0.78).
- **No case for a total-δ smoothness term on safety grounds.** Report the metric; change the reward only if smoothness becomes an objective in its own right.

### 2.5 Verdict on the reward hypotheses

| Hypothesis | Evidence | Verdict |
| --- | --- | --- |
| A privileged tire-utilization term would warn earlier than β | Same lead as \|β\| and slack for spins, mixed for walls | **Not supported** |
| Progress normalization punishes the slowing that low μ needs | No cell where slower is safer; R has the highest return | **Not supported** (untested for targeted slowing) |
| Penalize total steering change | R +39 % but far from limits; jitter goes with failure for every controller | **No safety case** |
| Wall-clearance term | Late, weak signal | **Not supported** |

---

## 3. Recoverability test: at the first warning, can anything still save the lap?

Script: [`results/analysis/recovery/recover.py`](../results/analysis/recovery/recover.py); tables in `recovery/report.txt` and `runs_merged.csv`. Analysis only.

**Setup.**
- **Laps:** every failing lap of R's three selected checkpoints on the reporting grid: 9 spins and 35 wall hits.
- **Replay:** each lap is re-driven by R (deterministic) up to a switch time, then handed to a takeover controller for the rest of the lap.
- **Switch times:**
  - *alarm*: the first control instant in the last 3 s before the failure with |β| > 0.234 rad or SlipMPC slack > 2.2e-6 (section 2.3's 1 % false-alarm thresholds). It fired on 42 of 47 laps, median 2.25 s before the failure; the other laps use failure − 1 s.
  - *alarm − 1 s*.
- **Takeovers:**
  - zero residual (S-E);
  - R's full braking residual (−2 m/s²) for 1 s;
  - a **15-point search over R's own action range**: a constant (δ_res, a_res) ∈ {−0.2…0.2 rad} × {−2, 0, 2 m/s²} held for 1 s, then R resumes;
  - maximum braking (−a_max for 1 s, beyond R's authority);
  - **privileged** SlipMPC with the true μ: slip limits × μ/μ₀, speed reference × √(μ/μ₀), or both, from the switch to the end of the lap.
- **Harness check:** with "R continues", all 44 spin and wall laps reproduce their Stage 5 failure (end time within 0.05 s).
- **Correction to section 2:** the 3 `lateral_error` laps are *completed* laps whose |e_y| exceeded 0.5 m. In evaluation that is a qualifying failure, not a crash. Section 2.1 counted them as crashes at the lap end, 3 of 432 R laps, a negligible effect. They are left out here.

**Laps that complete (survive 5 s in brackets):**

| switch | failure | S-E | R's braking for 1 s | best of 15 holds in R's range | max braking | true μ: limits | **true μ: speed ×√μ** | true μ: both | any takeover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alarm | walls (35) | 0 (3) | 5 (8) | 16 (26) | 0 (1) | 0 (5) | **27 (27)** | 10 (16) | 30 (32) |
| alarm | spins (9) | 0 (3) | 0 (2) | 0 (6) | 0 (0) | 0 (4) | 1 (1) | 3 (3) | 3 (9) |
| alarm − 1 s | walls (35) | 0 (1) | 6 (7) | 13 (20) | 0 (4) | 0 (2) | **34 (34)** | 13 (23) | 34 (35) |
| alarm − 1 s | spins (9) | 0 (3) | 0 (2) | 0 (8) | 0 (2) | 0 (4) | 5 (5) | 3 (5) | 5 (9) |

**Reading:**
- **Most wall hits can still be prevented at the warning, and about half within R's own action range.** Some constant 1-s residual saves 16 of 35 laps outright, and 26 survive the next 5 s.
  - But no single action works broadly: the best single hold saves 7 of 35, and on average 3 of the 15 holds keep a lap alive for 5 s. The right action differs from lap to lap. So the authority is there, but the policy would have to pick the right action in each case. These failures are a policy problem, not a missing signal or too little authority.
- **Spins are decided before the warning.** Nothing within R's range completes a single spin lap from the alarm (0 of 9), even with 1 s more warning. Holds delay the spin (6–8 of 9 survive 5 s) but don't prevent it. Only privileged slowing helps: 3 of 9 at the alarm, 5 of 9 a second earlier. So reacting at the warning is too late for spins; the car has to arrive slower. (This tests 1-s constant actions from the warning on. It does not show that a retrained policy could not learn to slow down *before* the warning.)
- **Slowing to √μ is the strongest lever by far.** From the warning it completes 27 of 35 wall laps, and 34 of 35 a second earlier, more than any reactive option. This fits section 2.2: a 3 % uniform slowdown doesn't help, but a μ-scaled one (22.5 % slower at μ 0.6) does.
  - These laps *complete*; they do not qualify. At √0.6 they are far outside the 5 % lap-time rule. The claim is about safety.
- **Some intuitive fixes are worse:**
  - maximum braking: the friction circle takes away the grip needed for cornering;
  - true-μ slip limits alone: 0 laps (the car runs wide, as in `slip_rl_plan.md`);
  - limits plus speed together saves fewer walls than speed alone (10 vs 27).
- **A short brake through R's acceleration channel is not enough.** One second at −2 m/s² saves 5 of 35 walls, and SlipMPC then steers the speed back to the plan. Longer braking was not tested. R has no direct handle on the lever that works, a lower speed target. P′ had that lever but learned a μ-independent scale (Stage 5 §3).

**What this changes:**
- Combined with section 2: for walls, R has the warning and enough authority but doesn't pick the right action; for spins, it never had a chance at the warning.
- In both cases the strongest fix is a **μ-dependent speed target**, which supports the μ̂ → speed-plan direction over new reward terms.
- **Tested next in section 4:** the slower plan from the start of the lap. How accurate and early an estimate must be is section 5; a real estimator in the loop is still untested.

## 4. Whole-lap speed plan built from the true μ

Script: [`results/analysis/mu_plan/mu_plan.py`](../results/analysis/mu_plan/mu_plan.py); tables in `mu_plan/report.txt`. No controller change and no training.

**Setup.** S-E and arm R's three checkpoints, unchanged, on the full 144-lap grid. Only the a_lat that the speed plan is built with changes:

| rule | plan a_lat | needs μ? |
| --- | --- | --- |
| `base` | a_lat | no |
| `scale` (primary) | a_lat × μ/μ₀ | yes |
| `cap c` (primary: c = 0.8) | min(a_lat, c·μg) | yes |
| `fixed c` (comparator: c = 0.8) | min(a_lat, c·0.6μ₀g): one plan for the lowest grip | **no** |
| `sqrt` | speed × √(μ/μ₀) everywhere, as in section 3 | yes |

- The primary rules and the comparator were fixed before the run; the other c values are sensitivity.
- **Test:** an estimate of μ is worth having only if `cap` is as safe as `fixed` *and* clearly faster at higher grip.
- *Safe* = completed, on track, |e_y| ≤ 0.5 m. *Qualifying* also needs the lap within 5 % of the **original** a_lat plan.
- **Harness check:** all 576 `base` laps reproduce their Stage 5 status.

**Arm R, three seeds, 432 laps:**

| rule | crashes | safe | qualifying (s0 / s1 / s2) | lap time / original plan at μ/μ₀ 0.6, 0.7, 0.8, 0.9, 1.0 * |
| --- | --- | --- | --- | --- |
| base | 44 | 383 | 383 (128 / 128 / 127) | – |
| **scale** | 2 | 430 | 314 (112 / 76 / 126) | 1.084, 1.053, 1.033, 1.017, 1.005 |
| **cap 0.8** | **4** | 428 | **392** (134 / 120 / 138) | 1.054, 1.029, 1.016, 1.009, 1.005 |
| **fixed 0.8 (no μ)** | **4** | 428 | 296 (106 / 72 / 118) | 1.054, 1.049, 1.048, 1.047, 1.047 |
| sqrt | 0 | 432 | 160 | – |
| cap 0.7 / 0.9 / 1.0 | 0 / 8 / 13 | 432 / 424 / 409 | 367 / 406 / 405 | – |
| fixed 0.7 / 0.9 | 0 / 8 | 432 / 424 | 250 / 358 | – |

\* a_lat 6 and 8, on laps safe under `scale`, `cap 0.8` and `fixed 0.8`.

**S-E, 144 laps:** crashes / qualifying are 58 / 79 for base, 25 / 60 for scale, 36 / 91 for cap 0.8, 4 / 94 for fixed 0.8, 0 / 48 for fixed 0.7.

**Reading:**
- **With arm R, slowing the plan removes nearly all crashes, all 9 spins included, at a small cost.** `cap 0.8` goes from 44 crashes to 4. Total qualifying laps stay about level (383 → 392), but seeds disagree: +6, −8, +11. The claim is safety, not more qualifying laps.
- **Capping beats scaling.** `scale` slows plans that were already safe and loses 69 qualifying laps. `sqrt` also slows the straights and loses far more.
- **Safety alone does not need μ.** `fixed 0.8` has the same 4 crashes as `cap 0.8`, and `fixed 0.7` has none with any controller. **What knowing μ buys is speed at higher grip:** nothing at μ/μ₀ 0.6, 2 % at 0.7, 3 % at 0.8, 4 % at 0.9 and 1.0. For arm R the test is passed, and 2–4 % is the ceiling on what an estimator can add.
- **For S-E the test fails.** `cap 0.8` still crashes 36 times, 12 of them at full grip: S-E has wall hits that are not about friction. Arm R fixes those. **The residual and the μ-aware plan solve different problems,** which is a better case for the residual than a harder plant would be.
- **Overestimating μ is the dangerous direction.** A μ̂ that is 12.5 % high turns cap 0.8 into cap 0.9 (4 → 8 crashes), and 25 % high into cap 1.0 (13). 12.5 % low gives none. All of these crashes are at μ/μ₀ 0.6; R does not crash at ≥ 0.8 under any rule, so the estimate mainly has to recognise low grip.
- **It does not beat choosing the speed level by hand.** Taking each rule's fastest safe lap over a_lat {4, 6, 8}, arm R with `cap 0.8` is 0–2 % *slower* than `base`. The cap picks a safe level automatically; it does not raise the limit.

**Caveats:**
- **Fewer independent laps than the counts suggest.** Once a_lat 6 and 8 are both capped they become the same plan, so the 4 remaining crashes are 2 distinct laps (R/s2, Austin, μ/μ₀ 0.6), each counted twice.
- c = 0.9 has the most qualifying laps, but that was seen on this grid. Picking it would need fresh cells.
- μ is constant over a lap and known from the first metre. A real estimate would be late and noisy.

## 5. How accurate must the μ estimate be?

Script: [`results/analysis/mu_error/mu_error.py`](../results/analysis/mu_error/mu_error.py); tables in `mu_error/report.txt`. No estimator is run: errors are *injected* into the true μ, and the plan follows the estimate every 50 ms.

**Setup.**
- **Controller:** arm R's three checkpoints, unchanged, on the plan capped at c·μ̂g (c = 0.8 unless marked "@c").
- **Cells:** new start positions (50, 150, 250, 350 m), 4 tracks, a_lat 8, μ/μ₀ {0.6, 0.65, 0.7, 0.8, 0.9, 1.0}. That is 216 laps per condition, 144 of them at μ/μ₀ ≤ 0.7.
- **Pass mark, fixed before the run:** against `fixed 0.8`, at most 1 more crash *and* at least 1 % faster on average at μ/μ₀ ≥ 0.7.
- **Checks:** switching plans mid-lap is identical in the Rust and Python loops (12 of 12 laps), and switching to the same plan every step equals the static plan (8 of 8).
- **One start position dropped after the run:** Austin at 150 m puts the car mid-corner next to a wall with zero yaw rate. It hits the wall within 0.3 s in nearly every condition, including 5 of 6 checks at full grip. The table leaves out those 9 laps per condition. `report.txt` also has the all-cells table; one verdict differs (marked †).

| injected estimate | crashes of 207 | at μ/μ₀ 0.6 / 0.65 / ≥ 0.7 | faster than fixed 0.8 | pass |
| --- | --- | --- | --- | --- |
| *no cap (base)* | 118 | 45 / 45 / 28 | 4.9 % | no |
| ***fixed 0.8, no estimate*** | **3** | 3 / 0 / 0 | – | – |
| *fixed 0.9, no estimate* | 10 | 7 / 3 / 0 | 1.5 % | no |
| perfect | 3 | 3 / 0 / 0 | 3.5 % | **yes** |
| perfect @0.7 / @0.9 | 0 / 10 | 0 / 0 / 0; 7 / 3 / 0 | 2.1 % / 4.3 % | **yes** / no |
| pulled 25 % / 50 % / 75 % / 100 % toward μ/μ₀ 0.8 | 6 / 13 / 20 / 46 | mostly at 0.6 | 3.4–3.5 % | no |
| noise sd 0.05, fast (0.5 s) / slow (5 s) | 3 / 6 | 3 / 0 / 0; 4 / 2 / 0 | 3.4 % / 3.3 % | **yes** / no |
| noise sd 0.10, fast / slow | 6 / 10 | | 3.2 % | no |
| noise sd 0.15, fast / slow | 13 / 25 | | 2.9 % | no |
| starts at low grip, correct after 5 s / 15 s | 3 / 3 | 3 / 0 / 0 | 3.2 % / 2.5 % | **yes** |
| starts at full grip, correct after 2 s / 5 s / 15 s | 22 / 49 / 73 | | 3.6–4.1 % | no |
| probe-like, R² 0.83 | 7 | 4 / 3 / 0 | 3.2 % | no |
| probe-like, R² 0.5 | 13 | 9 / 4 / 0 | 3.2 % | no |
| **with a margin (@0.7):** pulled 50 % | 3 | 3 / 0 / 0 | 2.1 % | **yes** |
| noise sd 0.10, slow @0.7 | 2 | 1 / 1 / 0 | 1.8 % | **yes** |
| probe-like, R² 0.5 @0.7 | 5 | 3 / 2 / 0 | 1.7 % | no † |
| probe-like, R² 0.83 @0.7 (added afterwards) | 1 | 1 / 0 / 0 | 1.7 % | **yes** |
| probe-like, R² 0.83 @0.75 (added afterwards) | 4 | 2 / 2 / 0 | 2.5 % | **yes** |

"Probe-like": shrinkage and error size follow from the R², the estimate starts at low grip, and it only updates while |v·r| > 4 m/s². R² 0.83 is the Stage 0 probe trained on several tracks; ≈ 0.5 is trained on Austin only.

**Reading:**
- **Section 4 holds on new cells.** Perfect μ and the fixed plan crash equally often (3 and 3, against 118 without a cap), and knowing μ is worth 3.5 % at a_lat 8.
- **At the 80 % cap there is almost no room for error on slippery track.** An error of about 0.05 in μ/μ₀ passes only if it is fast noise that averages out. The same size as a slow drift or a pull toward the average does not.
- **What hurts is overestimating low grip.** Every pulled estimate is right on average and still fails, because at μ/μ₀ 0.6 it reads high. An uncertain regression model makes exactly this error.
- **Lateness is harmless if the estimate starts low, and dangerous if it starts high.** Starting from full grip and correcting after only 2 s gives 22 crashes. (These laps also *begin* at the faster plan's speed, which adds to the effect.) Starting from low grip costs only time.
- **A lower cap buys back the error, and costs most of the gain.** At 70 % the probe-like estimates come close to the fixed plan's safety, with 1.7 % of the possible 3.5 % left.
- **The feared loss of excitation is small.** With a perfect cap the car is above |v·r| > 4 for 34 % of steps at μ/μ₀ 0.6, against 50 % without a cap. It stays observable, though this does not show that the probe is as accurate on the slower laps.

**How far to trust this:**
- **Small counts, one policy.** 3 against 5–7 crashes is not a resolved difference. Of the crashes near the pass mark, nearly all are R/s2 at two corners (Austin 151 m, Silverstone 176 m). R/s0 and R/s1 have none with the R² 0.83 estimate at any cap.
- **The injected errors are idealised.** A real estimator's errors depend on the corner, the speed and the policy, and could line up with the dangerous places.
- μ is still constant over a lap. Wet patches, where starting low does not help, are untested.

## 6. Limitations

- **MB parameters are mine.** Froude scaling from a full-size car plus a few known values. There is no measurement of a real F1TENTH car's suspension or tires; a different (equally plausible) set could change the limit balance and the closed-loop counts.
- **Prediction-error inputs come from one controller on one track.** S-E on Austin, replayed open loop. On MB and STD this drives the car into states it would not reach in closed loop (open-loop spins, even at μ 1). Errors are measured on each plant's own trajectory, but the state distribution differs between plants.
- **The prediction errors are lower bounds.** I used SlipMPC's continuous model integrated exactly; the MPC uses a linearization and a 30 ms delay model.
- **The closed-loop check is small:** 12 cells per plant, one start pose, one track, S-E only. Arm R was not run on MB.
- **The reward audit uses evaluation laps, not training episodes.** No exploration noise, full laps, fixed starts, and the training μ range [0.6, 1.0] vs the 0.6–1.0 grid. The failure set is small: 9 spins and 35 wall hits, across 3 seeds that share cells. The lead-time numbers come from these few laps and should be read as rough.
- **The recoverability test is small and partly hindsight.** 44 laps; the 15-hold search picks the best action knowing the outcome; the privileged takeovers hold the √μ speed until the lap ends, so they test safety, not qualifying.
- **Off-track steps are missing from the traces.** That reward term was set to 0.
- **Section 2.2's counterfactual only tests a uniform 3 % slowdown.** Larger, μ-dependent slowing does prevent crashes (section 4).

## 7. Recommended next experiments (cheapest first; none needs retraining)

1. ~~Can the failures be recovered at all?~~ **Done (section 3):** walls mostly yes, spins mostly no; slowing to √μ is the strongest lever.
2. ~~Whole-lap μ-dependent speed plan with the true μ.~~ **Done (section 4):** with arm R it removes 40 of 44 crashes and keeps the qualifying laps.
   - ~~The same cap with an imperfect μ̂.~~ **Done (section 5):** it needs a cautious estimate (start low, lower cap), and then gains about 2 % over the fixed plan.
   - **Decided (2026-12-21): use the fixed cautious plan, no μ estimator.** It matches perfect μ on safety.
     - Setting: `speed_plan.a_lat_cap: 4.93906` (0.8 × 0.6 μ₀g) in `configs/pilot_st_pacejka_slip_res_cap.yaml`. It is opt-in; configs without the key behave as before.
     - Lap times are still judged against the *requested* a_lat plan, so the cap cannot loosen the 5 % rule.
     - Check (`mu_plan/verify_cap.py`): 256 of 256 capped laps match the tested `fixed 0.8` laps, and 48 of 48 uncapped laps are unchanged.
     - Known cost: 296 qualifying laps instead of 383 for arm R, because a_lat 6 and 8 requests are driven slower.
     - Arm R was trained without the cap. Nothing has been retrained.
   - **Only if ≈ 2 % lap time matters:** run the real Stage 0 probe in closed loop (trained on several tracks, starting low, cap 0.7–0.75) against `fixed 0.8`, on new cells with more low-grip laps. Predict a low quantile of μ rather than its mean, since overestimating is the costly error.
3. **If a richer plant is still wanted for external validity:** use STD or mb_sttire with the nominal model *refit*, so that the remaining mismatch is the structural ≈ 3 cm. Run arm R (trained on ST-Pacejka, unchanged) closed loop across the grid as a transfer test, not a new training target. Report the MB parameter set as an assumption.
4. **Wall hits R could avoid with its own authority** (16 of 35 at the alarm). If the residual is to fix them itself, an observation change (add SlipMPC's slack, which R does not see) is cheaper and more direct than a reward term, since slack is the best non-privileged predictor here. Expect a modest gain at best: the right action is lap-specific (best single action: 7 of 35). Spins need action before the warning.

## 8. Reproduce

```bash
uv run python results/analysis/plant_audit/stability.py
uv run python results/analysis/plant_audit/steady.py
uv run python results/analysis/plant_audit/predict.py record
uv run python results/analysis/plant_audit/predict.py replay
uv run python results/analysis/plant_audit/predict.py report
uv run python results/analysis/plant_audit/closed.py
uv run python results/analysis/reward_audit/audit.py
uv run python results/analysis/recovery/recover.py run      # 2,021 partial laps, 8 workers
uv run python results/analysis/recovery/recover.py report
uv run python results/analysis/mu_plan/mu_plan.py run          # 2,400 laps, 8 workers, resumable
uv run python results/analysis/mu_plan/mu_plan.py report
uv run python results/analysis/mu_plan/verify_cap.py           # a_lat_cap setting = tested laps, ~2 min
uv run python results/analysis/mu_error/mu_error.py check
uv run python results/analysis/mu_error/mu_error.py run        # 6,048 laps, 8 workers, resumable
uv run python results/analysis/mu_error/mu_error.py report
```

Times on an M4: about 15 s, 45 s, 15 s, 3 min, 10 s, 2.5 min (8 workers) and 40 s. The reward audit needs the Stage 5 traces in `results_st_pacejka/slip_rl/stage5/traces/` (`results/analysis/slip_rl/stage5.py lap`).
