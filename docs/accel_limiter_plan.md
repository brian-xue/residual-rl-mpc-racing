# Frozen arm R on the fixed cap: a state-dependent acceleration limiter, and can the planner do it instead?

Branch `explore/fixed-cap-retrain`. No training; the policies are the published arm R checkpoints. **Everything down to "Results" was written before any limiter or planner-variant lap.** Already known: the scale sweep ([`accel_scale_plan.md`](accel_scale_plan.md)) and the diagnosis below.

## Diagnosis (known before the design)

From 336 traces (a_lat 8, protocol cells), 46 laps per arm paired with S-E; `gain_diagnosis.txt`. The capped plan has two limits: the lateral cap in corners and the **8 m/s top speed** (`speed_plan.v_cap`). 59 % of the line is planned at the top speed and 17 % at the lateral cap.

| Time saved against S-E [s per lap] | corner | entry | exit | top-speed stretches | total | of it while above 8 m/s |
| --- | --- | --- | --- | --- | --- | --- |
| R/s0 | 0.19 | −0.01 | 0.17 | 0.58 | 0.94 | 0.68 |
| R/s2 | 0.50 | 0.18 | 0.34 | 0.59 | 1.61 | 0.80 |
| R/s1 | −0.34 | −0.21 | −0.19 | −0.40 | −1.14 | 0.00 |

S-E already follows the capped plan to within 0.1 s per lap in every region, so better tracking has nothing to give. Lap time can only come from different limits: the top speed, the plan's 4 m/s² acceleration and braking limit, or the lateral cap.

## Limiters

Policy and MPC are unchanged. Only a *positive* residual is cut, and only so far that the speed after one control step stays under an envelope V: a_res ← min(a_res, max(0, (V − v)/Ts − a_MPC)). Braking residuals pass. The policy observes the applied value. The limiters use the reference curvature, the plan's cap and its braking limit, never the friction.

- **local:** V = √(cap/|κ(s)|) at the car's position. Knows nothing about what comes next.
- **look:** V = the highest speed from which every coming corner can still be reached at its √(cap/|κ|), braking inside the plan's friction ellipse (a_dec 4 m/s²). It is the plan's backward pass without the 8 m/s top speed and without the forward pass. V is the minimum from the next step to 0.1 s after it, the time the MPC needs to reach 4 m/s² at its rate limit (da_max 2 m/s² per step).
- **look8:** `look`, and V ≤ 8 m/s. Shows what is left when the top speed is respected too.

## Planner variants (S-E, no learning)

A forward-backward pass is already time-optimal for a fixed line and fixed limits, so the variants change limits:

- **ax:** a_acc = a_dec = the lateral level in force (4.94 at the cap, 4 at a_lat 4): one friction circle in every direction. The cap's grip margin (0.8 of the grip at μ/μ₀ 0.6) is unchanged.
- **v84:** top speed 8.4 m/s, just below the mean peak speed of the two pushing policies (8.42 and 8.57).
- **both:** ax and v84. Also driven with each seed's steering residual (a_res = 0): **both+steer**.

The lateral cap is the same in all of them. Lap times are still judged against the unchanged requested plan (top speed 8 m/s).

## Cells and metrics

The 176 laps per arm of the scale sweep, with the same metrics; S-E and scales 0 and 1 are taken from it. Added: share of steps above 8.1 m/s, share with total acceleration above 1.05 × cap, how often and how much the limiter cuts.

## Decision rule

Criteria of the scale sweep:
1. **Safe:** limiters and both+steer: no more unsafe laps than scale 0 over the three seeds (0). S-E variants: no more than S-E (3 of 176).
2. **Respects the cap** (a_lat 8): share of steps more than 5 % over the lateral cap ≤ S-E's + 1 percentage point, and mean peak ≤ S-E's + 0.05. Medians over seeds, and per seed.
3. **Keeps most of the benefit:** ≥ 2/3 of the seed's paired a_lat 8 gain at scale 1. The scale sweep showed this is meaningless for a seed that loses time, so it is judged on the mean of the shares of s0 and s2; s1 is reported.

The lateral cap is the cap in these criteria, as before. The top speed is reported separately and does not decide.

**The planner reproduces the gains** if a variant passes 1 and 2 and its paired gain over S-E is at least that of s0 *and* s2 at scale 1 on the same cells. If it only exceeds one, partly.

## Results

2,640 laps against the criteria above, then a 576-lap follow-up chosen after seeing them. No training, no solver failures. The text above was not edited after the run (SHA-256 `943aaaaa…`). Tables: `accel_limiter_report.txt`, `accel_limiter_followup.txt`, `gain_diagnosis.txt` in `results/analysis/cap_retrain/`. Harness: a limiter that never cuts reproduces the scale-1 lap; `ax` equals S-E on 48 of 48 a_lat 4 laps.

**Answer.** The lookahead limiter restores the cap and keeps about 62 % of the gain, just short of the 2/3 required. The local gate keeps 77 % and breaks the cap. No limiter helps s1. The gains outside corners are mostly speed above the plan's 8 m/s limit, and a planner with a higher top speed reproduces most of them, but S-E alone is not safe enough at μ/μ₀ 0.6. With the steering residual it was safe in the follow-up.

### Limiters (s0 / s1 / s2)

| | Unsafe of 528 | Qualifying of 144 | Gain over S-E, a_lat 8 [%] | Steps > 5 % over the lateral cap [%] | Mean peak / cap | Push cut [%] |
| --- | --- | --- | --- | --- | --- | --- |
| scale 1 | 6 | 106 / 72 / 118 | 1.81 / −1.78 / 2.98 | 6.0 / 0.1 / 11.9 | 1.28 / 1.04 / 1.23 | 0 |
| local | 0 | 105 / 72 / 119 | 1.46 / −1.80 / 2.22 | 3.1 / 0.1 / 4.8 | 1.11 / 1.04 / 1.11 | 9 / 40 / 8 |
| look | 0 | 96 / 72 / 113 | 1.17 / −1.80 / 1.77 | 0.2 / 0.0 / 0.1 | 1.05 / 1.03 / 1.05 | 16 / 49 / 13 |
| look8 | 0 | 96 / 72 / 96 | −0.04 / −1.80 / 0.44 | 0.1 / 0.0 / 0.0 | 1.05 / 1.03 / 1.04 | 68 / 55 / 50 |
| scale 0 | 0 | 96 / 96 / 96 | 0.29 / 0.22 / 0.28 | 0.1 / 0.1 / 0.1 | 1.05 / 1.05 / 1.05 | 100 |

| Rule | local | look | look8 |
| --- | --- | --- | --- |
| 1. Safe | yes | yes | yes |
| 2. Cap | **no** (3.1 %, 1.11) | yes, all seeds | yes, all seeds |
| 3. ≥ 2/3 kept (s0 / s2, mean) | yes: 0.80 / 0.74, 0.77 | **no**: 0.65 / 0.59, 0.62 | no: −0.02 / 0.15 |

- **Lookahead is what protects the cap.** The local gate reacts when the car is already at the corner's limit, too late to brake.
- **`look` keeps most of the push:** it cuts 13–16 % of it for s0 and s2. What it removes is time bought by breaking the lateral cap.
- **With 8 m/s held too, almost nothing is left** (−0.04 % and 0.44 %). The gain `look` keeps is top speed.
- **s1 brakes.** No limiter that only cuts pushing can help it; a_res = 0 does.

### Planner variants (S-E without learning)

| | Unsafe of 176 | Qualifying of 144 | Gain, a_lat 8 [%] | Steps over the cap [%] | Peak / cap |
| --- | --- | --- | --- | --- | --- |
| S-E | 3 | 94 | – | 0.1 | 1.05 |
| ax | 12 | 92 | 0.78 | 0.2 | 1.06 |
| v84 | 5 | 118 | 2.36 | 0.2 | 1.05 |
| both | 12 | 114 | 3.26 | 0.3 | 1.06 |
| both+steer (3 seeds) | 3 of 528 | 120 / 120 / 120 | 3.55 / 3.45 / 3.53 | 0.3 | 1.06 |

- **The time is reproducible, the safety is not:** `both` is faster than s0 and s2 and respects the lateral cap, but fails criterion 1, as do all variants. By the rule, none reproduces the gains.
- **All failures are at μ/μ₀ 0.6** (Austin, Silverstone). `v84` fails at the corner where S-E already fails (s = 55 m); `ax` adds new ones.
- So the lateral cap is not what makes S-E fail there: its laps respect it. The steering residual removes most of these failures, here as on the base plan.

### Follow-up, chosen after these results (exploratory)

- **More acceleration or more braking?** S-E with only one limit raised (a_lat 8, μ/μ₀ 0.6, 24 laps each): 10 unsafe with acceleration (6 crashes in Austin, 4 laps in Catalunya too far from the line), 6 with braking (all Austin), against 3. Both hurt. The plan's 4 m/s² is a useful margin at low grip, not waste.
- **Top speed 8.4 m/s with the steering residual** (v84+steer):

| | s0 | s1 | s2 |
| --- | --- | --- | --- |
| Unsafe of 176 | 0 | 0 | 0 |
| Qualifying of 144 (scale 1) | 120 (106) | 120 (72) | 120 (118) |
| Gain, a_lat 8 [%] (scale 1, same cells) | 2.65 (1.79) | 2.57 (−1.78) | 2.65 (2.95) |
| Steps over the cap [%] / peak | 0.2 / 1.05 | 0.2 / 1.05 | 0.2 / 1.05 |

It would pass criteria 1–3, and is faster than the full residual for two of three seeds and 90 % of the gain for s2. But it was chosen after seeing the failures on these same cells, so it needs a confirmation on fresh ones.

### Limits

- The 8.4 m/s was read off the policies' own top speed. It exceeds the plan's 8 m/s by design, as s0 and s2 already do. Whether 8 m/s was a preference or a requirement is not something the laps can say; if it is a requirement, neither the policies' gain nor v84 is allowed, and a_res = 0 on the unchanged plan is the answer.
- Laps from different starts share corners, so failures are few independent events.
- The policies were trained without a limiter and on a plan with an 8 m/s top speed.
- v²|κ| uses the reference line's curvature, as in the plan.

### Recommendation

Drop the acceleration residual. If more than 8 m/s is allowed, set it in the planner and keep the steering residual (v84+steer), after confirming on fresh starts and tracks. If a policy's acceleration must be kept, use `look`, never the local gate.

## Confirmation of v84+steer on fresh cells

**Down to "Outcome", written before any of these laps.** v84+steer was picked on the cells it was tested on; this repeats the test on cells no controller here has driven.

- **Fresh starts:** s = 40, 75, 110, 150, 175, 240, 275, 315 m (earlier evaluations and checkpoint selection used multiples of 25 or 100 m that are not in this list). **Friction:** μ/μ₀ 0.65, 0.75 and 0.95 are new here; 0.6 is kept because every failure so far is there.
- **Cells:** 4 tracks; a_lat 8 with all 8 starts at 0.6 and 0.65 and the first 4 at 0.75 and 0.95; a_lat 4 with the first 4 starts at 0.6. 112 per arm.
- **Arms:** v84+steer, scale 0 and scale 1 for each seed; S-E on the current plan and at 8.4 m/s. 1,232 laps.
- **Not covered:** the tracks are the same four, so the corners are not new. Laps from different starts share corners; failures are also counted by (seed, track).

**Confirmed** if all hold:
1. **Safe:** v84+steer has no more unsafe laps than scale 0 on the same cells, over the seeds and for each seed.
2. **Cap** (a_lat 8): each seed's share of steps more than 5 % over the lateral cap ≤ S-E's + 1 percentage point, and mean peak ≤ S-E's + 0.05.
3. **Benefit:** the mean of s0's and s2's share of their scale-1 gain (paired, a_lat 8) is ≥ 2/3, and every seed gains more than at scale 0.

### Outcome

1,232 laps, no solver failures; the rule above was not edited after the run (SHA-256 `d63a8217…`). Tables: `accel_limiter_confirm.txt`, `accel_limiter_start150.txt`.

**Confirmed: all three criteria hold.**

| 112 laps per arm | s0 | s1 | s2 |
| --- | --- | --- | --- |
| Unsafe, v84+steer (scale 0 / scale 1) | 3 (3 / 3) | 4 (4 / 4) | 3 (3 / 11) |
| of these, at the Austin 150 m start | 3 (3 / 3) | 4 (4 / 4) | 3 (3 / 4) |
| Gain over S-E, a_lat 8 [%], v84+steer (scale 1) | 2.70 (1.58) | 2.61 (−1.78) | 2.69 (2.66) |
| Steps > 5 % over the lateral cap [%], v84+steer (scale 1) | 0.2 (5.4) | 0.2 (0.2) | 0.2 (10.9) |
| Within 5 % of the requested a_lat 8 lap time, of 96, v84+steer (scale 1) | 48 (15) | 48 (0) | 48 (48) |

S-E: 8 unsafe on the current plan, 7 at 8.4 m/s, 4 of each at the 150 m start.

**The 150 m start in Austin was a bad choice of mine.** It lies in a corner (κ = 0.088 1/m) and the lap starts at 7.2 m/s with zero steering and yaw rate, so the car is in the wall within 0.3 s, whatever drives. These laps say nothing about the plan. They are counted in the table and in the decision, where they fall on both sides of criterion 1. Without that start v84+steer has 0 unsafe laps of 324, scale 0 has 0, scale 1 has 7 (s2) and S-E 4. The same laps repeated from a steady cornering state (added after the run, `accel_limiter_start150.txt`): v84+steer and scale 0 complete all 12 each; S-E fails 1 of 4 on either plan, at its usual corner (s = 55 m, μ/μ₀ 0.6).

**Still untested:** other tracks (only these four are on this machine) and μ/μ₀ below 0.6. Every real failure of S-E, of either plan, is at μ/μ₀ 0.6.
