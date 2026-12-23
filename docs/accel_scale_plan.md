# Frozen arm R on the fixed cap: how much acceleration authority does it need?

Branch `explore/fixed-cap-retrain`. No training. **Everything down to "Results" was written before any lap of this sweep.** Already known from [`fixed_cap_retrain_plan.md`](fixed_cap_retrain_plan.md): seeds 0 and 2 at scale 1 (all cells) and at scale 0 (a_lat 8). Scales 0.25–0.75, seed 1 beyond its earlier protocol laps, and every cap-violation number are new.

## Question

Does scaling down the acceleration residual keep most of what the RL policy adds to S-E, without breaking the cap?

## Setup

- **Policies:** the published arm R checkpoints R/s0, s1, s2, unchanged, on the capped plan (a_lat_cap 4.939 m/s²).
- **Scale k ∈ {0, 0.25, 0.5, 0.75, 1}** multiplies a_res before it is applied. The policy observes the *applied* (scaled) value as its previous residual, as it would on the car. The steering residual is not scaled; its values can still change, because the policy reacts to the different speeds.
- **Reference:** S-E on the capped plan.
- **Cells:** a_lat 8 on the protocol cells (48) and the held-out starts of the pilot (80), and a_lat 4 on the protocol cells (48): 176 distinct laps per policy and scale. a_lat 6 is the a_lat 8 lap judged against its own reference time (same capped plan), which gives the 144 protocol laps for qualifying.

## Metrics

- **Safety:** unsafe laps and crashes, as in the pilot. Laps from different starts share corners, so failures are also counted by (seed, track).
- **Paired lap time:** per cell, against S-E and against the same seed at k = 1, on cells safe for S-E and for that seed at all five scales. Also split into time spent where the plan is limited by the lateral cap (v_plan²|κ| ≥ 0.9 × cap) and elsewhere.
- **Qualifying:** of 144.
- **Cap violations,** a_lat 8 only, two different things:
  - **Lateral cap violation** (the cap itself): share of control steps with v²|κ| > 1.05 × cap, and the lap's peak v²|κ| / cap. κ is the reference line's curvature, as in the plan.
  - **Speed above plan:** share of steps with v > v_plan + 0.1 m/s, and give-back G as in the pilot. On straights this does not break the lateral cap.

## Decision rule

A scale k < 1 is **acceptable** if all hold, over the three seeds:
1. **Safe:** no more unsafe laps than k = 0, summed over seeds.
2. **Respects the cap:** the median over seeds of the lateral-violation share is at most S-E's + 1 percentage point, and the median peak is at most S-E's + 0.05.
3. **Keeps most of the benefit:** the median over seeds of the paired a_lat 8 lap-time gain over S-E is at least 2/3 of that seed's gain at k = 1.

The answer is **yes** if some k < 1 is acceptable. If 1 and 2 hold only where 3 fails, the answer is **no: the speed is bought by exceeding the cap**. Qualifying laps and the friction breakdown are reported and do not decide.

## Results (2026-12-22)

2,816 laps, no training. Tables: `results/analysis/cap_retrain/accel_scale_report.txt` and `accel_scale_per_seed.txt`. The text above was not edited after the run started (SHA-256 `387f2c67…`). 784 of 784 laps shared with the pilot are identical, and 144 of 144 R/s1 laps have their earlier status.

**Answer: no.** No scale below 1 is acceptable. Where the cap is respected (k ≤ 0.25) at most a quarter to a third of the lap-time gain is left; where most of the gain is left (k ≥ 0.75) the cap is broken.

| k | Unsafe laps (3 seeds, of 528) | Qualifying of 144 (s0 / s1 / s2) | Lap-time gain over S-E, a_lat 8 [%] (s0 / s1 / s2) | Steps > 5 % over the lateral cap [%] (s0 / s1 / s2) | Mean peak v²\|κ\| / cap (s0 / s1 / s2) |
| --- | --- | --- | --- | --- | --- |
| S-E | 3 of 176 | 94 | – | 0.1 | 1.05 |
| 0 | 0 | 96 / 96 / 96 | 0.3 / 0.2 / 0.3 | 0.1 / 0.1 / 0.1 | 1.05 / 1.05 / 1.05 |
| 0.25 | 0 | 96 / 88 / 96 | 0.6 / −0.2 / 0.5 | 1.5 / 0.1 / 0.5 | 1.08 / 1.05 / 1.06 |
| 0.5 | 0 | 96 / 82 / 96 | 0.9 / −0.6 / 0.9 | 3.0 / 0.1 / 2.7 | 1.13 / 1.05 / 1.08 |
| 0.75 | 0 | 96 / 72 / 114 | 1.3 / −1.1 / 1.6 | 4.5 / 0.1 / 5.9 | 1.20 / 1.05 / 1.14 |
| 1 | 6 (all s2) | 106 / 72 / 118 | 1.8 / −1.8 / 3.0 | 6.0 / 0.1 / 11.9 | 1.28 / 1.04 / 1.23 |

| Rule (medians over seeds) | k = 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- |
| 1. Safe (≤ 0 unsafe) | yes | yes | yes | yes | no |
| 2. Cap (share ≤ 1.1 %, peak ≤ 1.10) | yes | yes | no | no | no |
| 3. ≥ 2/3 of the gain: share kept | 0.09 | 0.18 | 0.34 | 0.64 | 1 |

**A flaw in criterion 3.** It assumed every seed gains lap time at k = 1. Seed 1 *loses* 1.8 %, so its "share kept" is meaningless, yet it enters the medians above. Without it (added after the run) the shares are 0.13, 0.24, 0.40, 0.64 and 1, and the same criteria fail. No single seed has an acceptable scale either; the closest is s0 at k = 0.75, which keeps 0.73 of its gain but is over the cap 4.5 % of the time.

### Reading

- **The three seeds use the acceleration residual in opposite ways.** s0 and s2 push (mean a_res +0.31 / +0.52 m/s² at a_lat 8); s1 brakes (−0.35). For s1, taking the residual away makes it 2.0 % *faster* and adds 24 qualifying laps, with the cap respected at every scale. There is no common longitudinal benefit to preserve.
- **What is common to all seeds is the steering residual.** With k = 0 all three are alike: no unsafe laps, 96 qualifying, 0.2–0.3 % faster than S-E, cap respected as well as S-E does. Its safety gain over S-E is small on this plan: S-E's 3 unsafe laps are all Austin at μ/μ₀ 0.6.
- **Full scale buys few qualifying laps in total:** 296 of 432 against 288 at k = 0. All of the gain is s0 and s2 passing the 5 % rule at a_lat 8.
- **Full scale uses up the cap's margin.** The cap is 0.8 of the grip at μ/μ₀ 0.6, so 1.25 × cap is that grip. s0 and s2 peak at 1.28 and 1.23. s2 crashes there; s0 does not.
- **Safety returns before the cap does.** At k = 0.75 there are no unsafe laps, yet the cap is broken 4.5–5.9 % of the time by s0 and s2. The laps are safe because the cap has margin, not because it is respected.
- **Friction:** all unsafe laps are at μ/μ₀ 0.6. The violation share is only slightly lower there: 5.3 % / 9.8 % (s0 / s2) at 0.6 against 6.3 % / 12.5 % at 1.0. The policies barely adapt their speed to grip.
- **Most of the time saved is not in the capped corners:** 77 % (s0) and 67 % (s2) of it is spent elsewhere, where the lateral cap does not limit the plan. Uniform scaling cannot use that, because it cuts the residual by the same factor on straights and in corners. A limiter that only blocks a_res when it would take the car over the capped plan's corner speed might; it is untested, and part of that time may depend on carrying speed into the corners.

### Limits

- v²|κ| uses the reference line's curvature, not the driven path's.
- Laps from different starts share corners: the 6 unsafe s2 laps are one policy on one track.
- The policies were trained at k = 1, so k < 1 is off their training behaviour. A policy trained with less authority could do better; this sweep does not test that.

### Recommendation

On the fixed cap, use the steering residual alone (k = 0). Lap time should be bought by choosing the cap openly, not by a residual that exceeds it.
