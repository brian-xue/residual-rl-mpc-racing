# Phase V-B, plan: the QP of the MPC solved faster

Written before anything was implemented. The numbers that decide are in [configs/phase5b.yaml](../configs/phase5b.yaml). This page has the mathematics they rest on, what can go wrong, and what is known already. Results will be in `docs/phase5b.md`.

**The question.** OSQP takes 61% of the computing time since [Phase V-A](phase5a.md). In most steps it only finds out that no limit matters. Can the same problem be solved with much less work, without another command, another verdict, or another way to fail?

**What stays.** The formulation, the horizon, the weights, the limits, the control rate, the model and its discretisation, OSQP's settings with polishing, the policies, and Phase V-A's code as the default.

## What is known

| | From |
| --- | --- |
| OSQP: 513 of 837 µs per control interval with NumPy (solve 448, update 65). Building its matrices: 37 µs | Phase V-A, measured |
| In 98.1% of the steps with the residual and 96.6% of those without, the solution without limits keeps all limits. With pushes 94.5% and 91.1% | baseline, twelve laps |
| That count allowed a violation of up to 1e-9 | `results/performance/afterwards.py` |
| The others come in short stretches: 254 steps in 55 stretches, 460 in 68 | baseline, saved raw data |
| Where polishing succeeds, OSQP's command is exact to 1e-15 rad. In 10 of 26,684 steps it did not, with errors up to 3e-4 rad | baseline |
| With a shifted start OSQP needs 34.7 instead of 58.9 iterations. The longest solve gets longer, 3,650 instead of 3,150 | baseline, replay of four laps |
| A rounding error of 6e-8 in the policy changes the end of 1 of 6,496 hard cases | Phase V-A |

Two projections follow from it: 1.18 times for the shifted start and 1.65 times for the attempt without limits. The second one assumed that an attempt costs 69 µs. Both are hypotheses here.

## The problem

`SlipMPC` has N = 20 stages, a state z of 7 numbers (lateral and heading error, sideslip, yaw rate, speed, steering angle, acceleration), an input u of 2 (their changes), and one slack e per stage. That makes 200 variables and 340 rows:

```text
minimise    sum over k = 1..N   1/2 z_k' Q_k z_k + q_k' z_k
          + sum over k = 0..N-1 1/2 u_k' R u_k
          + sum over k = 1..N   1/2 w2 e_k^2 + w1 e_k

subject to  z_{k+1} = A_k z_k + B_k u_k + c_k        140 rows: dynamics, z_0 is measured
            |steering| <= s_max, -a_max <= a <= a_up(k), v >= v_min          60
            |u_k| <= (du_max, da_max)                                        40
            F_k z_k - e_k <= f_k                      80: front and rear slip angle, both signs
            e_k >= 0                                  20
```

with R = diag(r_du, r_da) = diag(10, 1), Q_k positive semidefinite, w1 = 100 and w2 = 1000. In OSQP's form the rows are l <= A x <= u, and the multipliers y have the sign that P x + q + A'y = 0.

## When the solution without limits is the solution

Take only the dynamics as constraints and set all slacks to zero. Call the minimiser (z°, u°).

**It exists and is unique.** The dynamics give z as an affine function of u, z = S u + d. What is left is a cost in u with the Hessian H = R + S'QS, and H is at least R, which is positive definite.

**Proposition 1.** If (z°, u°) keeps the limits of steering, acceleration, speed and input changes, and F_k z°_k <= f_k for all k, then (z°, u°, 0) is the unique solution of the whole problem.

*Proof.* Let J(z, u) be the cost without the slack terms, and φ(e) = 1/2 w2 e² + w1 e. For any point (z, u, e) that keeps all constraints, e >= 0, so φ(e_k) >= 0 because w1 >= 0 and w2 >= 0. Hence

```text
J(z, u) + sum φ(e_k)  >=  J(z, u)  >=  J(z°, u°)
```

The second step holds because (z, u) satisfies the dynamics, and (z°, u°) is the best of all that do. The point (z°, u°, 0) keeps all constraints by assumption and reaches this value. It is the only one: equality in the second step needs (z, u) = (z°, u°), and in the first one e = 0, because w1 > 0. ∎

**The penalties of the slacks matter only through their sign.** Any w1 > 0 will do, or w1 = 0 with w2 > 0. The proof does not need an "exact" penalty, because nothing is relaxed: the slip angles have to stay within their limits without any slack. If a slip angle would need slack, the proposition says nothing, and the attempt is rejected.

**Proposition 2.** The other way round: if in the solution of the whole problem all slacks are zero and no limit but e >= 0 has a multiplier, then it is (z°, u°, 0). So the attempt finds every step in which no limit matters, apart from those within the margin below. No cleverer test of this kind could accept more.

*Proof.* With these multipliers at zero, the conditions for z, u and the dynamics are those of the problem without limits, which has one solution. ∎

**Multipliers.** They are needed as a start for OSQP and to check the result. Those of the dynamics are the costates,

```text
y_N-1 = -(Q_N z_N + q_N)          y_k-1 = A_k' y_k - (Q_k z_k + q_k)
```

those of all limits are zero, and those of e >= 0 are -w1 each. With them P x + q + A'y = 0 holds in every row: for e_k it reads w2·0 + w1 - 0 - w1 = 0.

**When it is not the solution:** if a limit is broken by z° or u°, however little. Then the true solution touches at least one limit. It can differ from z° in every stage, also in the first command. There is no repair for this (cutting u° off at the limit is not the solution), so OSQP gets the whole problem.

## From mathematics to rounding

The attempt is computed in double precision, so the proposition cannot be applied to (z°, u°) itself, only to a result (ẑ, û) near it. Three checks close the gap.

1. **The dynamics** are evaluated again with the matrices, which does not use anything of the way to the solution. The states come from running the model forward with û, so only rounding is left. The limit is 1e-12.
2. **The reduced gradient** g_k = R û_k - B_k' y_k is evaluated with the costates of ẑ. The reduced cost is strongly convex with modulus μ = min(r_du, r_da) = 1, so ‖û - u°‖ <= ‖g‖ / μ. The residual is therefore a bound for the error, not just a sign of it. It holds whatever computed û, as long as the states follow from it, which is check 1.
3. **The margin.** Let L be the largest gain from the inputs to a limit, over all rows. A limit that ẑ keeps with a margin m is kept by z° too if m > L ‖û - u°‖. With ‖g‖ <= 1e-9 and m = 1e-6 this holds for every L below 1000. L is computed on all recorded problems, and the margin has to be ten times larger than needed.

So an accepted attempt is the solution of the original problem within 1e-9 in every command, and its limits are kept by the exact solution, not only by the computed one. Whatever fails a check goes to OSQP: a limit closer than 1e-6, a number that is not finite, a residual that is too large.

The price is small: a step whose exact solution keeps a limit by less than 1e-6 is solved by OSQP although it need not be.

## Candidate A in the request: shifted start (backend B)

Today OSQP begins each solve with the last solution as it is. The horizon has moved on by one stage since then, so everything is one stage late. The start should be

```text
z_k <- z_k+1,   u_k <- u_k+1,   e_k <- e_k+1,   and all rows of stage k: y_k <- y_k+1
```

for the primal and all six blocks of the dual: dynamics (7 per stage), limits of the state (3), of the inputs (2), slip angles (4), slacks (1). For the new last stage two ways are compared:

- **repeat:** the old last stage once more. The replay of the baseline did this.
- **rollout:** hold the last commands (u = 0), let the new model run one stage, and take the multipliers of the last dynamics from stationarity. This also repairs that the old last stage had five times the weight.

**Reset.** A new lap makes a new solver, so nothing is carried over. **After a failed solve** there is no solution to move on, so OSQP continues from its own state, exactly as today. **The first solve** has no start either.

The start changes the path, not the problem. Where polishing succeeds the answer is the same to rounding. Where it fails, the answer depends on the path, within OSQP's tolerance: that is where commands can differ.

## Candidate B in the request: the attempt without limits (backends C and D)

**Ways to compute it.** All have the same solution, and differ in work and in how much of it is Python:

| | Work | |
| --- | --- | --- |
| Dense KKT system, 320 × 320 | (n + m)³ | reference only |
| The same, ordered by stages: a band | N (n_z + n_u)³ | one call of LAPACK, but indefinite, so with pivoting |
| Condensed: states eliminated, 40 × 40 | N² for S and H, then Cholesky | few large calls, suits NumPy. Conditioning gets worse with N |
| Riccati recursion | N (n_z + n_u)³ | least work, but about 15 small products per stage: slow in NumPy loops, fast when compiled |

The Riccati recursion is the block factorisation of the banded KKT system. For k = N-1 to 0, with V_N = Q_N and v_N = q_N:

```text
G = R + B'V B       K = -G⁻¹ B'V A       κ = -G⁻¹ B'(V c + v)
V <- Q_k + A'V (A + B K)                 v <- q_k + A'(V c + v) + A'V B κ
```

and then forward u_k = K_k z_k + κ_k. G is at least R, so the 2 × 2 systems are always well conditioned.

Numba compiles functions of plain loops. Gym-Khana depends on it, so it is in every installation, also in the light one, and no solver or package is added. Rust would do as well, but would change `pilot_core`, whose binary the frozen results were compared with, and there is no Rust toolchain on this computer. It is therefore left out.

**What an accepted step saves.** OSQP's update and solve, and the sparse matrices and bounds that only OSQP needs. **What a rejected one costs:** the attempt, for nothing.

**The handover to OSQP.** OSQP remembers the matrices, the iterate and the step size ρ of its last solve, which may be many steps ago.

- *Data:* every fallback updates q, l, u and all entries of A. P never changes. So no old number of the problem is left.
- *Iterate:* it is always replaced. C gives OSQP the solution of the last step, whoever found it, which is what OSQP would have had today. D gives it the shifted solution, or the rejected attempt itself. The offline comparison decides which.
- *ρ:* is kept, as today. It decides how many iterations a solve needs, not where it ends. After a pause it is that of the last step with limits.
- *After a failed solve* the next linearisation starts from the steady state, as today, and OSQP is not given a start.
- *Setup:* OSQP is set up in the first step of a lap whether it is needed or not. Otherwise the first step with limits would pay for it, and that is a slow one already.

## What can go wrong

| | How it would show | What is done |
| --- | --- | --- |
| An attempt is accepted though a limit matters | another command than today's, or a broken limit | margin on the safe side, all 200 limits of all stages, compared with the exact solution of every replayed QP. Limit: 0 |
| Not a number in the state or the matrices | a check with NaN is neither true nor false | the checks are written so that NaN rejects. Tested |
| OSQP continues from an old state | more iterations, or another answer where polishing fails | the iterate is always replaced, all data updated. Tests with long pauses |
| A solver changes its inputs | offline comparisons compare different problems. This happened in the baseline: `update()` overwrites the matrix given to `setup()` | own copies for each solver, compared afterwards |
| The solution is a view into OSQP's memory | the next solve changes the last plan | copied. Tested |
| The tail gets longer | rejected attempts come on top of the slowest steps. The longest solve got longer with a shifted start in the replay | P99, largest step and fallback steps are reported by themselves, and the rule for the default needs them |
| Compiling happens in a control step | a first step of seconds | compiled when the controller is made. The start is measured |
| Rounding changes the end of a hard case | as with NumPy in Phase V-A: 1 of 6,496 | the same limit, 0.1%, and every changed run is looked at |
| A rounding-level change is taken for a proof | equal solutions do not mean equal laps | three levels: the same QPs, whole laps, hard cases |
| Another processor rounds differently | the comparison holds on this computer only | the tests in CI run on Linux too, with a tolerance there |

## Order of the work

1. This plan, committed.
2. Implementation, as separate files, each backend only on request.
3. Offline: the choices left open in the plan, by the rules in the plan. Then the replay of the same QPs. If an attempt is wrongly accepted, stop and find out why.
4. Driving: the twelve laps, the 352 laps of Phase I, the 6,814 hard cases. Not timed.
5. Timing, when nothing else runs. Its programs are committed before it starts.
6. Report with a recommendation for each candidate by the rule in the plan. A negative result is a result.
