# Phase V-C, plan: the vehicle dynamics inside the MPC

Written before anything was implemented. The numbers that decide are in [configs/phase5c.yaml](../configs/phase5c.yaml). This page has the mathematics they rest on, what can go wrong, and what is known already. Results will be in `docs/phase5c.md`.

**The question.** With the `equality` backend of [Phase V-B](phase5b.md) and the policy in NumPy, linearising and discretising takes 46% of the computing time and the delay compensation 14%. Both do the same thing: seven finite differences of the model and the exponential of an 8 × 8 matrix. How much of that does the mathematics of this vehicle model really need?

This is research. No speedup is required, and "not worth it" is a possible answer for every candidate.

**What stays.** The model, the linearisation points, zero-order hold, the horizon, cost, limits, control rate, OSQP's settings, the policies, the plant and its RK4, and all backends and defaults.

## What is known

| | From |
| --- | --- |
| Linearise and discretise 20 stages: 139 of 305 µs per control interval. Delay compensation: 43 µs | Phase V-B, measured with marks |
| If the first took no time, laps would be at most 1.84 times as fast. If both took none: 305 / (305 - 139 - 43) = 2.48 | arithmetic |
| Of the 20 stages, about half is the matrix exponential (62 µs) and half the differences and the affine term (62 µs) | a first look for this plan: four laps, one process, not a result |
| The matrix that goes into the exponential has a 1-norm of 20 in the median | the same |
| In these laps the car drives between 3.3 and 8.6 m/s, with a sideslip of up to 0.28 rad and a yaw rate of up to 2.9 rad/s | the same |

## The model and its structure

State x = (e_y, e_ψ, β, r, v), inputs u = (δ, a) held over an interval, curvature κ held too. With v̂ = max(v, 0.5):

```text
e_y' = v̂ sin(e_ψ + β)            F_f = k_f(a) (δ - β - l_f r / v̂)     k_f(a) = μ C_f m (g l_r - a h) / L
e_ψ' = r - v̂ κ                   F_r = k_r(a) (  - β + l_r r / v̂)     k_r(a) = μ C_r m (g l_f + a h) / L
β'   = (F_f + F_r) / (m v̂) - r
r'   = (l_f F_f - l_r F_r) / I    v'  = a
```

**The Jacobian in closed form.** Write θ = e_ψ + β, p = v̂ cos θ, s = sin θ, and σ = 1 if v >= 0.5, else 0. Then

```text
        e_y  e_ψ   β     r     v          δ     a                a_ββ = -(k_f + k_r) / (m v̂)        a_βr = (l_r k_r - l_f k_f) / (m v̂²) - 1
e_y  [   0    p    p     0    σ s    |    0     0  ]             a_rβ = (l_r k_r - l_f k_f) / I     a_rr = -(l_f² k_f + l_r² k_r) / (I v̂)
e_ψ  [   0    0    0     1   -σ κ    |    0     0  ]             g_v  = σ ( r (l_f k_f - l_r k_r) / (m v̂³) - (F_f + F_r) / (m v̂²),
β    [   0    0   a_ββ  a_βr  g_v1   |  g_δ1  g_a1 ]                        r (l_f² k_f + l_r² k_r) / (I v̂²) )
r    [   0    0   a_rβ  a_rr  g_v2   |  g_δ2  g_a2 ]             g_δ  = ( k_f / (m v̂),  l_f k_f / I )
v    [   0    0    0     0     0     |    0     1  ]             g_a  = ( (k_f' α_f + k_r' α_r) / (m v̂),  (l_f k_f' α_f - l_r k_r' α_r) / I )
```

with k_f' = -μ C_f m h / L and k_r' = μ C_r m h / L from the load transfer. σ is 1 at exactly 0.5 m/s, because the forward difference of today looks upwards there.

**The affine term without cancellation.** Today c = f(x̄, ū) - A x̄ - B ū is computed as it stands. But for fixed (a, v) the last two force equations are linear and homogeneous in (β, r, δ), so these parts of f and of A x̄ + B ū are equal and drop out:

```text
c_ey = -p θ  (+ v̂ s if v < 0.5)      c_eψ = 0  (- v̂ κ if v < 0.5)      (c_β, c_r) = -v̄ g_v - ā g_a      c_v = 0
```

**A chain, not a coupled system.** v depends on nothing but a. (β, r) are coupled with each other and are driven by v and the inputs. e_ψ integrates r. e_y integrates e_ψ + β. Nothing depends on e_y. So the 8 × 8 exponential contains only one matrix that is not trivial: the 2 × 2 block S = [[a_ββ, a_βr], [a_rβ, a_rr]].

## The discretisation in closed form

Let φ_k(Z) = sum over n >= 0 of Z^n / (n + k)!, so φ_0 is the exponential. For constant inputs v(t) = v_0 + a t. Variation of constants, once for (β, r) and then integrated once for e_ψ and twice for e_y, needs only

```text
integral of e^{(T-t) S} t^{k-1} / (k-1)! dt  =  T^k φ_k(T S),          k = 1, 2, 3, 4
```

With E_k = T^k φ_k(TS), q = (β, r), and g = g_v v_0 + g_δ δ + g_a a + g_c the forcing at the start of the interval:

```text
q(T)     = E_0 q_0 + E_1 g + E_2 g_v a
e_ψ(T)   = e_ψ0 + [E_1 q_0 + E_2 g + E_3 g_v a]_r - σ κ (T v_0 + T² a / 2) + c_eψ T
e_y(T)   = e_y0 + p ( T e_ψ0 + [E_1 q_0 + E_2 g + E_3 g_v a]_β + [E_2 q_0 + E_3 g + E_4 g_v a]_r - σ κ (T² v_0 / 2 + T³ a / 6) + c_eψ T² / 2 )
                + σ s (T v_0 + T² a / 2) + c_ey T
v(T)     = v_0 + T a
```

Reading off the factors of the state, of the inputs and of 1 gives Φ, Γ and w. This is the zero-order hold itself, not an approximation of it.

**All φ_k in one short loop.** For a 2 × 2 matrix Z = TS with trace t and determinant d, Z² = t Z - d (Cayley-Hamilton). So every φ_k(Z) is α_k + β_k Z with two numbers. The identity φ_{k-1}(Z) = Z φ_k(Z) + 1 / (k-1)! becomes

```text
α_{k-1} = 1 / (k-1)! - d β_k          β_{k-1} = α_k + t β_k
```

Start at α_M = 1/M!, β_M = 0 and go down to 0. That is Horner's scheme for the Taylor polynomial of degree M of the exponential, and on its last four steps it passes through φ_4, φ_3, φ_2, φ_1. Two multiplications and two additions per step, no division, no branch, no eigenvalues.

**How many terms.** The error of the start is at most about ρ^M / M! in β_0, where ρ is the spectral radius of Z. With ρ <= 2, M = 24 leaves 3e-17. For larger ρ: halve T until ρ <= 2, and double back with

```text
φ_k(2 Z) = 2^-k ( φ_0(Z) φ_k(Z) + sum over j = 1..k of φ_j(Z) / (k - j)! )
```

This is the "scaling and modified squaring" of Skaflestad and Wright, on pairs of numbers instead of matrices.

**Why the spectral radius and not the norm.** t and d are all that enters the loop. The large entries (the yaw moment of the sideslip and of the steering, 5 to 20 per interval) sit off the diagonal or outside S. A general routine sees them in the norm and scales for them, which Al-Mohy and Higham call overscaling. Here ρ is about 1 at 8 m/s, where the norm of the 8 × 8 matrix is 20.

## Where other closed forms break

The eigenvalues of S over the operating range (first look, nominal parameters, T = 50 ms):

| a, m/s² | 0.5 m/s | 2 m/s | 8 m/s |
| --- | --- | --- | --- |
| -9.5 | -76, -237 | -14, -64 | **+6.7**, -26 |
| -4 | -100, -224 | -23, -58 | **-0.6**, -20 |
| 0 | -104, -227 | -28, -55 | -10 ± 6i |
| 4 | -96, -243 | -29, -56 | -11 ± 12i |

- **S becomes singular in normal driving.** When the car brakes, load moves to the front, the model oversteers, and one eigenvalue crosses zero near 8 m/s. Formulas with S⁻¹, such as φ_1 = S⁻¹ (e^S - 1), fail there.
- **The eigenvalues meet in normal driving.** From real to complex between 4 and 8 m/s at constant speed. Formulas that divide by their difference (diagonalisation, sinh(x)/x without care) fail there.
- **At low speed the system is stiff.** ρ = 14 for a prediction interval at the clamp, 8 for the delay. An explicit Runge-Kutta step (order 4: stable for ρ < 2.8) diverges, and a Taylor series without scaling loses up to e^14 times the rounding unit.

The loop above divides by nothing, so the first two are no special cases for it. The third is what the halving is for.

## The delay compensation is one step of a known integrator

The delay compensation linearises at the measured state and applies Φ, Γ and w **to that same state**. There Φ x̄ + Γ ū + w = x̄ + τ φ_1(τA) f(x̄, ū): the exponential Rosenbrock-Euler method, of order 2 for the nonlinear model. So B, the derivatives in δ and a, and c are not needed at all. With y = x(τ) - x̄, f = f(x̄, ū) and E_k for τ:

```text
y_v = τ a       y_q = E_1 f_q + E_2 g_v a       y_eψ = τ f_eψ + [E_2 f_q + E_3 g_v a]_r - σ κ a τ² / 2
y_ey = τ f_ey + p ( τ² f_eψ / 2 + [E_2 f_q + E_3 g_v a]_β + [E_3 f_q + E_4 g_v a]_r - σ κ a τ³ / 6 ) + σ s a τ² / 2
```

**One lookup less.** v(τ) = v̄ + τ a needs no model. So the 21 positions at which the curvature is needed are known before the delay is compensated, and one call can look up the curvature for both.

**Integrating the nonlinear model instead** (RK4 or finer) would be a change of the prediction, not a faster way to compute it. Its size is measured offline, for perspective. It is not a candidate.

## Candidates

| | What | Kind |
| --- | --- | --- |
| N1 | exact Jacobian and affine term in NumPy, SciPy's matrix exponential | derivatives more accurate |
| N2 | N1 with the closed discretisation, in NumPy | the same |
| **S** | the closed forms compiled with Numba, one call for 20 stages, one for the delay. Then the solver of `equality` as it is | the same |
| **F** | S fused: delay, positions, linearisation, discretisation and the attempt without limits in one compiled call | the same as S, bit for bit |
| T_M | S with a Taylor polynomial of low degree M and no halving. M = 4 is what one RK4 step does to a linear model | approximation |
| E | S with φ_k from eigenvalues, or with S⁻¹ | same formula, worse arithmetic. To show the failures, not to be used |

**Three kinds of change, kept apart.** Against the matrix exponential of the same A, B, c, the closed form is *mathematically the same*. The exact Jacobian in place of finite differences is *more accurate*: today's derivative in v is off by h/2 times the second derivative, about 1e-7. T_M is an *approximation*. The report says for every number which of these it is about.

## What can go wrong

| | How it would show | What is done |
| --- | --- | --- |
| A mistake in the derivation | wrong Φ, Γ, w | compared with 50-digit arithmetic that differentiates the model by itself and knows nothing of the closed forms |
| Loss of digits: stiff, singular S, equal eigenvalues, large angles | errors that grow somewhere in the operating range | recorded points, a wide random sample, and points built to hit S singular, equal eigenvalues, and the clamp from both sides |
| Small errors add up over 20 stages, with an unstable eigenvalue | the prediction drifts | the whole horizon is propagated in 50 digits and compared |
| Slightly other matrices, another command | mostly 1e-7. In a sliding car more: OSQP stops elsewhere | same linearisation points solved exactly with both; then whole laps, 352 laps of Phase I, 6,814 hard cases |
| A changed end of a hard case is blamed on the method, or excused as rounding, without evidence | no way to tell | a **control**: today's `equality` with a finite-difference step of 5e-7 instead of 1e-6. Equally valid, about the same change of the matrices. What it changes is what such a change does by itself |
| The attempt without limits accepts something else | another acceptance rate | its code and checks are not touched. Rates and iterations are compared |
| A state that is not finite | the halving never ends | the number of halvings is bounded, and NaN goes through to the checks of the attempt, which reject it. Tested |
| Compiling in a control step | a step of seconds | compiled when the controller is made, as in Phase V-B |

## Order of the work

1. This plan, committed.
2. Prototypes and small benchmarks of all candidates. What clearly gains nothing stops here, and is reported.
3. Numerical accuracy against 50 digits.
4. What is left becomes an opt-in backend. Same problems offline, then the driving. Not timed.
5. Timing, when nothing else runs.
6. Report, with a recommendation for each candidate by the rule in the config file, and a new breakdown of the computing time.

If the evidence points elsewhere, the plan changes, and the report says what changed and why.

## Literature

- C. Van Loan, *Computing integrals involving the matrix exponential*, IEEE Trans. Automatic Control 23(3), 1978: the augmented matrix that today's code uses.
- A. Al-Mohy, N. Higham, *A new scaling and squaring algorithm for the matrix exponential*, SIAM J. Matrix Anal. Appl. 31(3), 2009: overscaling, and SciPy's `expm`.
- D. Bernstein, W. So, *Some explicit formulas for the matrix exponential*, IEEE Trans. Automatic Control 38(8), 1993: closed forms for 2 × 2 matrices, by cases of the eigenvalues.
- B. Skaflestad, W. Wright, *The scaling and modified squaring method for matrix functions related to the exponential*, Applied Numerical Mathematics 59, 2009.
- M. Hochbruck, A. Ostermann, *Exponential integrators*, Acta Numerica 19, 2010: φ-functions and the exponential Rosenbrock-Euler method.

*Only the abstracts and later papers that describe these were looked at for this plan, not the full texts. The formulas above are derived here and checked numerically.*
